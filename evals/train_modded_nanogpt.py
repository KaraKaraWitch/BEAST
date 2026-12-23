"""
Portable 124M `modded-nanogpt` Drop-In Eval for `BEAstCausal` on FineWeb10B
===========================================================================

Self-contained single-GPU BF16 port of Keller Jordan's `modded-nanogpt` (12L x 768d, 6h x 128d,
U-Net skip connections, Token Value Embeddings `vte`, ReLU^2 MLP, Logit Softcap 30, Muon + Adam,
`torch.compile`, EOS document isolation) using `beast.BEAstCausal` (with data-dependent `gamma_j(x_bar_j)`
and seam-free `overlap_size = chunk_size`).

Expects FineWeb10B GPT-2 `.bin` shards in `./data/fineweb10B/` (or `--data-dir`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from beast import BEAstCausal, CastedLinear

DEV = torch.device("cuda:0")
EOS_TOKEN = 50256


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class SingleGPUMuon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.03, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, nesterov, ns = group["lr"], group["momentum"], group["nesterov"], group["ns_steps"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.lerp_(g, 1.0 - mom)
                upd = g.lerp(buf, mom) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(upd, steps=ns)
                p.add_(ortho.to(p.dtype), alpha=-lr * (max(1.0, p.size(0) / p.size(1)) ** 0.5))


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.register_buffer("inv_freq", (1.0 / base) ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim), persistent=False)
        self._cached_len = 0
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        if T != self._cached_len or self._cos is None or self._cos.device != x.device:
            freqs = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), self.inv_freq)
            self._cached_len = T
            self._cos = freqs.cos()[None, :, None, :]
            self._sin = freqs.sin()[None, :, None, :]
        x1, x2 = x.chunk(2, dim=3)
        return torch.cat((x1 * self._cos + x2 * self._sin, x1 * (-self._sin) + x2 * self._cos), dim=3).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_head: int):
        super().__init__()
        self.n_head, self.hd = n_head, dim // n_head
        self.c_q = CastedLinear(dim, dim)
        self.c_k = CastedLinear(dim, dim)
        self.c_v = CastedLinear(dim, dim)
        self.lambdas = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.rotary = Rotary(self.hd)
        self.c_proj = CastedLinear(dim, dim)
        self.c_proj.weight.data.zero_()

    def forward(self, x: torch.Tensor, vi: torch.Tensor, doc_mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, T, D = x.shape
        q = self.rotary(rms_norm(self.c_q(x).view(B, T, self.n_head, self.hd)))
        k = self.rotary(rms_norm(self.c_k(x).view(B, T, self.n_head, self.hd)))
        v = self.c_v(x).view(B, T, self.n_head, self.hd)
        v = self.lambdas[0] * v + self.lambdas[1] * vi.view_as(v)
        if doc_mask is not None:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=doc_mask)
        else:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, D))


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.c_fc = CastedLinear(dim, 4 * dim)
        self.c_proj = CastedLinear(4 * dim, dim)
        self.c_proj.weight.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, dim: int, n_head: int, kind: str, chunk_size: int, overlap_size: int, d_local: int):
        super().__init__()
        self.kind = kind
        if kind == "softmax":
            self.attn = CausalSelfAttention(dim, n_head)
        else:
            self.attn = BEAstCausal(
                dim, n_head,
                chunk_size=chunk_size,
                overlap_size=overlap_size,
                d_local=d_local,
                use_short_conv=True,
                use_value_residual=True,
                zero_init_proj=True,
                casted_linear=True,
            )
        self.mlp = MLP(dim)
        self.lambdas = nn.Parameter(torch.tensor([1.0, 0.0]))

    def forward(self, x: torch.Tensor, vi: torch.Tensor, x0: torch.Tensor, doc_mask: Optional[torch.Tensor], doc_ids: torch.Tensor) -> torch.Tensor:
        x = self.lambdas[0] * x + self.lambdas[1] * x0
        h = rms_norm(x)
        if self.kind == "softmax":
            x = x + self.attn(h, vi, doc_mask)
        else:
            x = x + self.attn(h, value_embed=vi, doc_ids=doc_ids)
        return x + self.mlp(rms_norm(x))


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768
    lm_head_softcap: int = 30
    variant: str = "beast"   # "softmax" | "beast" | "hybrid"
    chunk_size: int = 128
    overlap_size: int = 128
    d_local: int = 64


class ModdedGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.num_enc = cfg.n_layer // 2
        self.num_dec = cfg.n_layer - self.num_enc
        self.skip_weights = nn.Parameter(torch.ones(self.num_dec))

        def _k(i: int) -> str:
            if cfg.variant == "softmax" or (cfg.variant == "hybrid" and i in (3, 7, 11)):
                return "softmax"
            return "beast"

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            vte=nn.Embedding(cfg.vocab_size, cfg.n_embd * self.num_enc),
            h=nn.ModuleList([Block(cfg.n_embd, cfg.n_head, _k(i), cfg.chunk_size, cfg.overlap_size, cfg.d_local) for i in range(cfg.n_layer)]),
        ))
        self.lm_head = CastedLinear(cfg.n_embd, cfg.vocab_size)
        self.lm_head.weight.data.zero_()
        self._needs_doc_mask = cfg.variant in ("softmax", "hybrid")

    def forward(self, idx: torch.Tensor, target: Optional[torch.Tensor] = None, return_per_tok: bool = False):
        B, T = idx.shape
        doc_ids = (idx == EOS_TOKEN).cumsum(dim=1)
        doc_mask = None
        if self._needs_doc_mask:
            causal = torch.tril(torch.ones((T, T), device=idx.device, dtype=torch.bool)).view(1, 1, T, T)
            doc_mask = causal & (doc_ids.unsqueeze(-1) == doc_ids.unsqueeze(-2)).unsqueeze(1)

        x = rms_norm(self.transformer.wte(idx))
        x0 = x
        vi = self.transformer.vte(idx).chunk(self.num_enc, dim=-1)

        skips = []
        for i in range(self.num_enc):
            x = self.transformer.h[i](x, vi[i], x0, doc_mask, doc_ids)
            skips.append(x)
        for i in range(self.num_dec):
            x = x + self.skip_weights[i] * skips.pop()
            x = self.transformer.h[self.num_enc + i](x, vi[self.num_enc - 1 - i], x0, doc_mask, doc_ids)

        logits = self.lm_head(rms_norm(x))
        logits = self.cfg.lm_head_softcap * torch.tanh(logits / self.cfg.lm_head_softcap)
        if target is None:
            return logits
        if return_per_tok:
            return F.cross_entropy(logits.float().view(-1, logits.size(-1)), target.view(-1), reduction="none").view(B, T)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), target.view(-1))


def load_shard(path: Path) -> torch.Tensor:
    header = torch.from_file(str(path), False, 256, dtype=torch.int32)
    assert int(header[0]) == 20240520 and int(header[1]) == 1
    ntok = int(header[2])
    tokens = torch.empty(ntok, dtype=torch.uint16)
    with path.open("rb") as f:
        f.seek(256 * 4)
        assert f.readinto(tokens.numpy()) == 2 * ntok
    return tokens


class ShardStream:
    def __init__(self, tokens: torch.Tensor, micro_bs: int, seq_len: int):
        self.tokens, self.micro_bs, self.seq_len = tokens, micro_bs, seq_len
        self.stride = micro_bs * seq_len
        self.pos = 0

    def reset(self):
        self.pos = 0

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pos + self.stride + 1 >= len(self.tokens):
            self.pos = 0
        buf = self.tokens[self.pos : self.pos + self.stride + 1].to(dtype=torch.long)
        self.pos += self.stride
        return buf[:-1].view(self.micro_bs, self.seq_len).to(DEV, non_blocking=True), buf[1:].view(self.micro_bs, self.seq_len).to(DEV, non_blocking=True)


@torch.no_grad()
def evaluate_fineweb(model: ModdedGPT, val_tokens: torch.Tensor, seq_len: int, val_budget: int = 524288, micro_bs: int = 4):
    model.eval()
    steps = max(1, val_budget // (micro_bs * seq_len))
    stream = ShardStream(val_tokens, micro_bs, seq_len)
    tot = late = 0.0
    q3 = (3 * seq_len) // 4
    for _ in range(steps):
        x, y = stream.next_batch()
        lt = model(x, y, return_per_tok=True)
        tot += float(lt.mean().item())
        late += float(lt[:, q3:].mean().item())
    model.train()
    return tot / steps, late / steps


def split_params(model: ModdedGPT):
    muon_p, scalar_p = [], [model.skip_weights]
    for name, p in model.transformer.h.named_parameters():
        if p.ndim == 2 and min(p.shape) >= 128 and "ctrl_proj" not in name and "gamma_proj" not in name and "log_lam" not in name:
            muon_p.append(p)
        else:
            scalar_p.append(p)
    return muon_p, scalar_p


def run_variant(variant: str, train_toks: torch.Tensor, val_toks: torch.Tensor, args) -> dict:
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    cfg = GPTConfig(variant=variant, chunk_size=args.chunk_size, overlap_size=args.overlap_size, d_local=args.d_local)
    raw = ModdedGPT(cfg).to(DEV).bfloat16()
    for m in raw.modules():
        if isinstance(m, CastedLinear):
            m.float()

    n_ne = (sum(p.numel() for p in raw.parameters()) - raw.transformer.wte.weight.numel() - raw.transformer.vte.weight.numel() - raw.lm_head.weight.numel()) / 1e6
    muon_p, scalar_p = split_params(raw)
    opts = [
        torch.optim.Adam([raw.transformer.wte.weight, raw.transformer.vte.weight], lr=0.3, betas=(0.8, 0.95), fused=True),
        torch.optim.Adam([raw.lm_head.weight], lr=0.006, betas=(0.8, 0.95), fused=True),
        SingleGPUMuon(muon_p, lr=0.03, momentum=0.95),
        torch.optim.Adam(scalar_p, lr=0.015, betas=(0.8, 0.95), fused=True),
    ]
    base_lrs = [0.3, 0.006, 0.03, 0.015]
    train_fn = torch.compile(raw) if args.compile else raw
    stream = ShardStream(train_toks, args.micro_bs, args.seq_len)
    tok_per_step = args.micro_bs * args.grad_accum * args.seq_len

    print(f"\n{'=' * 92}")
    print(f"MODDED-NANOGPT | variant={variant:<8s} | non-emb={n_ne:.2f}M | T={args.seq_len} | C={args.chunk_size}, W_ov={args.overlap_size}, d_loc={args.d_local}")
    print(f"{'=' * 92}")

    if args.compile:
        t_c0 = time.perf_counter()
        xd, yd = stream.next_batch()
        for _ in range(2):
            for o in opts:
                o.zero_grad(set_to_none=True)
            train_fn(xd, yd).backward()
        torch.cuda.synchronize()
        print(f"  [Inductor compiled in {time.perf_counter() - t_c0:.1f}s — resetting & timing]")
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        fresh = ModdedGPT(cfg).to(DEV).bfloat16()
        for m in fresh.modules():
            if isinstance(m, CastedLinear):
                m.float()
        raw.load_state_dict(fresh.state_dict()); del fresh
        for o in opts:
            o.state.clear()
        stream.reset()

    warmup, cooldown = max(20, args.steps // 15), max(50, args.steps // 3)
    def lr_mult(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        if st < args.steps - cooldown:
            return 1.0
        return max(0.05, float(args.steps - st) / float(cooldown))

    torch.cuda.reset_peak_memory_stats(DEV)
    train_ms = 0.0
    raw.train()
    for step in range(1, args.steps + 1):
        mult = lr_mult(step - 1)
        for o, blr in zip(opts, base_lrs):
            for pg in o.param_groups:
                pg["lr"] = blr * mult
        opts[2].param_groups[0]["momentum"] = (1.0 - min(step / 150.0, 1.0)) * 0.85 + min(step / 150.0, 1.0) * 0.95

        t0 = time.perf_counter()
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = stream.next_batch()
            loss = train_fn(x, y) / float(args.grad_accum)
            loss.backward()
            loss_acc += float(loss.item())
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        for o in opts:
            o.step()
        torch.cuda.synchronize()
        train_ms += 1000.0 * (time.perf_counter() - t0)

        if step % args.eval_every == 0 or step == args.steps:
            val_1k, _ = evaluate_fineweb(raw, val_toks, args.seq_len, val_budget=args.val_tokens, micro_bs=args.micro_bs)
            tok_s = (step * tok_per_step) / (train_ms / 1000.0)
            print(f"  step={step:4d}/{args.steps} ({step*tok_per_step/1e6:5.2f}M tok) | train={loss_acc:.4f} | val={val_1k:.4f} | {tok_s/1000:5.1f}k tok/s | {train_ms/1000:5.1f}s")

    val_1k, _ = evaluate_fineweb(raw, val_toks, args.seq_len, val_budget=args.val_tokens, micro_bs=args.micro_bs)
    val_4k, val_4k_q4 = evaluate_fineweb(raw, val_toks, 4096, val_budget=262144, micro_bs=1)
    peak_gb = torch.cuda.max_memory_allocated(DEV) / (1024 ** 3)
    tok_s = (args.steps * tok_per_step) / (train_ms / 1000.0)
    print(f"  >>> FINAL [{variant:<8s}]: val@{args.seq_len}={val_1k:.4f} | ZS@4K={val_4k:.4f} (Q4={val_4k_q4:.4f}) | {tok_s/1000:.1f}k tok/s | VRAM={peak_gb:.2f}GB")
    del raw, train_fn, opts; torch.cuda.empty_cache()
    return {
        "variant": variant, "non_emb_M": round(n_ne, 2),
        "val_train_len": round(val_1k, 4), "val_4k_zs": round(val_4k, 4), "val_4k_q4": round(val_4k_q4, 4),
        "tok_s": int(round(tok_s)), "train_s": round(train_ms / 1000.0, 1), "peak_gb": round(peak_gb, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=str, default="softmax,beast,hybrid")
    ap.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data" / "fineweb10B"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--overlap-size", type=int, default=128)
    ap.add_argument("--d-local", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-tokens", type=int, default=524288)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results" / "modded_nanogpt_results.json"))
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    train_toks = load_shard(ddir / "fineweb_train_000001.bin")
    val_toks = load_shard(ddir / "fineweb_val_000000.bin")

    res = {v: run_variant(v, train_toks, val_toks, args) for v in [s.strip() for s in args.variants.split(",") if s.strip()]}
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
