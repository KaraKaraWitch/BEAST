"""
Self-Contained Multi-Dimensional BEAst Sins Torture Suite (`1D • 2D • 3D • 4D` + `4K` Scaling)
==============================================================================================

Zero external paths or dependencies beyond PyTorch + Triton + `beast`.
Tests:
  - 2D Sin II (950:1 Sky-vs-Needle, 32x32 -> ZS 48x48)           [BEAstGlobal]
  - 2D Unsupervised Sparse Hot Faces (87.5% Sky + 12.5% Hot)     [BEAstGlobal]
  - 2D Dual-Scale GI (4x4 Sharp Face + Global Bounce)            [BEAstGlobal]
  - 1D Bidirectional Genomics / Motif Pairing (T=1K -> ZS 4K)    [BEAstGlobal]
  - 3D Causal Video Occluded Character Re-ID (T=6 -> ZS T=10)    [BEAstStream]
  - 4D Causal Volumetric Video (T=4, 4x4x4 -> ZS T=8)            [BEAstStream]
  - 2D 4K (`4096x4096`, `dim=1536, 24h`) Native FP16 Scaling     [BEAstGlobal]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from beast import BEAstGlobal, BEAstStream

DEV = torch.device("cuda:0")


def _cos_acc(pred: torch.Tensor, target: torch.Tensor) -> float:
    return 100.0 * float(F.cosine_similarity(pred.float(), target.float(), dim=-1).mean().item())


class MiniTrunk(nn.Module):
    def __init__(self, maker, dim: int = 256, in_ch: int = 32, out_ch: int = 16):
        super().__init__()
        self.inp = nn.Linear(in_ch, dim)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.RMSNorm(dim),
                "mix": maker(i),
                "n2": nn.RMSNorm(dim),
                "ff": nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim)),
            })
            for i in range(2)
        ])
        self.out = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, out_ch))

    def forward(self, x: torch.Tensor, gshape) -> torch.Tensor:
        h = self.inp(x)
        for b in self.blocks:
            h = h + b["mix"](b["n1"](h), gshape)
            h = h + b["ff"](b["n2"](h))
        return self.out(h)


# ---------------------------------------------------------------------------
# Self-Contained Synthetic Probe Generators
# ---------------------------------------------------------------------------
def gen_sin2_2d(B: int, H: int = 32, W: int = 32, K: int = 16, C: int = 16):
    N = H * W
    keys = F.normalize(torch.randn(B, 1, K, device=DEV), dim=-1).expand(B, N, K).clone()
    vals = torch.randn(B, 1, C, device=DEV).expand(B, N, C).clone()
    np_ = torch.randint(0, N, (B,), device=DEV)
    qp = (np_ + N // 2) % N
    nk = F.normalize(torch.randn(B, K, device=DEV), dim=-1)
    nv = torch.randn(B, C, device=DEV) * 1.5
    ar = torch.arange(B, device=DEV)
    keys[ar, np_] = nk; vals[ar, np_] = nv
    inp_v = vals.clone(); inp_v[ar, qp] = 0.0; keys[ar, qp] = nk
    return torch.cat([keys, inp_v], dim=-1), nv, qp


def gen_sparse_scene_2d(B: int, H: int = 32, W: int = 32, K: int = 16, C: int = 16, hot_frac: float = 0.125):
    nty, ntx = H // 4, W // 4
    n_tiles = nty * ntx
    n_hot = max(1, int(round(n_tiles * hot_frac)))
    tk = F.normalize(torch.randn(B, 1, 1, K, device=DEV), dim=-1).expand(B, n_tiles, 16, K).clone()
    tv = (torch.randn(B, 1, 1, C, device=DEV) * 0.6).expand(B, n_tiles, 16, C).clone()
    tgt = tv.clone()
    qm = torch.zeros(B, n_tiles, 16, dtype=torch.bool, device=DEV)
    bgm = torch.zeros(B, n_tiles, 16, dtype=torch.bool, device=DEV)
    for b in range(B):
        perm = torch.randperm(n_tiles, device=DEV)
        hot, bg = perm[:n_hot], perm[n_hot:]
        bgm[b, bg[:8], 0] = True; tv[b, bg[:8], 0] = 0.0
        ka = F.normalize(torch.randn(n_hot, K, device=DEV), dim=-1); va = torch.randn(n_hot, C, device=DEV) * 1.8
        kb = F.normalize(torch.randn(n_hot, K, device=DEV), dim=-1); vb = torch.randn(n_hot, C, device=DEV) * 1.8
        tk[b, hot, 0:6] = ka.unsqueeze(1); tv[b, hot, 0:6] = va.unsqueeze(1); tgt[b, hot, 0:6] = va.unsqueeze(1)
        tk[b, hot, 6:12] = kb.unsqueeze(1); tv[b, hot, 6:12] = vb.unsqueeze(1); tgt[b, hot, 6:12] = vb.unsqueeze(1)
        tk[b, hot, 12] = ka; tv[b, hot, 12] = 0.0; tgt[b, hot, 12] = va; qm[b, hot, 12] = True
        tk[b, hot, 13] = kb; tv[b, hot, 13] = 0.0; tgt[b, hot, 13] = vb; qm[b, hot, 13] = True
        tk[b, hot, 14:16] = F.normalize(torch.randn(n_hot, 2, K, device=DEV), dim=-1)
        tv[b, hot, 14:16] = torch.randn(n_hot, 2, C, device=DEV)
    def _u(t, c=None):
        sh = (B, nty, ntx, 4, 4, c) if c else (B, nty, ntx, 4, 4)
        p = (0, 1, 3, 2, 4, 5) if c else (0, 1, 3, 2, 4)
        return t.view(*sh).permute(*p).reshape(B, H * W, *([c] if c else []))
    return torch.cat([_u(tk, K), _u(tv, C)], dim=-1), _u(tgt, C), _u(qm), _u(bgm)


def gen_dual_gi_2d(B: int, H: int = 32, W: int = 32, K: int = 16, C: int = 16):
    g_col = torch.randn(B, 1, 1, C, device=DEV)
    iy = torch.randint(1, H // 4 - 1, (B,), device=DEV) * 4
    ix = torch.randint(1, W // 4 - 1, (B,), device=DEV) * 4
    kg = torch.zeros(B, H, W, K, device=DEV); vg = torch.zeros(B, H, W, C, device=DEV)
    tg = g_col.expand(B, H, W, C).clone()
    kg[:, 0, 0, 0] = 3.0; vg[:, 0, 0] = g_col[:, 0, 0]
    pa = torch.randn(B, C, device=DEV) * 1.5; pb = -pa
    for b in range(B):
        y0, x0 = int(iy[b]), int(ix[b])
        kg[b, y0 : y0 + 4, x0 : x0 + 4, 1] = 3.0
        for dy in range(4):
            for dx in range(4):
                ev = ((dy + dx) % 2 == 0)
                kg[b, y0 + dy, x0 + dx, 2] = 1.0 if ev else -1.0
                if dy < 2:
                    vg[b, y0 + dy, x0 + dx] = pa[b] if ev else pb[b]
                tg[b, y0 + dy, x0 + dx] = pa[b] if ev else pb[b]
    return torch.cat([kg.view(B, H * W, K), vg.view(B, H * W, C)], dim=-1), tg.view(B, H * W, C)


def gen_bidir_1d(B: int, T: int = 1024, K: int = 16, C: int = 16):
    n_sp = T // 32; n_hot = max(1, n_sp // 8)
    tk = F.normalize(torch.randn(B, 1, 1, K, device=DEV), dim=-1).expand(B, n_sp, 32, K).clone()
    tv = (torch.randn(B, 1, 1, C, device=DEV) * 0.5).expand(B, n_sp, 32, C).clone()
    tg = tv.clone(); qm = torch.zeros(B, n_sp, 32, dtype=torch.bool, device=DEV)
    for b in range(B):
        hot = torch.randperm(n_sp - 2, device=DEV)[:n_hot] + 1
        ka = F.normalize(torch.randn(n_hot, K, device=DEV), dim=-1); va = torch.randn(n_hot, C, device=DEV) * 1.8
        kb = F.normalize(torch.randn(n_hot, K, device=DEV), dim=-1); vb = torch.randn(n_hot, C, device=DEV) * 1.8
        tk[b, hot, 0:12] = ka.unsqueeze(1); tv[b, hot, 0:12] = va.unsqueeze(1); tg[b, hot, 0:12] = va.unsqueeze(1)
        tk[b, hot, 12:24] = kb.unsqueeze(1); tv[b, hot, 12:24] = vb.unsqueeze(1); tg[b, hot, 12:24] = vb.unsqueeze(1)
        tk[b, hot, 28] = ka; tv[b, hot, 28] = 0.0; tg[b, hot, 28] = va; qm[b, hot, 28] = True
        tk[b, hot, 29] = kb; tv[b, hot, 29] = 0.0; tg[b, hot, 29] = vb; qm[b, hot, 29] = True
        gk = F.normalize(torch.randn(K, device=DEV), dim=-1); gv = torch.randn(C, device=DEV) * 2.0
        tk[b, 0, 0] = gk; tv[b, 0, 0] = gv
        tk[b, -1, 31] = gk; tv[b, -1, 31] = 0.0; tg[b, -1, 31] = gv; qm[b, -1, 31] = True
    return torch.cat([tk.reshape(B, T, K), tv.reshape(B, T, C)], dim=-1), tg.reshape(B, T, C), qm.reshape(B, T)


def gen_occluded_nd_stream(B: int, T: int, N_sp: int, K: int = 16, C: int = 16):
    vk = F.normalize(torch.randn(B, 1, 1, K, device=DEV), dim=-1).expand(B, T, N_sp, K).clone()
    vv = (torch.randn(B, 1, 1, C, device=DEV) * 0.5).expand(B, T, N_sp, C).clone()
    tg = vv.clone(); qm = torch.zeros((B, T, N_sp), dtype=torch.bool, device=DEV)
    for b in range(B):
        ka = F.normalize(torch.randn(K, device=DEV), dim=-1); va = torch.randn(C, device=DEV) * 2.0
        kb = F.normalize(torch.randn(K, device=DEV), dim=-1); vb = torch.randn(C, device=DEV) * 2.0
        vk[b, 0, 2:10] = ka; vv[b, 0, 2:10] = va
        vk[b, 0, N_sp // 2 : N_sp // 2 + 8] = kb; vv[b, 0, N_sp // 2 : N_sp // 2 + 8] = vb
        for tf in (T - 2, T - 1):
            pa = int(torch.randint(0, N_sp // 2, (1,)).item())
            pb = int(torch.randint(N_sp // 2, N_sp, (1,)).item())
            vk[b, tf, pa] = ka; vv[b, tf, pa] = 0.0; tg[b, tf, pa] = va; qm[b, tf, pa] = True
            vk[b, tf, pb] = kb; vv[b, tf, pb] = 0.0; tg[b, tf, pb] = vb; qm[b, tf, pb] = True
    return torch.cat([vk, vv], dim=-1).reshape(B, T * N_sp, K + C), tg.reshape(B, T * N_sp, C), qm.reshape(B, T * N_sp)


def main():
    print(f"=== BEAst Multi-Dimensional Sins Suite on {torch.cuda.get_device_name(0)} ===")

    # 1. 2D Sin II 950:1 Needle
    torch.manual_seed(42)
    m = MiniTrunk(lambda i: BEAstGlobal(256, 4, tree_sides=(16, 8, 4), keep_fracs=(0.50, 0.35, 0.35), dims_local=(32, 24, 16), staggered=(i % 2 == 1))).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(240):
        opt.zero_grad(set_to_none=True)
        x, t, qp = gen_sin2_2d(8, 32, 32)
        F.mse_loss(m(x, (32, 32))[torch.arange(8, device=DEV), qp], t).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x1, t1, q1 = gen_sin2_2d(16, 32, 32); s32 = _cos_acc(m(x1, (32, 32))[torch.arange(16, device=DEV), q1], t1)
        x2, t2, q2 = gen_sin2_2d(16, 48, 48); s48 = _cos_acc(m(x2, (48, 48))[torch.arange(16, device=DEV), q2], t2)
    print(f"  [2D Sin II 950:1]    BEAstGlobal(Quadtree 6.1%) -> 32x32={s32:6.2f}% | ZS 48x48={s48:6.2f}%")
    del m, opt; torch.cuda.empty_cache()

    # 2. 2D Unsupervised Sparse Hot Faces
    torch.manual_seed(42)
    m = MiniTrunk(lambda i: BEAstGlobal(256, 4, tree_sides=(16, 8, 4), keep_fracs=(0.50, 0.35, 0.35), dims_local=(32, 24, 16), staggered=(i % 2 == 1))).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(220):
        opt.zero_grad(set_to_none=True)
        x, t, qm, bgm = gen_sparse_scene_2d(8, 32, 32)
        o = m(x, (32, 32))
        (F.mse_loss(o[qm], t[qm]) + 0.5 * F.mse_loss(o[bgm], t[bgm])).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x1, t1, q1, _ = gen_sparse_scene_2d(16, 32, 32); o1 = m(x1, (32, 32))
        x2, t2, q2, _ = gen_sparse_scene_2d(8, 48, 48); o2 = m(x2, (48, 48))
        print(f"  [2D Sparse Faces]    BEAstGlobal(Quadtree 6.1%) -> 32x32={_cos_acc(o1[q1], t1[q1]):6.2f}% | ZS 48x48={_cos_acc(o2[q2], t2[q2]):6.2f}%")
    del m, opt; torch.cuda.empty_cache()

    # 3. 2D Dual-Scale GI
    torch.manual_seed(42)
    m = MiniTrunk(lambda i: BEAstGlobal(256, 4, tree_sides=(16, 8, 4), keep_fracs=(0.50, 0.35, 0.35), dims_local=(32, 24, 16), staggered=(i % 2 == 1))).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        x, t = gen_dual_gi_2d(8, 32, 32)
        F.mse_loss(m(x, (32, 32)), t).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x1, t1 = gen_dual_gi_2d(16, 32, 32); s1 = _cos_acc(m(x1, (32, 32)), t1)
        x2, t2 = gen_dual_gi_2d(16, 48, 48); s2 = _cos_acc(m(x2, (48, 48)), t2)
    print(f"  [2D Dual-Scale GI]   BEAstGlobal(Quadtree 6.1%) -> 32x32={s1:6.2f}% | ZS 48x48={s2:6.2f}%")
    del m, opt; torch.cuda.empty_cache()

    # 4. 1D Bidir Genomics
    torch.manual_seed(42)
    m = MiniTrunk(lambda i: BEAstGlobal(256, 4, tree_sides=(128, 64, 32), keep_fracs=(0.50, 0.35, 0.35), dims_local=(32, 24, 16))).to(DEV, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(m.parameters(), lr=1.8e-3, weight_decay=1e-4)
    for _ in range(220):
        opt.zero_grad(set_to_none=True)
        x, t, qm = gen_bidir_1d(8, 1024)
        F.mse_loss(m(x.bfloat16(), (1024,)).float()[qm], t[qm]).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x1, t1, q1 = gen_bidir_1d(12, 1024); c1 = _cos_acc(m(x1.bfloat16(), (1024,)).float()[q1], t1[q1])
        x4, t4, q4 = gen_bidir_1d(6, 4096); c4 = _cos_acc(m(x4.bfloat16(), (4096,)).float()[q4], t4[q4])
    print(f"  [1D Bidir Genomics]  BEAstGlobal(Binary Tree)   -> T=1K ={c1:6.2f}% | ZS T=4K ={c4:6.2f}%")
    del m, opt; torch.cuda.empty_cache()

    # 5. 3D Causal Video Occlusion (data-dep DDGI + 2D Quadtree!)
    torch.manual_seed(42)
    m = MiniTrunk(lambda i: BEAstStream(192, 4, tree_sides=(16, 8, 4), keep_fracs=(0.50, 0.35, 0.35), dims_local=(32, 24, 16)), dim=192).to(DEV, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=1e-4)
    for _ in range(220):
        opt.zero_grad(set_to_none=True)
        x, t, qm = gen_occluded_nd_stream(8, T=6, N_sp=256)
        F.mse_loss(m(x.bfloat16(), (6, 16, 16)).float()[qm], t[qm]).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x6, t6, q6 = gen_occluded_nd_stream(16, T=6, N_sp=256); a6 = _cos_acc(m(x6.bfloat16(), (6, 16, 16)).float()[q6], t6[q6])
        x10, t10, q10 = gen_occluded_nd_stream(12, T=10, N_sp=256); a10 = _cos_acc(m(x10.bfloat16(), (10, 16, 16)).float()[q10], t10[q10])
    print(f"  [3D Video Occlusion] BEAstStream(DDGI+Quadtree) -> T=6  ={a6:6.2f}% | ZS T=10 ={a10:6.2f}%")
    del m, opt; torch.cuda.empty_cache()

    # 6. 4D Causal Volumetric Video (data-dep DDGI + 3D Octree!)
    torch.manual_seed(42)
    m = MiniTrunk(lambda i: BEAstStream(192, 4, tree_sides=(4, 2), keep_fracs=(0.50, 0.50), dims_local=(32, 16)), dim=192).to(DEV, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=1e-4)
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        x, t, qm = gen_occluded_nd_stream(8, T=4, N_sp=64)
        F.mse_loss(m(x.bfloat16(), (4, 4, 4, 4)).float()[qm], t[qm]).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        x4, t4, q4 = gen_occluded_nd_stream(16, T=4, N_sp=64); a4 = _cos_acc(m(x4.bfloat16(), (4, 4, 4, 4)).float()[q4], t4[q4])
        x8, t8, q8 = gen_occluded_nd_stream(12, T=8, N_sp=64); a8 = _cos_acc(m(x8.bfloat16(), (8, 4, 4, 4)).float()[q8], t8[q8])
    print(f"  [4D VolVideo Occl.]  BEAstStream(DDGI+Octree)   -> T=4  ={a4:6.2f}% | ZS T=8  ={a8:6.2f}%")
    del m, opt; torch.cuda.empty_cache()

    # 7. 2D XL 4K Native FP16 Speed & VRAM (`dim=1536, 24 heads`)
    m_xl = BEAstGlobal(1536, 24, tree_sides=(16, 8, 4), keep_fracs=(0.50, 0.35, 0.35), dims_local=(32, 24, 16)).to(DEV, dtype=torch.float16).eval()
    n_p = sum(p.numel() for p in m_xl.parameters()) / 1e6
    cols = []
    for H, W, lbl in [(32, 32, "512p"), (64, 64, "1024p"), (128, 128, "2048p"), (256, 256, "4K")]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(DEV)
        x = torch.randn(1, H * W, 1536, device=DEV, dtype=torch.float16)
        with torch.no_grad():
            _ = m_xl(x, (H, W))
        torch.cuda.synchronize()
        iters = 8 if H <= 64 else 3
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(iters):
                y = m_xl(x, (H, W))
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / iters
        gb = torch.cuda.max_memory_allocated(DEV) / (1024 ** 3)
        assert torch.isfinite(y).all()
        cols.append(f"{lbl}:{ms:5.1f}ms/{gb:4.2f}G")
    print(f"  [2D XL ({n_p:.2f}M)]    " + " | ".join(cols))


if __name__ == "__main__":
    main()
