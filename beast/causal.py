"""
BEAstCausal: Strictly Token-Causal 1D Attention for Autoregressive LLMs
=======================================================================

Upgrades included:
  - #1 Data-Dependent Chunk Forget Gate `gamma_j(x_bar_j)` computed strictly on past chunks `0..m-1`
       (0.00 future leak, closed-form `cumsum` prefix scan, zero graph breaks!).
  - #2 Seam-Free Local Residual Window (`overlap_size = chunk_size` default):
       Every token `< C` positions back is 100% exact; every token `>= C` back is in `(G, R)`.
  - Exact EOS Document-Boundary Isolation (`doc_ids`) across both Level-0 scan & Level-1 window.
  - Constant-Memory `O(1)` Autoregressive Decode (`init_state()` + `step_token()`) matching parallel
    `forward()` to machine precision!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    apply_nd_partial_rope,
    build_nd_partial_rope,
    sym_cholesky_solve,
    triton_l2_born_lift96,
)
from .ops import CastedLinear, ddgi_prefix_scan, kriging_ridge


@dataclass
class BEAstCausalState:
    G_hist: torch.Tensor       # (B*Hh, 96, 96) FP32 running Gram
    R_hist: torch.Tensor       # (B*Hh, 96, hd) FP32 running RHS
    mass_hist: torch.Tensor    # (B*Hh, 1)      FP32 running effective mass
    conv_ring: torch.Tensor    # (B, D, 3)      4-tap causal short-conv state
    chunk_x_sum: torch.Tensor  # (B, D)         running sum of current chunk inputs for data-dep gamma_j(x_bar_j)!
    chunk_kf: torch.Tensor     # (B, Hh, C, 96)
    chunk_v: torch.Tensor      # (B, Hh, C, hd)
    chunk_b0: torch.Tensor     # (B, Hh, C, 1)
    ov_kl: torch.Tensor        # (B, Hh, W_ov, d_local)
    ov_res: torch.Tensor       # (B, Hh, W_ov, hd)
    cur_kl: torch.Tensor       # (B, Hh, C, d_local)
    cur_res: torch.Tensor      # (B, Hh, C, hd)
    pos: int


class BEAstCausal(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        *,
        chunk_size: int = 128,
        overlap_size: Optional[int] = None,  # defaults to `chunk_size` (0 dead seam!)
        d_local: int = 64,
        use_short_conv: bool = True,
        use_value_residual: bool = False,
        zero_init_proj: bool = False,
        casted_linear: bool = True,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.chunk_size = chunk_size
        self.overlap_size = chunk_size if overlap_size is None else overlap_size
        assert self.overlap_size <= chunk_size
        self.d_far_in = 12
        self.d_far_feat = 96
        self.d_local = d_local
        self.use_value_residual = use_value_residual

        Lin = CastedLinear if casted_linear else nn.Linear

        if use_short_conv:
            self.short_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim, bias=False)
            with torch.no_grad():
                self.short_conv.weight.zero_()
                self.short_conv.weight[:, 0, -1] = 1.0
        else:
            self.short_conv = None

        self.c_v = Lin(dim, dim, bias=False)
        self.c_qk = Lin(dim, n_heads * 2 * (self.d_far_in + self.d_local), bias=False)
        self.c_proj = Lin(dim, dim, bias=False)
        if zero_init_proj:
            self.c_proj.weight.data.zero_()

        self.lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if use_value_residual else None

        # Per-token write opacity beta_0 + residual gain alpha_1
        self.ctrl_proj = nn.Linear(dim, n_heads * 2, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[:n_heads].fill_(-0.5)
            self.ctrl_proj.bias[n_heads:].fill_(0.0)

        # #1 Data-dependent chunk retention gate `gamma_j(x_bar_j)` (zero-weight init -> smooth bias at step 0!)
        self.gamma_proj = nn.Linear(dim, n_heads, bias=True)
        with torch.no_grad():
            self.gamma_proj.weight.zero_()
            self.gamma_proj.bias.copy_(torch.linspace(2.5, 4.5, n_heads))

        self.log_lam_far = nn.Parameter(torch.zeros(n_heads, self.d_far_feat))
        self.q_loc_norm = nn.RMSNorm(self.d_local, eps=1e-6)
        self.k_loc_norm = nn.RMSNorm(self.d_local, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,                               # (B, T, D)
        *,
        value_embed: Optional[torch.Tensor] = None,    # optional U-Net vte `(B, T, D)`
        doc_ids: Optional[torch.Tensor] = None,        # optional `(B, T)` EOS document IDs
    ) -> torch.Tensor:
        B, T, D = x.shape
        Hh, hd, M = self.n_heads, self.hd, B * self.n_heads
        C, W_ov, df = self.chunk_size, self.overlap_size, self.d_far_feat
        dt = x.dtype

        v = self.c_v(x).view(B, T, Hh, hd)
        if self.use_value_residual and value_embed is not None and self.lambdas is not None:
            v = self.lambdas[0] * v + self.lambdas[1] * value_embed.view_as(v)
        v = v.transpose(1, 2)  # (B, Hh, T, hd)

        x_qk = self.short_conv(F.pad(x.transpose(1, 2), (3, 0))).transpose(1, 2) if self.short_conv is not None else x
        qk = self.c_qk(x_qk).view(B, T, Hh, -1).transpose(1, 2)
        qf_raw, kf_raw, ql_raw, kl_raw = torch.split(
            qk, [self.d_far_in, self.d_far_in, self.d_local, self.d_local], dim=-1
        )
        ctrl = self.ctrl_proj(x).view(B, T, Hh, 2).transpose(1, 2)
        b0 = torch.sigmoid(ctrl[..., 0:1])
        alpha1 = torch.sigmoid(ctrl[..., 1:2])

        # Stage 1: Data-Dependent Chunked DDGI L2 Born-Kriging (strictly `j < m`, 0 future leak!)
        cos_g, sin_g = build_nd_partial_rope((T,), self.d_far_in, x.device, dt, theta=10000.0)
        qf = triton_l2_born_lift96(apply_nd_partial_rope(F.normalize(qf_raw.float(), dim=-1, eps=1e-6).to(dt), cos_g, sin_g))
        kf = triton_l2_born_lift96(apply_nd_partial_rope(F.normalize(kf_raw.float(), dim=-1, eps=1e-6).to(dt), cos_g, sin_g))

        pad_t = (C - T % C) % C
        Tp = T + pad_t
        Mc = Tp // C
        if pad_t > 0:
            x_p = F.pad(x, (0, 0, 0, pad_t))
            qf_p, kf_p, v_p, b0_p = F.pad(qf, (0, 0, 0, pad_t)), F.pad(kf, (0, 0, 0, pad_t)), F.pad(v, (0, 0, 0, pad_t)), F.pad(b0, (0, 0, 0, pad_t))
            doc_p = F.pad(doc_ids, (0, pad_t), value=-1) if doc_ids is not None else None
        else:
            x_p, qf_p, kf_p, v_p, b0_p, doc_p = x, qf, kf, v, b0, doc_ids

        if Mc > 1:
            Nc = Mc - 1
            kf_prev = kf_p.reshape(M, Mc, C, df)[:, :-1].reshape(M * Nc, C, df).float()
            vf_prev = v_p.reshape(M, Mc, C, hd)[:, :-1].reshape(M * Nc, C, hd).float()
            b0_prev_raw = b0_p.reshape(M, Mc, C, 1)[:, :-1].float()  # (M, Nc, C, 1)

            # Exact mid-chunk EOS isolation (fixes Attack 1 cross-doc leak!):
            #   - Writer side: only tokens belonging to chunk j's trailing document enter (dG_j, dR_j) & x_bar_j!
            #   - Reader side: only tokens belonging to chunk m's leading document read I0 from past chunks!
            if doc_p is not None:
                doc_ch = doc_p.view(B, Mc, C)
                writer_m = (doc_ch[:, :-1, :] == doc_ch[:, :-1, -1:]).float()   # (B, Nc, C)
                reader_m = (doc_ch[:, 1:, :] == doc_ch[:, 1:, :1]).float()      # (B, Nc, C)
                b0_prev = (b0_prev_raw * writer_m.unsqueeze(1).expand(B, Hh, Nc, C).reshape(M, Nc, C, 1)).reshape(M * Nc, C, 1)
                x_prev_ch = x_p.view(B, Mc, C, D)[:, :-1]
                x_bar_prev = (x_prev_ch * writer_m.unsqueeze(-1).to(dt)).sum(dim=2) / writer_m.sum(dim=2, keepdim=True).clamp_min(1.0).to(dt)
                # Reset carry whenever chunk r's leading doc != chunk r-1's trailing doc, OR chunk r had an internal EOS!
                m_idx = torch.arange(Nc, device=x.device)
                if Nc <= 1024:
                    valid_pair = (m_idx.unsqueeze(1) >= m_idx.unsqueeze(0)).unsqueeze(0) & (
                        doc_ch[:, 1:, 0].unsqueeze(2) == doc_ch[:, :-1, -1].unsqueeze(1)
                    )
                    doc_reset_after = None
                else:
                    valid_pair = None
                    # Reset before step r if step r's trailing doc != step r-1's trailing doc (r>=1)
                    doc_reset_after = torch.zeros((B, Nc), device=x.device, dtype=torch.bool)
                    doc_reset_after[:, 1:] = (doc_ch[:, 1:-1, -1] != doc_ch[:, :-2, -1])
            else:
                b0_prev = b0_prev_raw.reshape(M * Nc, C, 1)
                x_bar_prev = x_p.view(B, Mc, C, D)[:, :-1].mean(dim=2)
                reader_m = None
                valid_pair = None
                doc_reset_after = None

            dGR = torch.bmm((kf_prev * b0_prev).transpose(-2, -1), torch.cat([kf_prev, vf_prev], dim=-1)).view(M, Nc, df * (df + hd))
            dM = b0_prev.sum(dim=1).view(M, Nc, 1)
            dGRM = torch.cat([dGR, dM], dim=-1)

            log_g = F.logsigmoid(self.gamma_proj(x_bar_prev).float()).transpose(1, 2)  # (B, Hh, Nc)
            GRM = ddgi_prefix_scan(dGRM, log_g, valid_pair, doc_reset_after=doc_reset_after)
            GR2 = GRM[:, :, :-1].reshape(M * Nc, df, df + hd)
            G_all, R_all = GR2[:, :, :df].contiguous(), GR2[:, :, df:].contiguous()
            M_all = GRM[:, :, -1:].reshape(M * Nc, 1)

            lam_f = kriging_ridge(self.log_lam_far)
            n_scale = (M_all / float(C)).clamp_min(0.25)
            lam_b = lam_f.unsqueeze(0).unsqueeze(2).expand(B, -1, Nc, -1).reshape(M * Nc, df) * n_scale
            S_all = sym_cholesky_solve(G_all + torch.diag_embed(lam_b), R_all).to(dt)
            I0_tail = torch.bmm(qf_p.reshape(M, Mc, C, df)[:, 1:].reshape(M * Nc, C, df), S_all).view(M, Nc, C, hd)
            if reader_m is not None:
                # Zero out I0 for any token belonging to a brand-new doc starting mid-chunk m,
                # OR if chunk m's leading doc != chunk m-1's trailing doc (in O(Nc) super-block mode)!
                cont_m = (doc_ch[:, 1:, :1] == doc_ch[:, :-1, -1:]).float()     # (B, Nc, 1)
                r_mask = (reader_m * cont_m).unsqueeze(1).expand(B, Hh, Nc, C).reshape(M, Nc, C, 1).to(dt)
                I0_tail = I0_tail * r_mask
            I0_c0 = torch.zeros((M, 1, C, hd), device=x.device, dtype=dt)
            I0 = torch.cat([I0_c0, I0_tail], dim=1).reshape(B, Hh, Tp, hd)[:, :, :T, :]
        else:
            I0 = torch.zeros_like(v)

        # Stage 2 & 3: Seam-Free Causal Multigrid Residual (`E_0 = V - I_0`) over `(C, W_ov + C)`!
        cos_l, sin_l = build_nd_partial_rope((T,), self.d_local, x.device, dt, theta=10000.0)
        ql = apply_nd_partial_rope(self.q_loc_norm(ql_raw), cos_l, sin_l)
        kl = apply_nd_partial_rope(self.k_loc_norm(kl_raw), cos_l, sin_l)
        res = v - I0

        if pad_t > 0:
            ql_p, kl_p, res_p = F.pad(ql, (0, 0, 0, pad_t)), F.pad(kl, (0, 0, 0, pad_t)), F.pad(res, (0, 0, 0, pad_t))
        else:
            ql_p, kl_p, res_p = ql, kl, res

        ql_ch = ql_p.view(B, Hh, Mc, C, self.d_local)
        kl_ch = kl_p.view(B, Hh, Mc, C, self.d_local)
        res_ch = res_p.view(B, Hh, Mc, C, hd)

        if Mc > 1 and W_ov > 0:
            z_k = torch.zeros((B, Hh, 1, W_ov, self.d_local), device=x.device, dtype=dt)
            z_v = torch.zeros((B, Hh, 1, W_ov, hd), device=x.device, dtype=dt)
            kl_win = torch.cat([torch.cat([z_k, kl_ch[:, :, :-1, -W_ov:, :]], dim=2), kl_ch], dim=3)
            res_win = torch.cat([torch.cat([z_v, res_ch[:, :, :-1, -W_ov:, :]], dim=2), res_ch], dim=3)
            if doc_p is not None:
                doc_ch = doc_p.view(B, Mc, C)
                z_d = torch.full((B, 1, W_ov), -2, device=x.device, dtype=doc_p.dtype)
                doc_win = torch.cat([torch.cat([z_d, doc_ch[:, :-1, -W_ov:]], dim=1), doc_ch], dim=2)
            else:
                doc_ch = doc_win = None
        else:
            W_ov = 0
            kl_win, res_win = kl_ch, res_ch
            doc_ch = doc_win = (doc_p.view(B, Mc, C) if doc_p is not None else None)

        q_idx = torch.arange(C, device=x.device).unsqueeze(1) + W_ov
        k_idx = torch.arange(W_ov + C, device=x.device).unsqueeze(0)
        causal_m = (k_idx <= q_idx).view(1, 1, C, W_ov + C)

        if doc_ch is not None:
            full_m = causal_m & (doc_ch.unsqueeze(-1) == doc_win.unsqueeze(-2))
        else:
            full_m = causal_m.expand(B, Mc, -1, -1).clone()
            if W_ov > 0:
                full_m[:, 0, :, :W_ov] = False
        diag = torch.arange(C, device=x.device)
        full_m[:, :, diag, diag + W_ov] = True

        q_f = ql_ch.permute(0, 2, 1, 3, 4).reshape(B * Mc, Hh, C, self.d_local)
        k_f = kl_win.permute(0, 2, 1, 3, 4).reshape(B * Mc, Hh, W_ov + C, self.d_local)
        v_f = res_win.permute(0, 2, 1, 3, 4).reshape(B * Mc, Hh, W_ov + C, hd)
        m_f = full_m.reshape(B * Mc, 1, C, W_ov + C)

        dj = F.scaled_dot_product_attention(q_f, k_f, v_f, attn_mask=m_f)
        dj = dj.view(B, Mc, Hh, C, hd).permute(0, 2, 1, 3, 4).reshape(B, Hh, Tp, hd)[:, :, :T, :]
        I_final = I0 + alpha1 * dj
        return self.c_proj(I_final.transpose(1, 2).contiguous().view(B, T, D))

    # -----------------------------------------------------------------------
    # O(1) Constant-Memory Autoregressive Decode (Exact Match to `forward()`)
    # -----------------------------------------------------------------------
    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> BEAstCausalState:
        Hh, hd, C, W_ov = self.n_heads, self.hd, self.chunk_size, self.overlap_size
        return BEAstCausalState(
            G_hist=torch.zeros((batch_size * Hh, 96, 96), device=device, dtype=torch.float32),
            R_hist=torch.zeros((batch_size * Hh, 96, hd), device=device, dtype=torch.float32),
            mass_hist=torch.zeros((batch_size * Hh, 1), device=device, dtype=torch.float32),
            conv_ring=torch.zeros((batch_size, self.dim, 3), device=device, dtype=dtype),
            chunk_x_sum=torch.zeros((batch_size, self.dim), device=device, dtype=torch.float32),
            chunk_kf=torch.zeros((batch_size, Hh, C, 96), device=device, dtype=dtype),
            chunk_v=torch.zeros((batch_size, Hh, C, hd), device=device, dtype=dtype),
            chunk_b0=torch.zeros((batch_size, Hh, C, 1), device=device, dtype=dtype),
            ov_kl=torch.zeros((batch_size, Hh, W_ov, self.d_local), device=device, dtype=dtype),
            ov_res=torch.zeros((batch_size, Hh, W_ov, hd), device=device, dtype=dtype),
            cur_kl=torch.zeros((batch_size, Hh, C, self.d_local), device=device, dtype=dtype),
            cur_res=torch.zeros((batch_size, Hh, C, hd), device=device, dtype=dtype),
            pos=0,
        )

    def step_token(
        self,
        x_tok: torch.Tensor,                           # (B, 1, D)
        state: BEAstCausalState,
        *,
        value_embed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, BEAstCausalState]:
        B, _, D = x_tok.shape
        Hh, hd, M = self.n_heads, self.hd, B * self.n_heads
        C, W_ov, dt = self.chunk_size, self.overlap_size, x_tok.dtype
        t = state.pos
        r = t % C

        v = self.c_v(x_tok).view(B, 1, Hh, hd)
        if self.use_value_residual and value_embed is not None and self.lambdas is not None:
            v = self.lambdas[0] * v + self.lambdas[1] * value_embed.view_as(v)
        v = v.transpose(1, 2)

        if self.short_conv is not None:
            x_cat = torch.cat([state.conv_ring, x_tok.transpose(1, 2)], dim=-1)
            x_qk = self.short_conv(x_cat).transpose(1, 2)
            state.conv_ring.copy_(x_cat[:, :, 1:])
        else:
            x_qk = x_tok

        qk = self.c_qk(x_qk).view(B, 1, Hh, -1).transpose(1, 2)
        qf_raw, kf_raw, ql_raw, kl_raw = torch.split(
            qk, [self.d_far_in, self.d_far_in, self.d_local, self.d_local], dim=-1
        )
        ctrl = self.ctrl_proj(x_tok).view(B, 1, Hh, 2).transpose(1, 2)
        b0, alpha1 = torch.sigmoid(ctrl[..., 0:1]), torch.sigmoid(ctrl[..., 1:2])

        # Exact RoPE at position `t`
        cos_g, sin_g = build_nd_partial_rope((t + 1,), self.d_far_in, x_tok.device, dt, theta=10000.0)
        qf = triton_l2_born_lift96(apply_nd_partial_rope(F.normalize(qf_raw.float(), dim=-1, eps=1e-6).to(dt), cos_g[t : t + 1], sin_g[t : t + 1]))
        kf = triton_l2_born_lift96(apply_nd_partial_rope(F.normalize(kf_raw.float(), dim=-1, eps=1e-6).to(dt), cos_g[t : t + 1], sin_g[t : t + 1]))

        if t >= C:
            lam_f = kriging_ridge(self.log_lam_far)
            n_scale = (state.mass_hist / float(C)).clamp_min(0.25)
            lam_b = lam_f.unsqueeze(0).expand(B, -1, -1).reshape(M, 96) * n_scale
            S = sym_cholesky_solve(state.G_hist + torch.diag_embed(lam_b), state.R_hist).to(dt)
            I0 = torch.bmm(qf.reshape(M, 1, 96), S).view(B, Hh, 1, hd)
        else:
            I0 = torch.zeros((B, Hh, 1, hd), device=x_tok.device, dtype=dt)

        state.chunk_x_sum.add_(x_tok[:, 0, :].float())
        state.chunk_kf[:, :, r : r + 1, :] = kf
        state.chunk_v[:, :, r : r + 1, :] = v
        state.chunk_b0[:, :, r : r + 1, :] = b0

        cos_l, sin_l = build_nd_partial_rope((t + 1,), self.d_local, x_tok.device, dt, theta=10000.0)
        ql = apply_nd_partial_rope(self.q_loc_norm(ql_raw), cos_l[t : t + 1], sin_l[t : t + 1])
        kl = apply_nd_partial_rope(self.k_loc_norm(kl_raw), cos_l[t : t + 1], sin_l[t : t + 1])
        res = v - I0
        state.cur_kl[:, :, r : r + 1, :] = kl
        state.cur_res[:, :, r : r + 1, :] = res

        if t >= C and W_ov > 0:
            k_win = torch.cat([state.ov_kl, state.cur_kl[:, :, : r + 1, :]], dim=2)
            v_win = torch.cat([state.ov_res, state.cur_res[:, :, : r + 1, :]], dim=2)
        else:
            k_win = state.cur_kl[:, :, : r + 1, :]
            v_win = state.cur_res[:, :, : r + 1, :]

        dj = F.scaled_dot_product_attention(ql, k_win, v_win, is_causal=False)
        I_final = I0 + alpha1 * dj

        # Fold completed chunk using exact data-dependent `gamma_j(x_bar_j)`!
        if r == C - 1:
            kf_m = state.chunk_kf.reshape(M, C, 96).float()
            vf_m = state.chunk_v.reshape(M, C, hd).float()
            b0_m = state.chunk_b0.reshape(M, C, 1).float()
            kb_m = kf_m * b0_m
            dG = torch.bmm(kb_m.transpose(-2, -1), kf_m)
            dR = torch.bmm(kb_m.transpose(-2, -1), vf_m)
            dM = b0_m.sum(dim=1)

            x_bar = (state.chunk_x_sum / float(C)).to(dt)
            gamma = torch.sigmoid(self.gamma_proj(x_bar).float()).reshape(M, 1, 1)
            state.G_hist = gamma * state.G_hist + dG
            state.R_hist = gamma * state.R_hist + dR
            state.mass_hist = gamma.squeeze(-1) * state.mass_hist + dM
            state.chunk_x_sum.zero_()

            if W_ov > 0:
                state.ov_kl.copy_(state.cur_kl[:, :, -W_ov:, :])
                state.ov_res.copy_(state.cur_res[:, :, -W_ov:, :])

        state.pos = t + 1
        return self.c_proj(I_final.transpose(1, 2).contiguous().view(B, 1, D)), state
