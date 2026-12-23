"""
BEAstStream: Causal Time × Bidirectional k-D Space (3D Video, 4D Volumetric Video)
==================================================================================

Combines:
  - Stage 1 (Temporal DDGI World Cache): Data-dependent frame retention `gamma_t(x_bar_t)`
    (automatically flushes on scene cuts while keeping high persistence on smooth motion!)
    over the 96x96 L2 Born-Kriging global state (`O(1)` memory in video length `T`).
  - Stage 2 & 3 (Per-Frame Spatial Morton 2^k-Tree Multigrid V-Cycle):
      - 3D Video `(T, H, W)`     -> 2D Quadtree (`b = 4`) per frame
      - 4D VolVideo `(T, D, H, W)` -> 3D Octree (`b = 8`) per frame
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    apply_nd_partial_rope,
    build_nd_partial_rope,
    sym_cholesky_solve,
    triton_l2_born_lift96,
)
from .ops import CastedLinear, ddgi_prefix_scan, kriging_ridge, morton_multigrid_vcycle


class BEAstStream(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        *,
        tree_sides: Tuple[int, ...] = (16, 8, 4),
        keep_fracs: Tuple[float, ...] = (0.50, 0.35, 0.35),
        dims_local: Tuple[int, ...] = (32, 24, 16),
        staggered: bool = False,
        use_out_gate: bool = False,
        zero_init_proj: bool = False,
        casted_linear: bool = True,
    ):
        super().__init__()
        assert dim % n_heads == 0
        assert len(tree_sides) == len(keep_fracs) == len(dims_local)
        for i in range(1, len(tree_sides)):
            assert tree_sides[i - 1] == 2 * tree_sides[i]

        self.dim = dim
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.tree_sides = tree_sides
        self.keep_fracs = keep_fracs
        self.dims_local = dims_local
        self.n_levels = len(tree_sides)
        self.staggered = staggered
        self.use_out_gate = use_out_gate
        self.d_far_in = 12
        self.d_loc_max = max(dims_local)

        Lin = CastedLinear if casted_linear else nn.Linear
        self.c_v = Lin(dim, dim, bias=False)
        self.c_qk = Lin(dim, n_heads * 2 * (self.d_far_in + self.d_loc_max), bias=False)
        self.c_gate = Lin(dim, dim, bias=False) if use_out_gate else None
        self.c_proj = Lin(dim, dim, bias=False)
        if zero_init_proj:
            self.c_proj.weight.data.zero_()

        n_ctrl = 2 + 2 * self.n_levels
        self.ctrl_proj = nn.Linear(dim, n_heads * n_ctrl, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[: n_heads * (1 + self.n_levels)].fill_(-0.5)
            self.ctrl_proj.bias[n_heads * (1 + self.n_levels) : n_heads * (1 + 2 * self.n_levels)].fill_(-1.5)
            self.ctrl_proj.bias[n_heads * (1 + 2 * self.n_levels) :].fill_(0.0)

        # Data-dependent per-frame DDGI retention `gamma_t(x_bar_t)` (scene-cut aware!)
        self.gamma_proj = nn.Linear(dim, n_heads, bias=True)
        with torch.no_grad():
            self.gamma_proj.weight.zero_()
            self.gamma_proj.bias.copy_(torch.linspace(1.0, 2.5, n_heads))

        self.log_lam_far = nn.Parameter(torch.zeros(n_heads, 96))
        self.res_weight = nn.Parameter(torch.ones(1, n_heads, 1))
        self.log_lam_locs = nn.ParameterList([nn.Parameter(torch.full((n_heads, dk), -1.0)) for dk in dims_local])
        self.out_norm = nn.RMSNorm(self.hd, eps=1e-6) if use_out_gate else None

    def forward(self, x: torch.Tensor, grid_shape: Tuple[int, ...]) -> torch.Tensor:
        """x: `(B, T * N_sp, D)`, grid_shape: `(T, H, W)` or `(T, D, H, W)`."""
        B, N, D = x.shape
        T_f = grid_shape[0]
        sp_shape = grid_shape[1:]
        N_sp = N // T_f
        Hh, hd, M = self.n_heads, self.hd, B * self.n_heads
        nL, dt = self.n_levels, x.dtype

        v = self.c_v(x).view(B, N, Hh, hd).transpose(1, 2)
        qk = self.c_qk(x).view(B, N, Hh, -1).transpose(1, 2)
        qf_raw, kf_raw, ql_raw, kl_raw = torch.split(
            qk, [self.d_far_in, self.d_far_in, self.d_loc_max, self.d_loc_max], dim=-1
        )
        ctrl = self.ctrl_proj(x).view(B, N, Hh, -1).transpose(1, 2)
        b0 = torch.sigmoid(ctrl[..., 0:1])
        betas_loc = torch.sigmoid(ctrl[..., 1 : 1 + nL])
        alphas_loc = ctrl[..., 1 + nL : 1 + 2 * nL]
        comp_hint = ctrl[..., -1:]

        # Stage 1: Frame-Causal Data-Dependent DDGI L2 Born-Kriging (`j <= m`, 0 future-frame leak!)
        cos_g, sin_g = build_nd_partial_rope(sp_shape, self.d_far_in, x.device, dt, theta=100.0)
        q_u = apply_nd_partial_rope(F.normalize(qf_raw.float(), dim=-1, eps=1e-6).to(dt).view(B, Hh, T_f, N_sp, self.d_far_in), cos_g, sin_g)
        k_u = apply_nd_partial_rope(F.normalize(kf_raw.float(), dim=-1, eps=1e-6).to(dt).view(B, Hh, T_f, N_sp, self.d_far_in), cos_g, sin_g)
        qf = triton_l2_born_lift96(q_u)  # (B, Hh, T_f, N_sp, 96)
        kf = triton_l2_born_lift96(k_u)

        kf_f = kf.reshape(M * T_f, N_sp, 96).float()
        vf_f = v.reshape(M * T_f, N_sp, hd).float()
        b0_f = b0.reshape(M * T_f, N_sp, 1).float()
        dGR = torch.bmm((kf_f * b0_f).transpose(-2, -1), torch.cat([kf_f, vf_f], dim=-1)).view(M, T_f, 96 * (96 + hd))
        dM = b0_f.sum(dim=1).view(M, T_f, 1)
        dGRM = torch.cat([dGR, dM], dim=-1)

        # Data-dependent per-frame retention from each frame's spatial mean `x_bar_t` (strictly frame-causal!)
        x_bar = x.view(B, T_f, N_sp, D).mean(dim=2)                             # (B, T_f, D)
        g_logits = self.gamma_proj(x_bar).float().transpose(1, 2)               # (B, Hh, T_f)
        log_g = F.logsigmoid(g_logits)
        gamma = torch.sigmoid(g_logits)
        # DDGI EMA input scale: `(1 - gamma_j)` for `j >= 1`, `1.0` for `j = 0` -> stationary mass!
        ema_scale = torch.ones((B, Hh, 1, T_f), device=x.device, dtype=torch.float32)
        if T_f > 1:
            ema_scale[:, :, :, 1:] = (1.0 - gamma[:, :, 1:]).unsqueeze(2)

        GRM = ddgi_prefix_scan(dGRM, log_g, valid_pair=None, ema_input_scale=ema_scale)
        GR2 = GRM[:, :, :-1].reshape(M * T_f, 96, 96 + hd)
        G_all, R_all = GR2[:, :, :96].contiguous(), GR2[:, :, 96:].contiguous()
        M_all = GRM[:, :, -1:].reshape(M * T_f, 1)

        lam_f = kriging_ridge(self.log_lam_far)
        n_scale = (M_all / 256.0).clamp_min(0.25)
        lam_b = lam_f.unsqueeze(0).unsqueeze(2).expand(B, -1, T_f, -1).reshape(M * T_f, 96) * n_scale
        S_all = sym_cholesky_solve(G_all + torch.diag_embed(lam_b), R_all).to(dt)
        I0 = torch.bmm(qf.reshape(M * T_f, N_sp, 96), S_all).view(B, Hh, N, hd)

        # Stage 2 & 3: Per-Frame Spatial Morton 2^k-Tree Multigrid V-Cycle on `V - I0`
        def _to_f(t: torch.Tensor, c: int) -> torch.Tensor:
            return t.view(B, Hh, T_f, N_sp, c).permute(0, 2, 1, 3, 4).reshape(B * T_f * Hh, N_sp, c)

        I_sp = morton_multigrid_vcycle(
            _to_f(ql_raw, self.d_loc_max),
            _to_f(kl_raw, self.d_loc_max),
            _to_f(v, hd),
            _to_f(I0, hd),
            _to_f(betas_loc, nL),
            _to_f(alphas_loc, nL),
            _to_f(comp_hint, 1),
            self.res_weight,
            self.log_lam_locs,
            spatial_shape=sp_shape,
            tree_sides=self.tree_sides,
            keep_fracs=self.keep_fracs,
            dims_local=self.dims_local,
            B_eff=B * T_f,
            staggered=self.staggered,
        )
        I_final = I_sp.view(B, T_f, Hh, N_sp, hd).permute(0, 2, 1, 3, 4).reshape(B, Hh, N, hd)

        if self.use_out_gate and self.c_gate is not None and self.out_norm is not None:
            y = self.out_norm(I_final).transpose(1, 2).contiguous().view(B, N, D)
            return self.c_proj(y * F.silu(self.c_gate(x)))
        return self.c_proj(I_final.transpose(1, 2).contiguous().view(B, N, D))
