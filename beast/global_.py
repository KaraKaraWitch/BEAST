"""
BEAstGlobal: Bidirectional N-Dimensional Coarse-to-Fine O(N) Attention
======================================================================

For any bidirectional k-D grid `grid_shape = (S_1, ..., S_k)`:
  - 1D Genomics / Audio / Encoders: `grid_shape = (T,)`,       `tree_sides = (128, 64, 32)` (Binary Tree)
  - 2D Images (DiT / ViT / Kanata): `grid_shape = (H, W)`,     `tree_sides = (16, 8, 4)`    (Quadtree)
  - 3D Volumetric / Meshes:         `grid_shape = (D, H, W)`,  `tree_sides = (4, 2)`        (Octree)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import CastedLinear, l2_born_global_solve, morton_multigrid_vcycle


class BEAstGlobal(nn.Module):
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
            assert tree_sides[i - 1] == 2 * tree_sides[i], f"tree_sides must halve dyadically, got {tree_sides}"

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

        # [beta_0, beta_1..L, alpha_1..L, comp_hint]
        n_ctrl = 2 + 2 * self.n_levels
        self.ctrl_proj = nn.Linear(dim, n_heads * n_ctrl, bias=True)
        with torch.no_grad():
            self.ctrl_proj.bias[: n_heads * (1 + self.n_levels)].fill_(-0.5)
            self.ctrl_proj.bias[n_heads * (1 + self.n_levels) : n_heads * (1 + 2 * self.n_levels)].fill_(-1.5)
            self.ctrl_proj.bias[n_heads * (1 + 2 * self.n_levels) :].fill_(0.0)

        self.log_lam_far = nn.Parameter(torch.zeros(n_heads, 96))
        self.res_weight = nn.Parameter(torch.ones(1, n_heads, 1))
        self.log_lam_locs = nn.ParameterList([nn.Parameter(torch.full((n_heads, dk), -1.0)) for dk in dims_local])
        self.out_norm = nn.RMSNorm(self.hd, eps=1e-6) if use_out_gate else None

    def forward(self, x: torch.Tensor, grid_shape: Tuple[int, ...]) -> torch.Tensor:
        B, N, D = x.shape
        Hh, hd, M = self.n_heads, self.hd, B * self.n_heads
        nL = self.n_levels

        v = self.c_v(x).view(B, N, Hh, hd).transpose(1, 2)
        qk = self.c_qk(x).view(B, N, Hh, -1).transpose(1, 2)
        qf_raw, kf_raw, ql_raw, kl_raw = torch.split(
            qk, [self.d_far_in, self.d_far_in, self.d_loc_max, self.d_loc_max], dim=-1
        )
        ctrl = self.ctrl_proj(x).view(B, N, Hh, -1).transpose(1, 2)
        b0 = torch.sigmoid(ctrl[..., 0:1])
        betas_loc = torch.sigmoid(ctrl[..., 1 : 1 + nL]).reshape(M, N, nL)
        alphas_loc = ctrl[..., 1 + nL : 1 + 2 * nL].reshape(M, N, nL)
        comp_hint = ctrl[..., -1:].reshape(M, N, 1)

        # Stage 1: Global L2 Born-Kriging
        I0 = l2_born_global_solve(qf_raw, kf_raw, v, b0, self.log_lam_far, grid_shape)

        # Stage 2 & 3: Sparse Morton 2^k-Tree Multigrid V-Cycle on `V - I0`
        I_final = morton_multigrid_vcycle(
            ql_raw.reshape(M, N, self.d_loc_max),
            kl_raw.reshape(M, N, self.d_loc_max),
            v.reshape(M, N, hd),
            I0.reshape(M, N, hd),
            betas_loc,
            alphas_loc,
            comp_hint,
            self.res_weight,
            self.log_lam_locs,
            spatial_shape=grid_shape,
            tree_sides=self.tree_sides,
            keep_fracs=self.keep_fracs,
            dims_local=self.dims_local,
            B_eff=B,
            staggered=self.staggered,
        ).view(B, Hh, N, hd)

        if self.use_out_gate and self.c_gate is not None and self.out_norm is not None:
            y = self.out_norm(I_final).transpose(1, 2).contiguous().view(B, N, D)
            return self.c_proj(y * F.silu(self.c_gate(x)))
        return self.c_proj(I_final.transpose(1, 2).contiguous().view(B, N, D))
