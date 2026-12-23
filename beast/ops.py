"""
Shared BEAst Mathematical Primitives (`ops.py`):
  - `CastedLinear`: FP32 master weights, native BF16/FP16 forward matmuls.
  - `kriging_ridge`: Builds positive Ordinary Kriging ridge `(Lambda_{0,0} = 5e-3)`.
  - `ddgi_prefix_scan`: Closed-form data-dependent prefix scan `W @ dGRM` using per-group
    log-retention `log_gamma_j(x_bar_j)` via exact `cumsum` (`W_{r,j} = exp(cs_r - cs_j)`).
  - `l2_born_global_solve`: Single-group (`M_c = 1`) global L2 Born-Kriging Woodbury GP solve.
  - `morton_multigrid_vcycle`: Universal flat 1D Morton `2^k`-tree Multigrid V-Cycle on
    `E_{l-1} = V - I_{l-1}` (shared by `BEAstGlobal` and `BEAstStream`!).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    apply_nd_partial_rope,
    build_nd_morton_perm,
    build_nd_partial_rope,
    sym_cholesky_solve,
    triton_l2_born_lift96,
)


class CastedLinear(nn.Linear):
    """Stores FP32 master weights while running forward matmuls in input dtype (BF16/FP16)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(x.dtype), b)


def kriging_ridge(log_lam: torch.Tensor) -> torch.Tensor:
    """Positive per-head ridge with near-zero Kriging penalty on constant mode 0."""
    lam = F.softplus(log_lam.float()) + 0.1
    lam = lam.clone()
    lam[:, 0] = 5e-3
    return lam


def ddgi_prefix_scan(
    dGRM: torch.Tensor,                      # (M, Nc, D_flat) FP32
    log_gamma: torch.Tensor,                 # (B, Hh, Nc) <= 0  data-dependent log retention per group!
    valid_pair: Optional[torch.Tensor],      # (B, Nc, Nc) bool or None (defaults to lower-triangular)
    *,
    ema_input_scale: Optional[torch.Tensor] = None,  # optional (B, Hh, 1, Nc) `(1 - gamma_j)` for DDGI video EMA
    doc_reset_after: Optional[torch.Tensor] = None,  # optional (B, Nc) bool: True if state resets BEFORE group r (for O(Nc) super-block scan!)
    super_block: int = 1024,
) -> torch.Tensor:
    """
    Exact FP32 data-dependent prefix scan for recurrence:
        S_r = gamma_r * S_{r-1} + u_r  =>  S_r = sum_{j <= r} exp(cs_r - cs_j) * u_j
    - Uses Mamba-2's FP32 double-`where` segsum guard (100% NaN-free even at `log_gamma = -50`).
    - For `Nc <= super_block` (<= 131K tokens @ C=128): 1 fast dense cuBLAS `bmm(W, dGRM)`.
    - For `Nc > super_block` (256K -> 1M+ tokens): strictly O(Nc) super-block hierarchical scan!
    """
    B, Hh, Nc = log_gamma.shape
    M = B * Hh
    lg_f = log_gamma.float()
    dGRM_f = dGRM.float()

    # Fast single-matmul path for Nc <= super_block
    if Nc <= super_block:
        cs = lg_f.cumsum(dim=-1)
        diff_log = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        if valid_pair is None:
            idx = torch.arange(Nc, device=log_gamma.device)
            mask_bool = (idx.unsqueeze(1) >= idx.unsqueeze(0)).view(1, 1, Nc, Nc).expand(B, Hh, Nc, Nc)
        else:
            mask_bool = valid_pair.unsqueeze(1).expand(B, Hh, Nc, Nc)
        zero = torch.zeros_like(diff_log)
        safe_diff = torch.where(mask_bool, diff_log.clamp_max(0.0), zero)
        W = torch.where(mask_bool, torch.exp(safe_diff), zero)
        if ema_input_scale is not None:
            W = W * ema_input_scale.float()
        return torch.bmm(W.reshape(M, Nc, Nc), dGRM_f)

    # Strictly O(Nc) hierarchical super-block scan for ultra-long contexts (`64K -> 1M+` tokens)!
    # Within each super-block of size `sb <= 128`, run parallel `sb x sb` matmul; carry ONLY 1 state across super-blocks!
    u_all = dGRM_f if ema_input_scale is None else (dGRM_f * ema_input_scale.float().reshape(M, Nc, 1))
    outs = []
    carry = torch.zeros((M, 1, dGRM_f.shape[-1]), device=dGRM_f.device, dtype=torch.float32)
    for start in range(0, Nc, super_block):
        end = min(start + super_block, Nc)
        sb = end - start
        lg_b = lg_f[:, :, start:end]                                   # (B, Hh, sb)
        u_b = u_all[:, start:end, :]                                   # (M, sb, D_flat)
        if doc_reset_after is not None:
            # Zero-out decay whenever a document boundary occurred before step `r`!
            rst_b = doc_reset_after[:, start:end].unsqueeze(1)         # (B, 1, sb) bool
            seg_b = rst_b.long().cumsum(dim=-1)                        # (B, 1, sb)
            idx_b = torch.arange(sb, device=log_gamma.device)
            mask_b = (idx_b.unsqueeze(1) >= idx_b.unsqueeze(0)).view(1, 1, sb, sb) & (seg_b.unsqueeze(-1) == seg_b.unsqueeze(-2))
            mask_b = mask_b.expand(B, Hh, sb, sb)
            carry_alive = (seg_b == 0).float().expand(B, Hh, sb)       # (B, Hh, sb)
        else:
            idx_b = torch.arange(sb, device=log_gamma.device)
            mask_b = (idx_b.unsqueeze(1) >= idx_b.unsqueeze(0)).view(1, 1, sb, sb).expand(B, Hh, sb, sb)
            carry_alive = torch.ones((B, Hh, sb), device=log_gamma.device, dtype=torch.float32)

        cs_b = lg_b.cumsum(dim=-1)
        diff_b = cs_b.unsqueeze(-1) - cs_b.unsqueeze(-2)
        zero_b = torch.zeros_like(diff_b)
        W_b = torch.where(mask_b, torch.exp(torch.where(mask_b, diff_b.clamp_max(0.0), zero_b)), zero_b)
        local_s = torch.bmm(W_b.reshape(M, sb, sb), u_b)               # (M, sb, D_flat)
        # Carry from previous super-block decays by `exp(cs_b)` (masked to 0 after any doc reset!)
        c_decay = (torch.exp(cs_b.clamp_max(0.0)) * carry_alive).reshape(M, sb, 1)
        s_b = local_s + c_decay * carry
        outs.append(s_b)
        carry = s_b[:, -1:, :]
    return torch.cat(outs, dim=1)


def l2_born_global_solve(
    qf_raw: torch.Tensor,          # (B, Hh, N, 12)
    kf_raw: torch.Tensor,          # (B, Hh, N, 12)
    v: torch.Tensor,               # (B, Hh, N, hd)
    b0: torch.Tensor,              # (B, Hh, N, 1)
    log_lam_far: torch.Tensor,     # (Hh, 96)
    grid_shape: Tuple[int, ...],
) -> torch.Tensor:
    """Global (`M_c = 1`) non-negative L2 Born-Kriging Woodbury GP solve (`O(N)`)."""
    B, Hh, N, hd = v.shape
    M, df, dt = B * Hh, 96, v.dtype
    theta_g = 10000.0 if len(grid_shape) == 1 else 100.0
    cos_g, sin_g = build_nd_partial_rope(grid_shape, 12, v.device, dt, theta=theta_g)
    q_u = apply_nd_partial_rope(F.normalize(qf_raw.float(), dim=-1, eps=1e-6).to(dt), cos_g, sin_g)
    k_u = apply_nd_partial_rope(F.normalize(kf_raw.float(), dim=-1, eps=1e-6).to(dt), cos_g, sin_g)
    qf = triton_l2_born_lift96(q_u)
    kf = triton_l2_born_lift96(k_u)

    kf_m = kf.reshape(M, N, df).float()
    vf_m = v.reshape(M, N, hd).float()
    kb_m = kf_m * b0.reshape(M, N, 1).float()
    gr = torch.bmm(kb_m.transpose(-2, -1), torch.cat([kf_m, vf_m], dim=-1))
    G = gr[:, :, :df].contiguous()
    R = gr[:, :, df:].contiguous()

    n_scale = max(float(N) / 256.0, 0.25)
    lam_b = (kriging_ridge(log_lam_far) * n_scale).unsqueeze(0).expand(B, -1, -1).reshape(M, df)
    S = sym_cholesky_solve(G + torch.diag_embed(lam_b), R).to(dt)
    return torch.bmm(qf.reshape(M, N, df), S).view(B, Hh, N, hd)


def morton_multigrid_vcycle(
    ql: torch.Tensor,              # (M_eff, N_sp, d_loc_max)
    kl: torch.Tensor,              # (M_eff, N_sp, d_loc_max)
    v: torch.Tensor,               # (M_eff, N_sp, hd)
    I0: torch.Tensor,              # (M_eff, N_sp, hd)
    betas_loc: torch.Tensor,       # (M_eff, N_sp, nL)
    alphas_loc: torch.Tensor,      # (M_eff, N_sp, nL)
    comp_hint: torch.Tensor,       # (M_eff, N_sp, 1)
    res_weight: torch.Tensor,      # (1, Hh, 1)
    log_lam_locs: Sequence[torch.Tensor],
    *,
    spatial_shape: Tuple[int, ...],
    tree_sides: Tuple[int, ...],
    keep_fracs: Tuple[float, ...],
    dims_local: Tuple[int, ...],
    B_eff: int,
    staggered: bool = False,
) -> torch.Tensor:
    """
    Universal k-D Sparse Morton `2^k`-Tree Multigrid V-Cycle on `E_{l-1} = V - I_{l-1}`:
      - Works identically for `1D` Binary Tree (`b=2`), `2D` Quadtree (`b=4`), `3D` Octree (`b=8`), `4D` (`b=16`).
      - Zero toroidal wraparound, valid-count tile normalization, `-1e4` empty-margin guard,
        and trace-normalized FP32 Sym-Cholesky on ONLY the active Top-K hyper-blocks!
    """
    M_eff, _, hd = v.shape
    dt = v.dtype
    k_sp = len(spatial_shape)
    branch_b = 1 << k_sp

    # Automatically drop oversized coarse levels when grid is smaller than `tree_sides[0]` (eliminates 4x bloat!)
    max_s = max(spatial_shape)
    start_lvl = 0
    while start_lvl < len(tree_sides) - 1 and tree_sides[start_lvl] > max_s:
        start_lvl += 1
    # Also avoid 4x staggered padding blowup when grid equals root_side exactly (`16x16` + shift=2 -> 32x32!)
    eff_sides = tree_sides[start_lvl:]
    eff_keeps = keep_fracs[start_lvl:]
    eff_dims = dims_local[start_lvl:]
    eff_lams = log_lam_locs[start_lvl:]

    root_side = eff_sides[0]
    shift = (eff_sides[-1] // 2) if (staggered and min(spatial_shape) > root_side) else 0
    src_idx, valid_1d, inv_idx, N_m = build_nd_morton_perm(spatial_shape, root_side, shift, v.device)
    val_m = valid_1d.view(1, N_m, 1)

    v_m = v[:, src_idx, :] * val_m.to(dt)
    I_m = I0[:, src_idx, :] * val_m.to(dt)
    ql_m = ql[:, src_idx, :]
    kl_m = kl[:, src_idx, :]
    b_m = betas_loc[:, src_idx, start_lvl:] * val_m.to(dt)
    a_m = alphas_loc[:, src_idx, start_lvl:]
    ch_m = comp_hint[:, src_idx, :]

    rw = F.softplus(res_weight).expand(B_eff, -1, 1).reshape(M_eff, 1, 1)
    child_off = torch.arange(branch_b, device=v.device, dtype=torch.long).view(1, 1, branch_b)
    active_blk: Optional[torch.Tensor] = None

    for lvl, (side, keep_f, dk) in enumerate(zip(eff_sides, eff_keeps, eff_dims)):
        blk_vol = side ** k_sp
        n_blks = N_m // blk_vol

        # True scale-invariant relative residual `||V - I|| / (||V|| + 1e-4)` defeats the "Noisy TV" hijack!
        res_m = (v_m - I_m) * val_m.to(dt)
        rel_err = res_m.float().norm(dim=-1, keepdim=True) / (v_m.float().norm(dim=-1, keepdim=True) + 1e-4)
        raw_sc = (rw * rel_err.clamp_max(2.0) + ch_m.float()) * val_m
        vcnt = valid_1d.view(1, n_blks, blk_vol).sum(dim=-1)
        ssum = raw_sc.view(M_eff, n_blks, blk_vol).sum(dim=-1)
        scores = torch.where(vcnt > 0.0, ssum / vcnt.clamp_min(1.0), torch.full_like(ssum, -1e4))
        # Exact closed-form non-empty tile count (pure Python int loop -> ZERO GPU->CPU sync & 0 Dynamo breaks!)
        n_nonempty = 1
        for s in spatial_shape:
            n_nonempty *= ((shift + s - 1) // side) - (shift // side) + 1

        if active_blk is None:
            K = max(1, min(n_nonempty, int(math.ceil(keep_f * n_nonempty))))
            top_val, active_blk = torch.topk(scores, k=K, dim=-1, sorted=False)
        else:
            cand = (active_blk.unsqueeze(-1) * branch_b + child_off).reshape(M_eff, -1)
            c_scores = torch.gather(scores, dim=1, index=cand)
            K = max(1, min(cand.shape[1], int(math.ceil(keep_f * cand.shape[1]))))
            top_val, sel = torch.topk(c_scores, k=K, dim=-1, sorted=False)
            active_blk = torch.gather(cand, dim=1, index=sel)

        def _gblk(t1d: torch.Tensor, cdim: int) -> torch.Tensor:
            g = t1d.view(M_eff, n_blks, blk_vol, cdim)
            idx = active_blk.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, blk_vol, cdim)
            return torch.gather(g, dim=1, index=idx).reshape(M_eff * K, blk_vol, cdim)

        q_s = F.normalize(_gblk(ql_m[..., :dk], dk).float(), dim=-1, eps=1e-6).to(dt)
        k_s = F.normalize(_gblk(kl_m[..., :dk], dk).float(), dim=-1, eps=1e-6).to(dt)
        r_s = _gblk(res_m, hd)
        b_s = _gblk(b_m[..., lvl : lvl + 1], 1)
        a_s = _gblk(a_m[..., lvl : lvl + 1], 1)

        blk_shape = (side,) * k_sp
        cos_l, sin_l = build_nd_partial_rope(blk_shape, dk, v.device, dt, theta=100.0)
        blk_src, _, _, _ = build_nd_morton_perm(blk_shape, side, 0, v.device)
        q_s = apply_nd_partial_rope(q_s, cos_l[blk_src], sin_l[blk_src])
        k_s = apply_nd_partial_rope(k_s, cos_l[blk_src], sin_l[blk_src])

        n_val_b = vcnt.expand(M_eff, -1).gather(1, active_blk).clamp_min(1.0)
        tscale = (n_val_b / float(dk)).reshape(M_eff * K, 1)
        lam_l = (F.softplus(eff_lams[lvl]) + 0.05).unsqueeze(0).unsqueeze(2).expand(B_eff, -1, K, -1).reshape(M_eff * K, dk) * tscale

        kf_s = k_s.float()
        kb_s = kf_s * b_s.float()
        gr_s = torch.bmm(kb_s.transpose(-2, -1), torch.cat([kf_s, r_s.float()], dim=-1))
        S_s = sym_cholesky_solve(gr_s[:, :, :dk].contiguous() + torch.diag_embed(lam_l), gr_s[:, :, dk:].contiguous()).to(dt)
        dj = torch.bmm(q_s, S_s)

        alp = torch.sigmoid(a_s) * torch.sigmoid(top_val).reshape(M_eff * K, 1, 1).to(dt)
        grid_I = I_m.view(M_eff, n_blks, blk_vol, hd)
        idx_I = active_blk.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, blk_vol, hd)
        cur_act = torch.gather(grid_I, dim=1, index=idx_I)
        I_m = grid_I.scatter(
            dim=1, index=idx_I, src=cur_act + alp.view(M_eff, K, blk_vol, 1) * dj.view(M_eff, K, blk_vol, hd)
        ).reshape(M_eff, N_m, hd)

    return I_m[:, inv_idx, :]
