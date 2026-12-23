"""
BEAst Low-Level Kernels:
  1. `triton_l2_born_lift96`: Fused single-pass Triton forward+backward kernel for Degree-2 Born-Rule +
     Ordinary Kriging (`(..., 12) -> (..., 96)`, 91 active modes + 5 zero-pad for 3x32 Tensor Cores).
  2. `sym_cholesky_solve`: Zero-graph-break 1-trsm analytical implicit-diff FP32 SPD Cholesky solver.
  3. `build_nd_morton_perm`: Universal k-D Morton Z-order curve (`1D, 2D, 3D, 4D, ...`) with staggered
     zero-padded margins (zero toroidal wraparound).
  4. `build_nd_partial_rope` / `apply_nd_partial_rope`: Universal k-D Axial Partial-RoPE (50% pos + 50% NoPE).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import triton
import triton.language as tl

torch.set_float32_matmul_precision("high")


# ---------------------------------------------------------------------------
# 1. Fused Triton L2 Born-Rule + Ordinary Kriging Lift (`(..., 12) -> (..., 96)`)
# ---------------------------------------------------------------------------
@triton.jit
def _l2_born12_fwd_kernel(U_ptr, OUT_ptr, N_rows, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = rows < N_rows

    u_base = U_ptr + rows * 12
    o_base = OUT_ptr + rows * 96

    u0 = tl.load(u_base + 0, mask=mask, other=0.0).to(tl.float32)
    u1 = tl.load(u_base + 1, mask=mask, other=0.0).to(tl.float32)
    u2 = tl.load(u_base + 2, mask=mask, other=0.0).to(tl.float32)
    u3 = tl.load(u_base + 3, mask=mask, other=0.0).to(tl.float32)
    u4 = tl.load(u_base + 4, mask=mask, other=0.0).to(tl.float32)
    u5 = tl.load(u_base + 5, mask=mask, other=0.0).to(tl.float32)
    u6 = tl.load(u_base + 6, mask=mask, other=0.0).to(tl.float32)
    u7 = tl.load(u_base + 7, mask=mask, other=0.0).to(tl.float32)
    u8 = tl.load(u_base + 8, mask=mask, other=0.0).to(tl.float32)
    u9 = tl.load(u_base + 9, mask=mask, other=0.0).to(tl.float32)
    u10 = tl.load(u_base + 10, mask=mask, other=0.0).to(tl.float32)
    u11 = tl.load(u_base + 11, mask=mask, other=0.0).to(tl.float32)

    s2: tl.constexpr = 1.4142135623730951
    ones = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
    zeros = tl.full([BLOCK_N], 0.0, dtype=tl.float32)

    tl.store(o_base + 0, ones, mask=mask)
    tl.store(o_base + 1, s2 * u0, mask=mask); tl.store(o_base + 2, s2 * u1, mask=mask)
    tl.store(o_base + 3, s2 * u2, mask=mask); tl.store(o_base + 4, s2 * u3, mask=mask)
    tl.store(o_base + 5, s2 * u4, mask=mask); tl.store(o_base + 6, s2 * u5, mask=mask)
    tl.store(o_base + 7, s2 * u6, mask=mask); tl.store(o_base + 8, s2 * u7, mask=mask)
    tl.store(o_base + 9, s2 * u8, mask=mask); tl.store(o_base + 10, s2 * u9, mask=mask)
    tl.store(o_base + 11, s2 * u10, mask=mask); tl.store(o_base + 12, s2 * u11, mask=mask)

    tl.store(o_base + 13, u0 * u0, mask=mask); tl.store(o_base + 14, u1 * u1, mask=mask)
    tl.store(o_base + 15, u2 * u2, mask=mask); tl.store(o_base + 16, u3 * u3, mask=mask)
    tl.store(o_base + 17, u4 * u4, mask=mask); tl.store(o_base + 18, u5 * u5, mask=mask)
    tl.store(o_base + 19, u6 * u6, mask=mask); tl.store(o_base + 20, u7 * u7, mask=mask)
    tl.store(o_base + 21, u8 * u8, mask=mask); tl.store(o_base + 22, u9 * u9, mask=mask)
    tl.store(o_base + 23, u10 * u10, mask=mask); tl.store(o_base + 24, u11 * u11, mask=mask)

    tl.store(o_base + 25, s2 * u0 * u1, mask=mask); tl.store(o_base + 26, s2 * u0 * u2, mask=mask)
    tl.store(o_base + 27, s2 * u0 * u3, mask=mask); tl.store(o_base + 28, s2 * u0 * u4, mask=mask)
    tl.store(o_base + 29, s2 * u0 * u5, mask=mask); tl.store(o_base + 30, s2 * u0 * u6, mask=mask)
    tl.store(o_base + 31, s2 * u0 * u7, mask=mask); tl.store(o_base + 32, s2 * u0 * u8, mask=mask)
    tl.store(o_base + 33, s2 * u0 * u9, mask=mask); tl.store(o_base + 34, s2 * u0 * u10, mask=mask)
    tl.store(o_base + 35, s2 * u0 * u11, mask=mask)

    tl.store(o_base + 36, s2 * u1 * u2, mask=mask); tl.store(o_base + 37, s2 * u1 * u3, mask=mask)
    tl.store(o_base + 38, s2 * u1 * u4, mask=mask); tl.store(o_base + 39, s2 * u1 * u5, mask=mask)
    tl.store(o_base + 40, s2 * u1 * u6, mask=mask); tl.store(o_base + 41, s2 * u1 * u7, mask=mask)
    tl.store(o_base + 42, s2 * u1 * u8, mask=mask); tl.store(o_base + 43, s2 * u1 * u9, mask=mask)
    tl.store(o_base + 44, s2 * u1 * u10, mask=mask); tl.store(o_base + 45, s2 * u1 * u11, mask=mask)

    tl.store(o_base + 46, s2 * u2 * u3, mask=mask); tl.store(o_base + 47, s2 * u2 * u4, mask=mask)
    tl.store(o_base + 48, s2 * u2 * u5, mask=mask); tl.store(o_base + 49, s2 * u2 * u6, mask=mask)
    tl.store(o_base + 50, s2 * u2 * u7, mask=mask); tl.store(o_base + 51, s2 * u2 * u8, mask=mask)
    tl.store(o_base + 52, s2 * u2 * u9, mask=mask); tl.store(o_base + 53, s2 * u2 * u10, mask=mask)
    tl.store(o_base + 54, s2 * u2 * u11, mask=mask)

    tl.store(o_base + 55, s2 * u3 * u4, mask=mask); tl.store(o_base + 56, s2 * u3 * u5, mask=mask)
    tl.store(o_base + 57, s2 * u3 * u6, mask=mask); tl.store(o_base + 58, s2 * u3 * u7, mask=mask)
    tl.store(o_base + 59, s2 * u3 * u8, mask=mask); tl.store(o_base + 60, s2 * u3 * u9, mask=mask)
    tl.store(o_base + 61, s2 * u3 * u10, mask=mask); tl.store(o_base + 62, s2 * u3 * u11, mask=mask)

    tl.store(o_base + 63, s2 * u4 * u5, mask=mask); tl.store(o_base + 64, s2 * u4 * u6, mask=mask)
    tl.store(o_base + 65, s2 * u4 * u7, mask=mask); tl.store(o_base + 66, s2 * u4 * u8, mask=mask)
    tl.store(o_base + 67, s2 * u4 * u9, mask=mask); tl.store(o_base + 68, s2 * u4 * u10, mask=mask)
    tl.store(o_base + 69, s2 * u4 * u11, mask=mask)

    tl.store(o_base + 70, s2 * u5 * u6, mask=mask); tl.store(o_base + 71, s2 * u5 * u7, mask=mask)
    tl.store(o_base + 72, s2 * u5 * u8, mask=mask); tl.store(o_base + 73, s2 * u5 * u9, mask=mask)
    tl.store(o_base + 74, s2 * u5 * u10, mask=mask); tl.store(o_base + 75, s2 * u5 * u11, mask=mask)

    tl.store(o_base + 76, s2 * u6 * u7, mask=mask); tl.store(o_base + 77, s2 * u6 * u8, mask=mask)
    tl.store(o_base + 78, s2 * u6 * u9, mask=mask); tl.store(o_base + 79, s2 * u6 * u10, mask=mask)
    tl.store(o_base + 80, s2 * u6 * u11, mask=mask)

    tl.store(o_base + 81, s2 * u7 * u8, mask=mask); tl.store(o_base + 82, s2 * u7 * u9, mask=mask)
    tl.store(o_base + 83, s2 * u7 * u10, mask=mask); tl.store(o_base + 84, s2 * u7 * u11, mask=mask)

    tl.store(o_base + 85, s2 * u8 * u9, mask=mask); tl.store(o_base + 86, s2 * u8 * u10, mask=mask)
    tl.store(o_base + 87, s2 * u8 * u11, mask=mask)

    tl.store(o_base + 88, s2 * u9 * u10, mask=mask); tl.store(o_base + 89, s2 * u9 * u11, mask=mask)
    tl.store(o_base + 90, s2 * u10 * u11, mask=mask)

    tl.store(o_base + 91, zeros, mask=mask); tl.store(o_base + 92, zeros, mask=mask)
    tl.store(o_base + 93, zeros, mask=mask); tl.store(o_base + 94, zeros, mask=mask)
    tl.store(o_base + 95, zeros, mask=mask)


@triton.jit
def _l2_born12_bwd_kernel(U_ptr, GO_ptr, GU_ptr, N_rows, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = rows < N_rows

    u_base = U_ptr + rows * 12
    go_base = GO_ptr + rows * 96
    gu_base = GU_ptr + rows * 12

    u0 = tl.load(u_base + 0, mask=mask, other=0.0).to(tl.float32)
    u1 = tl.load(u_base + 1, mask=mask, other=0.0).to(tl.float32)
    u2 = tl.load(u_base + 2, mask=mask, other=0.0).to(tl.float32)
    u3 = tl.load(u_base + 3, mask=mask, other=0.0).to(tl.float32)
    u4 = tl.load(u_base + 4, mask=mask, other=0.0).to(tl.float32)
    u5 = tl.load(u_base + 5, mask=mask, other=0.0).to(tl.float32)
    u6 = tl.load(u_base + 6, mask=mask, other=0.0).to(tl.float32)
    u7 = tl.load(u_base + 7, mask=mask, other=0.0).to(tl.float32)
    u8 = tl.load(u_base + 8, mask=mask, other=0.0).to(tl.float32)
    u9 = tl.load(u_base + 9, mask=mask, other=0.0).to(tl.float32)
    u10 = tl.load(u_base + 10, mask=mask, other=0.0).to(tl.float32)
    u11 = tl.load(u_base + 11, mask=mask, other=0.0).to(tl.float32)

    s2: tl.constexpr = 1.4142135623730951

    g0 = s2 * tl.load(go_base + 1, mask=mask, other=0.0).to(tl.float32) + 2.0 * u0 * tl.load(go_base + 13, mask=mask, other=0.0).to(tl.float32)
    g1 = s2 * tl.load(go_base + 2, mask=mask, other=0.0).to(tl.float32) + 2.0 * u1 * tl.load(go_base + 14, mask=mask, other=0.0).to(tl.float32)
    g2 = s2 * tl.load(go_base + 3, mask=mask, other=0.0).to(tl.float32) + 2.0 * u2 * tl.load(go_base + 15, mask=mask, other=0.0).to(tl.float32)
    g3 = s2 * tl.load(go_base + 4, mask=mask, other=0.0).to(tl.float32) + 2.0 * u3 * tl.load(go_base + 16, mask=mask, other=0.0).to(tl.float32)
    g4 = s2 * tl.load(go_base + 5, mask=mask, other=0.0).to(tl.float32) + 2.0 * u4 * tl.load(go_base + 17, mask=mask, other=0.0).to(tl.float32)
    g5 = s2 * tl.load(go_base + 6, mask=mask, other=0.0).to(tl.float32) + 2.0 * u5 * tl.load(go_base + 18, mask=mask, other=0.0).to(tl.float32)
    g6 = s2 * tl.load(go_base + 7, mask=mask, other=0.0).to(tl.float32) + 2.0 * u6 * tl.load(go_base + 19, mask=mask, other=0.0).to(tl.float32)
    g7 = s2 * tl.load(go_base + 8, mask=mask, other=0.0).to(tl.float32) + 2.0 * u7 * tl.load(go_base + 20, mask=mask, other=0.0).to(tl.float32)
    g8 = s2 * tl.load(go_base + 9, mask=mask, other=0.0).to(tl.float32) + 2.0 * u8 * tl.load(go_base + 21, mask=mask, other=0.0).to(tl.float32)
    g9 = s2 * tl.load(go_base + 10, mask=mask, other=0.0).to(tl.float32) + 2.0 * u9 * tl.load(go_base + 22, mask=mask, other=0.0).to(tl.float32)
    g10 = s2 * tl.load(go_base + 11, mask=mask, other=0.0).to(tl.float32) + 2.0 * u10 * tl.load(go_base + 23, mask=mask, other=0.0).to(tl.float32)
    g11 = s2 * tl.load(go_base + 12, mask=mask, other=0.0).to(tl.float32) + 2.0 * u11 * tl.load(go_base + 24, mask=mask, other=0.0).to(tl.float32)

    p = s2 * tl.load(go_base + 25, mask=mask, other=0.0).to(tl.float32); g0 += p * u1; g1 += p * u0
    p = s2 * tl.load(go_base + 26, mask=mask, other=0.0).to(tl.float32); g0 += p * u2; g2 += p * u0
    p = s2 * tl.load(go_base + 27, mask=mask, other=0.0).to(tl.float32); g0 += p * u3; g3 += p * u0
    p = s2 * tl.load(go_base + 28, mask=mask, other=0.0).to(tl.float32); g0 += p * u4; g4 += p * u0
    p = s2 * tl.load(go_base + 29, mask=mask, other=0.0).to(tl.float32); g0 += p * u5; g5 += p * u0
    p = s2 * tl.load(go_base + 30, mask=mask, other=0.0).to(tl.float32); g0 += p * u6; g6 += p * u0
    p = s2 * tl.load(go_base + 31, mask=mask, other=0.0).to(tl.float32); g0 += p * u7; g7 += p * u0
    p = s2 * tl.load(go_base + 32, mask=mask, other=0.0).to(tl.float32); g0 += p * u8; g8 += p * u0
    p = s2 * tl.load(go_base + 33, mask=mask, other=0.0).to(tl.float32); g0 += p * u9; g9 += p * u0
    p = s2 * tl.load(go_base + 34, mask=mask, other=0.0).to(tl.float32); g0 += p * u10; g10 += p * u0
    p = s2 * tl.load(go_base + 35, mask=mask, other=0.0).to(tl.float32); g0 += p * u11; g11 += p * u0

    p = s2 * tl.load(go_base + 36, mask=mask, other=0.0).to(tl.float32); g1 += p * u2; g2 += p * u1
    p = s2 * tl.load(go_base + 37, mask=mask, other=0.0).to(tl.float32); g1 += p * u3; g3 += p * u1
    p = s2 * tl.load(go_base + 38, mask=mask, other=0.0).to(tl.float32); g1 += p * u4; g4 += p * u1
    p = s2 * tl.load(go_base + 39, mask=mask, other=0.0).to(tl.float32); g1 += p * u5; g5 += p * u1
    p = s2 * tl.load(go_base + 40, mask=mask, other=0.0).to(tl.float32); g1 += p * u6; g6 += p * u1
    p = s2 * tl.load(go_base + 41, mask=mask, other=0.0).to(tl.float32); g1 += p * u7; g7 += p * u1
    p = s2 * tl.load(go_base + 42, mask=mask, other=0.0).to(tl.float32); g1 += p * u8; g8 += p * u1
    p = s2 * tl.load(go_base + 43, mask=mask, other=0.0).to(tl.float32); g1 += p * u9; g9 += p * u1
    p = s2 * tl.load(go_base + 44, mask=mask, other=0.0).to(tl.float32); g1 += p * u10; g10 += p * u1
    p = s2 * tl.load(go_base + 45, mask=mask, other=0.0).to(tl.float32); g1 += p * u11; g11 += p * u1

    p = s2 * tl.load(go_base + 46, mask=mask, other=0.0).to(tl.float32); g2 += p * u3; g3 += p * u2
    p = s2 * tl.load(go_base + 47, mask=mask, other=0.0).to(tl.float32); g2 += p * u4; g4 += p * u2
    p = s2 * tl.load(go_base + 48, mask=mask, other=0.0).to(tl.float32); g2 += p * u5; g5 += p * u2
    p = s2 * tl.load(go_base + 49, mask=mask, other=0.0).to(tl.float32); g2 += p * u6; g6 += p * u2
    p = s2 * tl.load(go_base + 50, mask=mask, other=0.0).to(tl.float32); g2 += p * u7; g7 += p * u2
    p = s2 * tl.load(go_base + 51, mask=mask, other=0.0).to(tl.float32); g2 += p * u8; g8 += p * u2
    p = s2 * tl.load(go_base + 52, mask=mask, other=0.0).to(tl.float32); g2 += p * u9; g9 += p * u2
    p = s2 * tl.load(go_base + 53, mask=mask, other=0.0).to(tl.float32); g2 += p * u10; g10 += p * u2
    p = s2 * tl.load(go_base + 54, mask=mask, other=0.0).to(tl.float32); g2 += p * u11; g11 += p * u2

    p = s2 * tl.load(go_base + 55, mask=mask, other=0.0).to(tl.float32); g3 += p * u4; g4 += p * u3
    p = s2 * tl.load(go_base + 56, mask=mask, other=0.0).to(tl.float32); g3 += p * u5; g5 += p * u3
    p = s2 * tl.load(go_base + 57, mask=mask, other=0.0).to(tl.float32); g3 += p * u6; g6 += p * u3
    p = s2 * tl.load(go_base + 58, mask=mask, other=0.0).to(tl.float32); g3 += p * u7; g7 += p * u3
    p = s2 * tl.load(go_base + 59, mask=mask, other=0.0).to(tl.float32); g3 += p * u8; g8 += p * u3
    p = s2 * tl.load(go_base + 60, mask=mask, other=0.0).to(tl.float32); g3 += p * u9; g9 += p * u3
    p = s2 * tl.load(go_base + 61, mask=mask, other=0.0).to(tl.float32); g3 += p * u10; g10 += p * u3
    p = s2 * tl.load(go_base + 62, mask=mask, other=0.0).to(tl.float32); g3 += p * u11; g11 += p * u3

    p = s2 * tl.load(go_base + 63, mask=mask, other=0.0).to(tl.float32); g4 += p * u5; g5 += p * u4
    p = s2 * tl.load(go_base + 64, mask=mask, other=0.0).to(tl.float32); g4 += p * u6; g6 += p * u4
    p = s2 * tl.load(go_base + 65, mask=mask, other=0.0).to(tl.float32); g4 += p * u7; g7 += p * u4
    p = s2 * tl.load(go_base + 66, mask=mask, other=0.0).to(tl.float32); g4 += p * u8; g8 += p * u4
    p = s2 * tl.load(go_base + 67, mask=mask, other=0.0).to(tl.float32); g4 += p * u9; g9 += p * u4
    p = s2 * tl.load(go_base + 68, mask=mask, other=0.0).to(tl.float32); g4 += p * u10; g10 += p * u4
    p = s2 * tl.load(go_base + 69, mask=mask, other=0.0).to(tl.float32); g4 += p * u11; g11 += p * u4

    p = s2 * tl.load(go_base + 70, mask=mask, other=0.0).to(tl.float32); g5 += p * u6; g6 += p * u5
    p = s2 * tl.load(go_base + 71, mask=mask, other=0.0).to(tl.float32); g5 += p * u7; g7 += p * u5
    p = s2 * tl.load(go_base + 72, mask=mask, other=0.0).to(tl.float32); g5 += p * u8; g8 += p * u5
    p = s2 * tl.load(go_base + 73, mask=mask, other=0.0).to(tl.float32); g5 += p * u9; g9 += p * u5
    p = s2 * tl.load(go_base + 74, mask=mask, other=0.0).to(tl.float32); g5 += p * u10; g10 += p * u5
    p = s2 * tl.load(go_base + 75, mask=mask, other=0.0).to(tl.float32); g5 += p * u11; g11 += p * u5

    p = s2 * tl.load(go_base + 76, mask=mask, other=0.0).to(tl.float32); g6 += p * u7; g7 += p * u6
    p = s2 * tl.load(go_base + 77, mask=mask, other=0.0).to(tl.float32); g6 += p * u8; g8 += p * u6
    p = s2 * tl.load(go_base + 78, mask=mask, other=0.0).to(tl.float32); g6 += p * u9; g9 += p * u6
    p = s2 * tl.load(go_base + 79, mask=mask, other=0.0).to(tl.float32); g6 += p * u10; g10 += p * u6
    p = s2 * tl.load(go_base + 80, mask=mask, other=0.0).to(tl.float32); g6 += p * u11; g11 += p * u6

    p = s2 * tl.load(go_base + 81, mask=mask, other=0.0).to(tl.float32); g7 += p * u8; g8 += p * u7
    p = s2 * tl.load(go_base + 82, mask=mask, other=0.0).to(tl.float32); g7 += p * u9; g9 += p * u7
    p = s2 * tl.load(go_base + 83, mask=mask, other=0.0).to(tl.float32); g7 += p * u10; g10 += p * u7
    p = s2 * tl.load(go_base + 84, mask=mask, other=0.0).to(tl.float32); g7 += p * u11; g11 += p * u7

    p = s2 * tl.load(go_base + 85, mask=mask, other=0.0).to(tl.float32); g8 += p * u9; g9 += p * u8
    p = s2 * tl.load(go_base + 86, mask=mask, other=0.0).to(tl.float32); g8 += p * u10; g10 += p * u8
    p = s2 * tl.load(go_base + 87, mask=mask, other=0.0).to(tl.float32); g8 += p * u11; g11 += p * u8

    p = s2 * tl.load(go_base + 88, mask=mask, other=0.0).to(tl.float32); g9 += p * u10; g10 += p * u9
    p = s2 * tl.load(go_base + 89, mask=mask, other=0.0).to(tl.float32); g9 += p * u11; g11 += p * u9
    p = s2 * tl.load(go_base + 90, mask=mask, other=0.0).to(tl.float32); g10 += p * u11; g11 += p * u10

    tl.store(gu_base + 0, g0, mask=mask); tl.store(gu_base + 1, g1, mask=mask)
    tl.store(gu_base + 2, g2, mask=mask); tl.store(gu_base + 3, g3, mask=mask)
    tl.store(gu_base + 4, g4, mask=mask); tl.store(gu_base + 5, g5, mask=mask)
    tl.store(gu_base + 6, g6, mask=mask); tl.store(gu_base + 7, g7, mask=mask)
    tl.store(gu_base + 8, g8, mask=mask); tl.store(gu_base + 9, g9, mask=mask)
    tl.store(gu_base + 10, g10, mask=mask); tl.store(gu_base + 11, g11, mask=mask)


@torch.library.custom_op("beast::l2_born_lift96", mutates_args=())
def _l2_lift96_op(u: torch.Tensor) -> torch.Tensor:
    u_c = u.contiguous()
    if u_c.is_cuda:
        out = torch.empty(u_c.shape[:-1] + (96,), device=u_c.device, dtype=u_c.dtype)
        n_rows = u_c.numel() // 12
        _l2_born12_fwd_kernel[(triton.cdiv(n_rows, 128),)](u_c, out, n_rows, BLOCK_N=128)
        return out
    outer = u_c.unsqueeze(-1) * u_c.unsqueeze(-2)
    s2 = math.sqrt(2.0)
    parts = [torch.ones(*u_c.shape[:-1], 1, device=u_c.device, dtype=u_c.dtype), s2 * u_c, torch.diagonal(outer, dim1=-2, dim2=-1)]
    for i in range(11):
        parts.append(outer[..., i, i + 1 :] * s2)
    parts.append(torch.zeros(*u_c.shape[:-1], 5, device=u_c.device, dtype=u_c.dtype))
    return torch.cat(parts, dim=-1)


@_l2_lift96_op.register_fake
def _l2_lift96_fake(u: torch.Tensor) -> torch.Tensor:
    return u.new_empty(u.shape[:-1] + (96,))


@torch.library.custom_op("beast::l2_born_lift96_bwd", mutates_args=())
def _l2_lift96_bwd_op(u: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    u_c = u.contiguous()
    go_c = grad_out.contiguous()
    gu = torch.empty_like(u_c)
    n_rows = u_c.numel() // 12
    _l2_born12_bwd_kernel[(triton.cdiv(n_rows, 128),)](u_c, go_c, gu, n_rows, BLOCK_N=128)
    return gu


@_l2_lift96_bwd_op.register_fake
def _l2_lift96_bwd_fake(u: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(u)


def _l2_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _l2_bwd(ctx, grad_out):
    return _l2_lift96_bwd_op(ctx.saved_tensors[0], grad_out)


_l2_lift96_op.register_autograd(_l2_bwd, setup_context=_l2_setup)


def triton_l2_born_lift96(u: torch.Tensor) -> torch.Tensor:
    """Zero-graph-break fused Triton L2 Born-Rule + Ordinary Kriging lift: `(..., 12) -> (..., 96)`."""
    return _l2_lift96_op(u)


# ---------------------------------------------------------------------------
# 2. Zero-Graph-Break 1-trsm Symmetrized FP32 Cholesky Solve
# ---------------------------------------------------------------------------
@torch.library.custom_op("beast::sym_chol_fwd", mutates_args=())
def _sym_chol_fwd(g_sym: torch.Tensor, rhs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    g = 0.5 * (g_sym + g_sym.transpose(-2, -1))
    chol, _ = torch.linalg.cholesky_ex(g, check_errors=False)
    s = torch.cholesky_solve(rhs, chol)
    return s.contiguous(), chol.contiguous()


@_sym_chol_fwd.register_fake
def _sym_chol_fwd_fake(g_sym: torch.Tensor, rhs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(rhs.shape, device=rhs.device, dtype=rhs.dtype),
        torch.empty(g_sym.shape, device=g_sym.device, dtype=g_sym.dtype),
    )


@torch.library.custom_op("beast::sym_chol_bwd", mutates_args=())
def _sym_chol_bwd(chol: torch.Tensor, s: torch.Tensor, grad_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dr = torch.cholesky_solve(grad_s.contiguous(), chol)
    dg = -0.5 * (torch.bmm(dr, s.transpose(-2, -1)) + torch.bmm(s, dr.transpose(-2, -1)))
    return dg.contiguous(), dr.contiguous()


@_sym_chol_bwd.register_fake
def _sym_chol_bwd_fake(chol: torch.Tensor, s: torch.Tensor, grad_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(chol.shape, device=chol.device, dtype=chol.dtype),
        torch.empty(s.shape, device=s.device, dtype=s.dtype),
    )


def _chol_setup(ctx, inputs, output):
    s, chol = output
    ctx.save_for_backward(chol, s)


def _chol_bwd(ctx, grad_s, grad_chol):
    chol, s = ctx.saved_tensors
    return _sym_chol_bwd(chol, s, grad_s)


_sym_chol_fwd.register_autograd(_chol_bwd, setup_context=_chol_setup)


def sym_cholesky_solve(g_sym: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Zero-graph-break 1-trsm implicit-diff FP32 SPD Cholesky solver."""
    s, _ = _sym_chol_fwd(g_sym, rhs)
    return s


# ---------------------------------------------------------------------------
# 3. Universal k-Dimensional Morton Z-Order Curve (`1D, 2D, 3D, 4D, ...`)
#    Pure GPU closed-form bitwise encode/decode:
#      - ZERO global cache / pinned GPU memory
#      - ZERO torch.argsort / torch.nonzero / CPU sync
#      - 100% Dynamo-traceable (`torch.compile` friendly!)
# ---------------------------------------------------------------------------
def build_nd_morton_perm(
    spatial_shape: Tuple[int, ...],
    root_side: int,
    shift: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Maps any rectangular k-D grid `(S_1, ..., S_k)` into flat 1D Morton-ordered root blocks."""
    k = len(spatial_shape)
    assert root_side >= 1 and (root_side & (root_side - 1)) == 0
    n_bits = int(round(math.log2(root_side)))
    block_vol = root_side ** k

    # 1. Closed-form bit-deinterleave: Morton offset `m in [0..block_vol-1]` -> local k-D coords
    m = torch.arange(block_vol, device=device, dtype=torch.long)
    ord_local = []
    for a in range(k):
        lc = torch.zeros(block_vol, device=device, dtype=torch.long)
        for r in range(n_bits):
            lc = lc | (((m >> (r * k + (k - 1 - a))) & 1) << r)
        ord_local.append(lc)

    # 2. Tile padded grid `(Hp_0, ..., Hp_{k-1})` into `n_roots` root hyper-blocks
    n_root_axes = []
    for s in spatial_shape:
        rem = (s + shift) % root_side
        hp = shift + s + ((root_side - rem) % root_side)
        n_root_axes.append(hp // root_side)

    root_grid = torch.meshgrid(
        *[torch.arange(nr, device=device, dtype=torch.long) for nr in n_root_axes], indexing="ij"
    )
    n_roots = math.prod(n_root_axes)
    n_morton = n_roots * block_vol

    orig_strides = [1] * k
    root_strides = [1] * k
    for a in range(k - 2, -1, -1):
        orig_strides[a] = orig_strides[a + 1] * spatial_shape[a + 1]
        root_strides[a] = root_strides[a + 1] * n_root_axes[a + 1]

    # Forward gather index: Morton slot -> original flat index (plus binary valid mask)
    valid = torch.ones(n_morton, device=device, dtype=torch.bool)
    src_flat = torch.zeros(n_morton, device=device, dtype=torch.long)
    for a in range(k):
        ra = (root_grid[a].reshape(n_roots, 1) * root_side + ord_local[a].reshape(1, block_vol) - shift).reshape(-1)
        valid = valid & (ra >= 0) & (ra < spatial_shape[a])
        src_flat = src_flat + ra.clamp(0, spatial_shape[a] - 1) * orig_strides[a]

    # 3. Closed-form bit-interleave: original flat grid coords -> exact Morton slot (ZERO nonzero!)
    orig_grid = torch.meshgrid(
        *[torch.arange(s, device=device, dtype=torch.long) for s in spatial_shape], indexing="ij"
    )
    n_orig = math.prod(spatial_shape)
    root_flat = torch.zeros(n_orig, device=device, dtype=torch.long)
    loc_morton = torch.zeros(n_orig, device=device, dtype=torch.long)
    for a in range(k):
        p_a = orig_grid[a].reshape(-1) + shift
        root_flat = root_flat + (p_a // root_side) * root_strides[a]
        loc_a = p_a % root_side
        for r in range(n_bits):
            loc_morton = loc_morton | (((loc_a >> r) & 1) << (r * k + (k - 1 - a)))
    inv_idx = root_flat * block_vol + loc_morton

    return src_flat, valid.float(), inv_idx, n_morton


# ---------------------------------------------------------------------------
# 4. Universal k-Dimensional Axial Partial-RoPE (50% Positional + 50% NoPE)
# ---------------------------------------------------------------------------
def build_nd_partial_rope(
    grid_shape: Tuple[int, ...],
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    partial_frac: float = 0.5,
    theta: float = 10000.0,
    spatial_isotropic: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure tensor k-D Axial Partial-RoPE (zero Python dict mutation -> 0 Dynamo recompiles!)."""
    k = len(grid_shape)
    d_rope = max(2, (int(dim * partial_frac) // 2) * 2)
    n_pairs = d_rope // 2
    base_p, rem_p = divmod(n_pairs, k)
    axis_pairs = [base_p + (1 if a < rem_p else 0) for a in range(k)]

    if k == 1 or not spatial_isotropic:
        axes = [torch.arange(s, device=device, dtype=torch.float32) for s in grid_shape]
    else:
        vol = 1.0
        for s in grid_shape:
            vol *= float(s)
        geom = vol ** (1.0 / float(k))
        scale = 16.0 / max(geom, 1.0)
        axes = [(torch.arange(s, device=device, dtype=torch.float32) - 0.5 * (s - 1)) * scale for s in grid_shape]

    grids = torch.meshgrid(*axes, indexing="ij")
    ang_parts = []
    for g, np_a in zip(grids, axis_pairs):
        if np_a == 0:
            continue
        inv_f = 1.0 / (theta ** (torch.arange(0, np_a, device=device, dtype=torch.float32) / max(np_a, 1)))
        ang_parts.append(g.reshape(-1, 1) * inv_f.unsqueeze(0))
    ang = torch.cat(ang_parts, dim=-1)
    return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)


def apply_nd_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d_r = cos.shape[-1] * 2
    xr, xp = x[..., :d_r], x[..., d_r:]
    x1, x2 = xr[..., 0::2], xr[..., 1::2]
    c, s = cos.to(x.dtype), sin.to(x.dtype)
    while c.ndim < x1.ndim:
        c, s = c.unsqueeze(0), s.unsqueeze(0)
    yr = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return torch.cat([yr, xp], dim=-1) if xp.shape[-1] > 0 else yr
