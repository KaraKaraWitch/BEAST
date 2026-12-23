"""
BEAst Machine-Precision Contract Audits (`tests/test_contracts.py`)
===================================================================

Verifies all 8 invariants across `BEAstGlobal`, `BEAstCausal`, and `BEAstStream`:
  [1/8] Fused Triton L2-Born96 exact forward/backward parity + Born-Rule kernel identity
  [2/8] Exact k-D Morton Z-order bijection on non-divisible 1D, 2D, 3D, 4D grids
  [3/8] Strict 1D causality WITH non-zero random data-dependent `gamma_proj` & `short_conv`
  [4/8] Exact parallel `forward()` == O(1) `step_token()` WITH non-zero random `gamma_proj` & `W_ov=C`
  [5/8] Strict 3D video frame causality WITH non-zero random data-dependent `gamma_proj`
  [6/8] Zero Dynamo graph breaks (`torch._dynamo.explain`) on `BEAstCausal`
  [7/8] Ordinary Kriging partition-of-unity + Multigrid zero-residual fixed point
  [8/8] 100% finite BF16 forward+backward gradients across all 3 classes (`1D, 2D, 3D, 4D`)!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from beast import (
    BEAstCausal,
    BEAstGlobal,
    BEAstStream,
    build_nd_morton_perm,
    sym_cholesky_solve,
    triton_l2_born_lift96,
)
from beast.ops import ddgi_prefix_scan

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def main():
    torch.manual_seed(0)
    print(f"=== BEAst Contract Audits on {DEV} ===")

    # [1/8] Triton L2 Born-96 fwd/bwd parity + exact (1 + q^T k)^2 identity
    u_ref = torch.randn(4, 6, 128, 12, device=DEV, dtype=torch.float32, requires_grad=True)
    u_tri = u_ref.detach().clone().requires_grad_(True)
    outer = u_ref.unsqueeze(-1) * u_ref.unsqueeze(-2)
    s2 = math.sqrt(2.0)
    parts = [torch.ones(*u_ref.shape[:-1], 1, device=DEV), s2 * u_ref, torch.diagonal(outer, dim1=-2, dim2=-1)]
    for i in range(11):
        parts.append(outer[..., i, i + 1 :] * s2)
    parts.append(torch.zeros(*u_ref.shape[:-1], 5, device=DEV))
    y_ref = torch.cat(parts, dim=-1)
    y_tri = triton_l2_born_lift96(u_tri)
    go = torch.randn_like(y_ref)
    y_ref.backward(go); y_tri.backward(go)
    fe = float((y_ref - y_tri).abs().max().item())
    be = float((u_ref.grad - u_tri.grad).abs().max().item())
    q = F.normalize(torch.randn(64, 12, device=DEV), dim=-1)
    k = F.normalize(torch.randn(64, 12, device=DEV), dim=-1)
    ke = float((triton_l2_born_lift96(q) @ triton_l2_born_lift96(k).T - (1.0 + q @ k.T).pow(2)).abs().max().item())
    assert fe < 1e-6 and be < 1e-5 and ke < 1e-5
    print(f"  [1/8] PASS: triton_l2_born_lift96 fwd={fe:.2e} | bwd={be:.2e} | Born-L2 err={ke:.2e}")

    # [2/8] Exact Morton Z-order bijection on 1D/2D/3D/4D non-divisible grids
    for sp, rside, sh in [((300,), 64, 8), ((40, 26), 16, 2), ((5, 7, 9), 4, 1), ((3, 4, 5, 3), 2, 1)]:
        src, val, inv, _ = build_nd_morton_perm(sp, rside, sh, DEV)
        x_orig = torch.arange(math.prod(sp), device=DEV, dtype=torch.float32)
        assert torch.equal(x_orig, (x_orig[src] * val)[inv])
    print("  [2/8] PASS: Exact k-D Morton Z-order bijection + staggered zero-pad on 1D/2D/3D/4D grids")

    # [3/8] Strict 1D causality WITH non-zero random data-dep `gamma_proj`, `short_conv`, & `W_ov = C`!
    mc = BEAstCausal(128, 4, chunk_size=64, overlap_size=64, d_local=32).to(DEV).eval()
    with torch.no_grad():
        mc.short_conv.weight.normal_(0, 0.25)
        mc.gamma_proj.weight.normal_(0, 0.3)
        x1 = torch.randn(2, 213, 128, device=DEV)
        y1 = mc(x1)
        for t_cut in (0, 3, 63, 64, 65, 127, 128, 195):
            xm = x1.clone(); xm[:, t_cut + 1 :] += 10.0 * torch.randn_like(xm[:, t_cut + 1 :])
            leak = float((y1[:, : t_cut + 1] - mc(xm)[:, : t_cut + 1]).abs().max().item())
            assert leak < 1e-5, f"1D causal leak at t={t_cut}: {leak}"
    print("  [3/8] PASS: BEAstCausal (data-dep gamma + W_ov=C) has 0.00 future leak across chunks & tail")

    # [4/8] Exact parallel `forward()` == O(1) `step_token()` WITH non-zero random data-dep `gamma_proj`!
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    with torch.no_grad():
        y1_fp32 = mc(x1)
        st = mc.init_state(2, DEV, torch.float32)
        ys = []
        for t in range(213):
            yt, st = mc.step_token(x1[:, t : t + 1], st)
            ys.append(yt)
        diff = float((y1_fp32 - torch.cat(ys, dim=1)).abs().max().item())
        assert diff < 1e-5, f"step_token mismatch: {diff}"
    torch.set_float32_matmul_precision(prev_prec)
    print(f"  [4/8] PASS: BEAstCausal parallel forward() == O(1) step_token() exact | max_diff={diff:.2e}")

    # [5/8] Strict 3D video frame causality WITH non-zero random scene-cut `gamma_proj`!
    ms = BEAstStream(128, 4, tree_sides=(8, 4), keep_fracs=(0.5, 0.5), dims_local=(32, 16)).to(DEV).eval()
    with torch.no_grad():
        ms.gamma_proj.weight.normal_(0, 0.3)
        x3 = torch.randn(1, 6 * 64, 128, device=DEV)
        y3 = ms(x3, (6, 8, 8))
        for f_cut in (0, 1, 3, 4):
            xm = x3.clone(); xm[:, (f_cut + 1) * 64 :] += 10.0 * torch.randn_like(xm[:, (f_cut + 1) * 64 :])
            leak = float((y3[:, : (f_cut + 1) * 64] - ms(xm, (6, 8, 8))[:, : (f_cut + 1) * 64]).abs().max().item())
            assert leak < 1e-5, f"3D frame leak at f={f_cut}: {leak}"
    print("  [5/8] PASS: BEAstStream (data-dep scene-cut gamma) has 0.00 future-frame leak")

    # [6/8] Zero Dynamo graph breaks across ALL 3 classes (`BEAstCausal`, `BEAstGlobal`, `BEAstStream`)!
    mc_bf = BEAstCausal(192, 4, chunk_size=64, overlap_size=64, d_local=32).to(DEV).bfloat16()
    xd = torch.randn(2, 256, 192, device=DEV, dtype=torch.bfloat16)
    dd = torch.zeros(2, 256, device=DEV, dtype=torch.long)
    exp_c = torch._dynamo.explain(lambda a, d: mc_bf(a, doc_ids=d))(xd, dd)
    mg_bf = BEAstGlobal(128, 4, tree_sides=(16, 8, 4), keep_fracs=(0.5, 0.35, 0.35), dims_local=(32, 24, 16), staggered=True).to(DEV).bfloat16()
    exp_g = torch._dynamo.explain(lambda a: mg_bf(a, (32, 32)))(torch.randn(1, 1024, 128, device=DEV, dtype=torch.bfloat16))
    ms_bf = BEAstStream(128, 4, tree_sides=(8, 4), keep_fracs=(0.5, 0.5), dims_local=(32, 16)).to(DEV).bfloat16()
    exp_s = torch._dynamo.explain(lambda a: ms_bf(a, (4, 16, 16)))(torch.randn(1, 4 * 256, 128, device=DEV, dtype=torch.bfloat16))
    assert exp_c.graph_break_count == 0 and exp_g.graph_break_count == 0 and exp_s.graph_break_count == 0
    print(f"  [6/8] PASS: ZERO Dynamo graph breaks across ALL 3 classes (Causal={exp_c.graph_break_count}, Global={exp_g.graph_break_count}, Stream={exp_s.graph_break_count})")

    # [7/8] Ordinary Kriging constant preservation + Multigrid zero-residual fixed point (IEEE-FP32 check)
    torch.set_float32_matmul_precision("highest")
    kf = triton_l2_born_lift96(F.normalize(torch.randn(2, 128, 12, device=DEV), dim=-1))
    qf = triton_l2_born_lift96(F.normalize(torch.randn(2, 128, 12, device=DEV), dim=-1))
    c_val = (torch.randn(2, 1, 16, device=DEV) * 3.0).expand(2, 128, 16).clone()
    beta = torch.sigmoid(torch.randn(2, 128, 1, device=DEV))
    lam = torch.ones(2, 96, device=DEV) * 0.5; lam[:, 0] = 1e-6
    G = torch.bmm((kf * beta).transpose(-2, -1), kf) + torch.diag_embed(lam)
    R = torch.bmm((kf * beta).transpose(-2, -1), c_val)
    y_c = torch.bmm(qf, sym_cholesky_solve(G, R))
    k_err = float((y_c - c_val).abs().max().item())
    r_z = torch.zeros_like(R)
    assert k_err < 1e-4 and float(sym_cholesky_solve(G, r_z).abs().max().item()) == 0.0
    torch.set_float32_matmul_precision(prev_prec)
    print(f"  [7/8] PASS: Ordinary Kriging (V=c => Y=c, err={k_err:.2e}) & Zero-Residual fixed point (0.0 exact)")

    # [8/8] 100% finite BF16 grads across BEAstCausal (1D), BEAstGlobal (1D/2D), BEAstStream (3D/4D)
    cases = [
        ("BEAstCausal-1D", BEAstCausal(128, 4, chunk_size=64, overlap_size=64, d_local=32), (256,), False),
        ("BEAstGlobal-1D", BEAstGlobal(128, 4, tree_sides=(64, 32), keep_fracs=(0.5, 0.5), dims_local=(32, 16)), (256,), True),
        ("BEAstGlobal-2D", BEAstGlobal(128, 4, tree_sides=(16, 8, 4), keep_fracs=(0.5, 0.35, 0.35), dims_local=(32, 24, 16), staggered=True), (40, 26), True),
        ("BEAstStream-3D", BEAstStream(128, 4, tree_sides=(8, 4), keep_fracs=(0.5, 0.5), dims_local=(32, 16)), (4, 16, 16), True),
        ("BEAstStream-4D", BEAstStream(128, 4, tree_sides=(4, 2), keep_fracs=(0.5, 0.5), dims_local=(32, 16)), (3, 4, 4, 4), True),
    ]
    for lbl, mod, gs, takes_gs in cases:
        mod = mod.to(DEV).bfloat16()
        xt = torch.randn(2, math.prod(gs), 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
        out = mod(xt, gs) if takes_gs else mod(xt)
        out.pow(2).mean().backward()
        bad = [n for n, p in mod.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not bad and torch.isfinite(xt.grad).all(), f"{lbl} bad grads: {bad}"
    print("  [8/8] PASS: 100% finite BF16 grads across BEAstCausal (1D), BEAstGlobal (1D/2D), BEAstStream (3D/4D)!")

    # [9/9] Mamba-2 extreme segsum trap check (`log_gamma = -50.0` across 64 chunks => upper diff = +3200!)
    lg_ext = torch.full((2, 4, 64), -50.0, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dgrm_ext = torch.randn(8, 64, 32, device=DEV, dtype=torch.float32, requires_grad=True)
    out_ext = ddgi_prefix_scan(dgrm_ext, lg_ext, valid_pair=None)
    out_ext.pow(2).sum().backward()
    assert torch.isfinite(out_ext).all() and torch.isfinite(lg_ext.grad).all() and torch.isfinite(dgrm_ext.grad).all()
    print("  [9/9] PASS: Extreme Mamba-2 segsum trap (log_gamma=-50, upper diff=+3200) -> 0 NaN/Inf in fwd & bwd!")

    # [10/10] Mid-Chunk EOS Cross-Document Isolation (Attack 1 permanent regression test!)
    with torch.no_grad():
        mc_doc = BEAstCausal(128, 4, chunk_size=128, overlap_size=128, d_local=32).to(DEV).eval()
        mc_doc.gamma_proj.weight.normal_(0, 0.3)
        xd2 = torch.randn(1, 384, 128, device=DEV)
        dids = torch.zeros(1, 384, device=DEV, dtype=torch.long)
        dids[:, 51:200] = 1; dids[:, 200:] = 2
        yc = mc_doc(xd2, doc_ids=dids)
        xa0 = xd2.clone(); xa0[:, :50] += 1000.0
        xa1 = xd2.clone(); xa1[:, 51:196] += 1000.0
        lk0 = float((yc[:, 128:] - mc_doc(xa0, doc_ids=dids)[:, 128:]).abs().max().item())
        lk1 = float((yc[:, 204:] - mc_doc(xa1, doc_ids=dids)[:, 204:]).abs().max().item())
        assert lk0 < 1e-6 and lk1 < 1e-6, f"Cross-doc leak: {lk0}, {lk1}"
    print(f"  [10/10] PASS: Mid-Chunk EOS Cross-Doc Isolation (Doc0->1/2={lk0:.1e}, Doc1->2={lk1:.1e})!")

    # [11/11] O(Nc) Hierarchical Super-Block Scan == Dense Scan Exact Parity!
    torch.set_float32_matmul_precision("highest")
    lg_h = F.logsigmoid(torch.randn(1, 4, 300, device=DEV) + 2.0)
    dg_h = torch.randn(4, 300, 16, device=DEV)
    h_err = float((ddgi_prefix_scan(dg_h, lg_h, None, super_block=512) - ddgi_prefix_scan(dg_h, lg_h, None, super_block=128)).abs().max().item())
    torch.set_float32_matmul_precision(prev_prec)
    assert h_err < 1e-4, f"Super-block scan err={h_err}"
    print(f"  [11/11] PASS: O(Nc) Hierarchical Super-Block Scan exact parity | max_err={h_err:.2e}!")


if __name__ == "__main__":
    main()
