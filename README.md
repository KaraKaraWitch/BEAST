# BEAst: **BE**tter **A**ttention from the len**s** of a game developer

> *Viewing $O(N)$ Attention as Global Illumination: Cascaded Radiance Probes (`Radiance Cascades`) + De-Crowded Least-Squares Solvers (`Gram-Delta`) + Anisotropic Spherical Gabor Bases.*

## Grain of Salt (and a personal disclaimer)

> When learning to code (or basically anything), you tend to look back at your early work and go, "Wow, this looks bad!" Instinctively, people keep their early work hidden, and that process is how you cultivate *taste*.
> 
> Because AI/LLMs have lowered the barrier of entry, *anyone can get gaslit into thinking they produced something good.* The issue is that when your "taste" is borrowed from the AI, it converges on a very "standard" house style that people just run with. Now multiply that by everyone picking the exact same default style and saturating the market and internet with it, and that is what becomes **"slop."**
> 
> There is technically a precedent to this. WordPress templates have been around ever since WordPress began. However, installing a custom template could take a full day, and you might only see the final result after another week of configuration. By then, you had already deviated from the standard template, added some cute sakura flowers to your banner, and made the whole thing pink.

---

> [!WARNING]  
> This repo/project is **made using AI Agents.** Which entails the following risks:
> - Wheel reinvention
> - "paradigm shift" abstract while "Limitations" section is a cry for help
> - Getting gaslit into thinking this is a good idea
> - Over-engineered solutions to fictitious problems
> - Fake-passing and/or mocked/stubbed tests
> - Confidently wrong comments
> - Hallucinated citations and/or rediscovering 1980s math as "novel" (incl. getting Schmidhuber'd)
> - "Backwards compatibility" for a version that never existed
> - Proof by vibes
> - Subtle edge cases
> - Architectural decisions that only made sense inside a now-closed context window
> - Mutating or complex LaTeX notations
> - Tables contradicting claims or with each other
> - Excessive "crucial," "pivotal," or "delving into" prose
> 
> If you do not wish to bombard your eyes with an AI Agent's work, close the tab immediately.

---

## Core Thesis

Kajiya's Rendering Equation (1986) and a residual Attention layer are the **exact same Fredholm integral (linear transport) operator**:

$$L_{\text{out}}(\mathbf{x}) = L_e(\mathbf{x}) + \int K(\mathbf{x}, \mathbf{y})\, L_{\text{in}}(\mathbf{y})\, d\mathbf{y}
\qquad \Longleftrightarrow \qquad
\mathbf{x}_{\text{out}}(i) = \mathbf{x}_{\text{in}}(i) + \sum_{j=1}^{N} A(q_i, k_j)\, v_j$$

| Graphics Engine GI Primitive | Exact Attention Equivalent | Strength / Failure Mode |
|---|---|---|
| All-Pairs Radiosity / Raytracing | $O(N^2)$ Softmax Attention | Crisp & exact, explodes at 4K (`4.3B` pairs) |
| Raw Additive L1 SH Lightprobe | Naive Linear Attn (`SANA`, `Performer`) | Fast $O(N)$, but 950 sky patches drown 1 face |
| Least-Squares L1 SH Probe | **Gram-Delta v1 (`Kanata v14b+`)** | De-crowded (`G⁻¹`), fast $O(N)$, but single global scale caps slots at `d = 64` |
| **2D Radiance Cascades + Anisotropic/L2 Far-Field + DDGI Temporal Cache** | **`BEAst` (This Repo)** | **Penumbra Axiom (`Tiles × Slots = O(N)`):** lossless full-rank local tiles + L2/Gabor far-field + Porter-Duff visibility merge (`Jₙ + βₙ · Iₙ₊₁`) + `DDGI` temporal `(Gₜ, Rₜ)` |

---

## Key Prior Art & Inspirations

1. **Split Radiance Cascades** — Rouli Freeman, Alexander Sannikov, Joe Pitt-Francis (`arXiv:2607.20384`): Penumbra Axiom ($\Delta s_n = \Delta s_0 2^n$, $|\Omega_n| = |\Omega_0| K^n$), Porter-Duff premultiplied transmittance merging ($I_n = J_n + \beta_n \cdot \operatorname{Interp}(I_{n+1})$), and 3D sparse/temporal cache insights.
2. **Beyond Spherical Harmonics** — Ewa Miazga, Jorge Condor, Piotr Didyk (`arXiv:2606.09794`): Systematic proof that **anisotropic** + **coupled harmonic-modulated envelopes (`NASGabor`)** with **proper normalization** beat L3 SH at $5\times$ smaller footprint.
3. **Gram-Delta / Inverse-Gram Fast-Weight Attention** — Garnelo & Czarnecki (`arXiv:2305.10203`), Coulombe (`arXiv:2504.09663`), and `Kanata v14b+` (`GramDeltaLinKV2DMix`).
4. **DDGI** — Majercik et al. (2019): Temporal hysteresis irradiance probe cache $\implies$ running `(Gₜ, Rₜ)` for `O(1)`-in-time video.

---

## Layout

- `beast/` — Clean, unified $N$-dimensional implementation factored by causality:
  - `beast/kernels.py` — Fused Triton `triton_l2_born_lift96`, zero-graph-break 1-`trsm` `sym_cholesky_solve`, $k$-D Morton Z-order permuter, and $k$-D Axial Partial-RoPE.
  - `beast/ops.py` — Shared math primitives (`CastedLinear`, data-dependent `ddgi_prefix_scan`, `l2_born_global_solve`, `morton_multigrid_vcycle`).
  - `beast/global_.py` — **`BEAstGlobal`**: Bidirectional $k$-D (`1D` genomics/audio, `2D` images, `3D/4D` grids).
  - `beast/causal.py` — **`BEAstCausal`**: Token-causal 1D LLMs (data-dependent $\gamma_j(\bar{x}_j)$, seam-free `overlap_size = chunk_size`, EOS document isolation, and exact $O(1)$ `step_token()` decode cache).
  - `beast/stream.py` — **`BEAstStream`**: Causal time × bidirectional $k$-D space (`3D` video, `4D` volumetric video, scene-cut data-dependent $\gamma_t(\bar{x}_t)$).
- `tests/` — Verification & multi-dimensional Sins torture battery:
  - `tests/test_contracts.py` — 8 machine-precision invariants (Born-L2 parity, `1D–4D` Morton bijection, strict 1D/3D causality, exact `forward() == step_token()`, `0` Dynamo graph breaks, BF16 grads).
  - `tests/test_sins_nd.py` — Unified `1D • 2D • 3D • 4D` Sins torture suite + `4K` XL FP16 scaling.
- `evals/` — End-to-end training benchmarks:
  - `evals/train_modded_nanogpt.py` — 124M `modded-nanogpt` drop-in benchmark on FineWeb10B (`./data/fineweb10B/`).
- `docs/` — Camera-ready Figure 1 (`fig1_beast_arxiv.{svg,png}`) and architecture diagrams.
- `HOLISTIC_REPORT.md` & `results/` — Consolidated benchmark tables, JSON logs, and plots.
