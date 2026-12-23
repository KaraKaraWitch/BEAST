# BEAst: **BE**tter **A**ttention from the len**s** of a game developer

Coarse-to-fine $O(N)$ attention using a degree-2 ridge memory for global context and local residual refinement for fine detail. Works on 1D sequences, 2D grids, and 3D/4D video.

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

## Motivation

### 1. Softmax attention and transport

Standard attention computes pairwise weights across all $N$ tokens:

$$
\mathbf{y}_i = \sum_{j=1}^{N} \mathrm{softmax}\!\left(\frac{q_i^\top k_j}{\sqrt{d}}\right) v_j
$$

This has the same form as a discretized rendering equation (Kajiya, 1986), where outgoing radiance is self-emission (the residual connection) plus a non-negative integral over source emitters:

$$
L_{\text{out}}(\mathbf{x}) = \underbrace{L_e(\mathbf{x})}_{\text{residual skip}} + \int_{\mathcal{M}} \underbrace{K(\mathbf{x}, \mathbf{y})}_{\text{attention kernel } \ge 0}\,\underbrace{L_{\text{in}}(\mathbf{y})}_{\text{value } v(\mathbf{y})}\, d\mu(\mathbf{y})
$$

Pairwise evaluation gives strong recall, but costs $O(N^2)$ compute and $O(N)$ KV-cache memory.

### 2. Linear attention, RWKV-7, and Gram-Delta as the same least-squares problem

To avoid $O(N^2)$ pairs, you can compress all $(k_j, v_j)$ pairs into a $d \times d$ state matrix $S$ by minimizing weighted ridge regression:

$$
\mathcal{L}(S) = \frac{1}{2}\sum_{j=1}^{N} \beta_j \big\lVert \phi(k_j)^\top S - v_j \big\rVert_2^2 + \frac{\lambda}{2}\lVert S \rVert_F^2
$$

Different $O(N)$ attention mechanisms correspond to different ways of solving this objective:

- If you assume keys are roughly orthogonal ($\Phi^\top B \Phi \approx I$), the inverse drops out and you get standard linear attention ($S \approx \Phi(K)^\top B V$). This fails when tokens are heavily clustered (e.g., many sky patches outweighing a small foreground subject).
- If you take one online SGD step per token on $\mathcal{L}(S)$, you get the Delta-Rule recurrence used in RWKV-7 and DeltaNet:

$$
S_t = S_{t-1}\big(w_t - k_t k_t^\top\big) + v_t k_t^\top, \qquad \mathbf{y}_t = q_t^\top S_t
$$

  This runs in $O(N)$ time with $O(1)$ decode state, though single-step online updates are order-dependent and only approximate the least-squares solution under correlated keys.
- If you set $\nabla_S \mathcal{L}(S) = 0$ and solve in closed form, you get inverse-Gram ridge attention (Gram-Delta; see Garnelo & Czarnecki, `arXiv:2305.10203`; Coulombe, `arXiv:2504.09663`):

$$
S^* = \big(\Phi(K)^\top B \Phi(K) + \lambda I\big)^{-1} \Phi(K)^\top B V, \qquad I_0 = \Phi(Q)\, S^*
$$

  Inverting the $d \times d$ Gram matrix whitens clustered keys directly while staying $O(N)$ and order-invariant.

### 3. Limits of a single global solve, and the graphics analogue

A single global linear solve ($\phi(k) = k$) still has two issues: linear dot products $q^\top k$ can be negative, and a fixed $d \times d$ state is rank-limited when a scene contains more distinct local features than global slots.

Real-time global illumination runs into the same tradeoff and splits the problem in two ways:

1. Use a higher-order non-negative basis for the far-field probe. Lifting 12-dim keys to degree-2 features $\Phi_2(k)$ (with near-zero ridge on the constant mode so weights sum to 1) gives a positive, RoPE-compatible quadratic kernel, analogous to moving from L1 to L2 spherical harmonics:

$$
\big\langle \Phi_2(q),\, \Phi_2(k) \big\rangle = \big(1 + q^\top k\big)^2 \ge 0
$$

2. Keep the global probe for far-field context and only solve locally on what the global probe missed, similar to Radiance Cascades and Virtual Shadow Maps.

| Real-Time Graphics (GI) | BEAst Equivalent | Role |
|---|---|---|
| All-pairs raytracing ($O(N^2)$) | Softmax attention | Exact pairwise transport |
| Self-emission $L_e(\mathbf{x})$ | Residual skip $x_i$ | Identity path |
| Uniform SH projection ($\Phi^\top V$) | Standard linear attention | Degrades on clustered inputs |
| Online rank-1 state update | RWKV-7 / DeltaNet | 1-step SGD on $\mathcal{L}(S)$ |
| Non-uniform least-squares SH probe | Gram-Delta $(\Phi_2^\top B \Phi_2 + \lambda I)^{-1}\Phi_2^\top B V$ | Whitening of correlated keys |
| L2 SH non-negative lobes | Degree-2 lift $\langle\Phi_2(q),\Phi_2(k)\rangle = (1 + q^\top k)^2 \ge 0$ | Positive, RoPE-safe matching |
| Far/near split (Radiance Cascades / VSM) | Local solve on $V - I_{\ell-1}$ | Recovers fine detail missed by $I_0$ |
| DDGI probe hysteresis | Causal prefix scan $(G_t, R_t)$ with decay $\gamma_t$ | $O(1)$ streaming state |

### 4. Formulation

BEAst combines the global degree-2 solve with additive residual refinement:

$$
I_0 = \Phi_2(Q_g)\Big(W \cdot \big(\Phi_2(K_g)^\top B \Phi_2(K_g)\big) + \Lambda_0\Big)^{-1}\Big(W \cdot \big(\Phi_2(K_g)^\top B V\big)\Big)
$$

$$
I_\ell = I_{\ell-1} + \alpha_\ell \odot \mathrm{LocalSolve}\!\big(Q_\ell, K_\ell,\; \underbrace{V - I_{\ell-1}}_{\text{residual}}\big)
$$

- Stage 1 ($I_0$) lifts 12-dim keys to 96-dim (91 active terms, 5 zero-padded for alignment) in a fused Triton kernel and solves the symmetrized FP32 Cholesky system. On bidirectional grids (`BEAstGlobal`), $W = 1$. On causal 1D sequences (`BEAstCausal`) and video (`BEAstStream`), $W$ is a data-dependent causal prefix scan with learned per-chunk/frame decay $\gamma_j(\bar{x}_j)$.
- Stage 2 ($\Delta J_\ell$) fits only the residual $V - I_{\ell-1}$. In bidirectional/spatial grids, this runs over active top-$K$ blocks of a flat Morton $2^k$-tree (binary tree in 1D, quadtree in 2D, octree in 3D). In causal 1D mode, it runs over a local causal overlap window ($W_{\text{ov}} = C$). Because the update is additive on $V - I_{\ell-1}$, regions already explained by $I_0$ receive zero correction.

![BEAst Architecture](docs/fig1_beast_arxiv.png)

---

## References

- Garnelo & Czarnecki (2023), *Exploring the space of key-value-query models with intention* (`arXiv:2305.10203`)
- Coulombe (2025), *Ordinary Least Squares Attention* (`arXiv:2504.09663`)
- Peng et al. (2025), *RWKV-7*; Yang et al. (2025), *Gated DeltaNet*; Dao & Gu (2024), *Mamba-2*
- Freeman, Sannikov & Pitt-Francis (2026), *Split Radiance Cascades* (`arXiv:2607.20384`)
- Miazga, Condor & Didyk (2026), *Beyond Spherical Harmonics* (`arXiv:2606.09794`)
- Majercik et al. (2019), *Dynamic Diffuse Global Illumination* (DDGI)
- Goldstein, Singhal & Cheah (2026), *Key-Value Means: Transformers with Expandable Block-Recurrent Compressed Memory* (`arXiv:2605.09877`)
- Goldstein, Shimose & Cheah (2026), *Level of Detail Attention: Allocating Resolution Instead of Sparsity* (`arXiv:2612.06330`)

---

## Repository Layout

- `beast/kernels.py` : Triton `triton_l2_born_lift96`, custom-op 1-trsm `sym_cholesky_solve`, bitwise $k$-D Morton Z-order permutation, $k$-D axial partial RoPE.
- `beast/ops.py` : Shared `CastedLinear`, FP32 double-`where` `ddgi_prefix_scan`, `l2_born_global_solve`, and `morton_multigrid_vcycle`.
- `beast/global_.py` : `BEAstGlobal` for bidirectional $k$-D grids (1D sequences, 2D images, 3D/4D grids).
- `beast/causal.py` : `BEAstCausal` for token-causal 1D LMs (data-dependent $\gamma_j(\bar{x}_j)$, `overlap_size = chunk_size`, EOS document isolation, `O(1)` `step_token()` decode).
- `beast/stream.py` : `BEAstStream` for causal time + bidirectional $k$-D space (3D video, 4D volumetric).
- `tests/test_contracts.py` : 11 correctness checks (kernel parity, Morton bijection, 1D/3D causality, mid-chunk EOS isolation, `segsum` stability, `forward() == step_token()`, 0 Dynamo graph breaks, BF16 gradients).
- `tests/test_sins_nd.py` : 1D, 2D, 3D, and 4D synthetic recall probes and 4K FP16 latency scaling.
- `evals/train_modded_nanogpt.py` : 124M `modded-nanogpt` drop-in benchmark on FineWeb10B (`./data/fineweb10B/`).
- `docs/` : Architecture figures (`fig1_beast_arxiv.{svg,png}`).
- `HOLISTIC_REPORT.md` & `results/` : Benchmark numbers, limitations, JSON outputs, and plots.

---

## Citation

```bibtex
@software{karakarawitch2026beast,
  author  = {KaraKaraWitch},
  title   = {{BEAst}: Better Attention from the Lens of a Game Developer},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/KaraKaraWitch/BEAST},
  license = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
