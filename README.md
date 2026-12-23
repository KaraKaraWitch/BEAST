# BEAst: **BE**tter **A**ttention from the len**s** of a game developer

> *Coarse-to-fine $O(N)$ attention: global degree-2 ridge memory + sparse hierarchical residual refinement across 1D text, 2D images, and 3D/4D video.*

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

## Observations: How We Got Here

### 1. Standard Attention is exact all-pairs transport — at $O(N^2)$ cost

$$
\mathbf{y}_i = \sum_{j=1}^{N} \mathrm{softmax}\!\left(\frac{q_i^\top k_j}{\sqrt{d}}\right) v_j
$$

In physics and rendering, this is the discrete form of **Kajiya's rendering equation** — outgoing signal at query $\mathbf{x}$ equals self-emission (the residual skip) plus a non-negative transport integral over all sources $\mathbf{y}$:

$$
L_{\text{out}}(\mathbf{x})
= \underbrace{L_e(\mathbf{x})}_{\text{residual skip}}
+ \int_{\mathcal{M}} \underbrace{K(\mathbf{x}, \mathbf{y})}_{\text{attention kernel } \ge 0}\,
  \underbrace{L_{\text{in}}(\mathbf{y})}_{\text{value } v(\mathbf{y})}\, d\mu(\mathbf{y})
$$

Evaluating every pair $(\mathbf{x}, \mathbf{y})$ directly gives strong recall, but costs $O(N^2)$ compute and $O(N)$ KV-cache memory—hitting a wall at long context (`32K+`) and high-resolution images (`4K = 65,536` patches).

### 2. Linear Attention, `RWKV-7`, and `Gram-Delta` are all solving the *same* least-squares problem

To avoid $O(N^2)$ pairwise transport, project all $(k_j, v_j)$ pairs onto a compact $d \times d$ fast-weight memory $S$ by minimizing weighted ridge regression:

$$
\mathcal{L}(S) = \frac{1}{2}\sum_{j=1}^{N} \beta_j \big\lVert \phi(k_j)^\top S - v_j \big\rVert_2^2 + \frac{\lambda}{2}\lVert S \rVert_F^2
$$

Every major $O(N)$ attention family is simply a different way of solving this exact objective:

- **Assume uniform, orthogonal keys ($\Phi^\top B \Phi \approx I$) $\implies$ Standard Linear Attention:**
  Drop the inverse and just sum $S \approx \Phi(K)^\top B V$. Fast, but breaks on clustered/non-uniform inputs (e.g. 950 sky patches drown out 1 small foreground object).

- **Take 1 online SGD step per token $\implies$ `RWKV-7` / `DeltaNet`:**
  Descending the single-token gradient $\nabla_S \mathcal{L}_t = k_t(k_t^\top S_{t-1} - v_t)$ yields the exact Delta-Rule recurrence:

$$
S_t = S_{t-1}\big(w_t - k_t k_t^\top\big) + v_t k_t^\top, \qquad \mathbf{y}_t = q_t^\top S_t
$$

  We know this works well in $O(N)$ with $O(1)$ decode state—but 1-step online updates are inherently sequential (scan-order bias in 2D/3D) and only approximate the true least-squares optimum when keys are correlated.

- **Set $\nabla_S \mathcal{L}(S) = 0$ and solve in closed form $\implies$ `Gram-Delta`:**
  Solving the normal equations directly gives the exact global least-squares optimum in one shot:

$$
S^* = \big(\Phi(K)^\top B \Phi(K) + \lambda I\big)^{-1} \Phi(K)^\top B V, \qquad I_0 = \Phi(Q)\, S^*
$$

  *(Prior art: inverse-Gram / least-squares attention — Garnelo & Czarnecki, `arXiv:2305.10203`; Coulombe, `arXiv:2504.09663`.)*

  Inverting the regularized Gram matrix automatically whitens non-uniform/clustered keys (950 sky patches collapse into 1 direction instead of 950 votes) while remaining strictly $O(N)$ and order-free.

### 3. Why a single global solve still hits a wall — and how real-time graphics finishes the job

Even with exact Gram whitening, a single global linear probe ($\phi(k) = k$) has two structural limits:
1. **Linear signed dot products ($q^\top k$):** can flip sign and lack sharp positive lobes.
2. **Band-limited global rank ($d$ slots for the whole scene):** when a scene packs more distinct fine details than global slots (e.g. `128` local objects competing for `64` slots), any finite-order global probe inevitably blurs them.

Real-time Global Illumination solves both limits with two clean upgrades:
- **L1 $\to$ L2 Non-Negative Basis ($\Phi_2$):** Lifting compact `12`-dim keys to a degree-2 basis (with Ordinary Kriging $\sum w = 1$) gives a strictly non-negative, `RoPE`-compatible quadratic kernel:

$$
\big\langle \Phi_2(q),\, \Phi_2(k) \big\rangle = \big(1 + q^\top k\big)^2 \ge 0
$$

- **Far / Near Residual Split (`Radiance Cascades` / `Virtual Shadow Maps`):** Instead of forcing crisp local detail through a band-limited global probe $I_0$, refine **only the unexplained transport residual $V - I_{\ell-1}$** locally through a coarse-to-fine hierarchy.

| Real-Time Graphics (GI) | BEAst Equivalent | Role |
|---|---|---|
| All-pairs raytracing ($O(N^2)$) | Softmax Attention | Exact pairwise transport |
| Self-emission $L_e(\mathbf{x})$ | Residual skip $x_i$ | Local identity path |
| Uniform SH projection ($\Phi^\top V$) | Standard Linear Attention | Fails under clustered samples |
| Online rank-1 state update | `RWKV-7` / `DeltaNet` | 1-step SGD on $\mathcal{L}(S)$ |
| **Non-uniform least-squares SH probe** | **Gram-Delta** $(\Phi_2^\top B \Phi_2 + \lambda I)^{-1}\Phi_2^\top B V$ | Exact whitening of correlated keys |
| L2 SH non-negative lobes | Degree-2 lift $\langle\Phi_2(q),\Phi_2(k)\rangle = (1 + q^\top k)^2 \ge 0$ | Sharp, positive, RoPE-safe matching |
| Far/near split (Radiance Cascades / VSM) | Residual refinement on $V - I_{\ell-1}$ | Fixes band-limited global probe locally |
| DDGI temporal probe hysteresis | Causal prefix scan $(G_t, R_t)$ with decay $\gamma_t$ | $O(1)$ streaming state across time/text |

### 4. Putting it together: `BEAst`

Combining both stages gives one coarse-to-fine $O(N)$ operator:

$$
I_0 = \Phi_2(Q_g)\Big(W \cdot \big(\Phi_2(K_g)^\top B \Phi_2(K_g)\big) + \Lambda_0\Big)^{-1}\Big(W \cdot \big(\Phi_2(K_g)^\top B V\big)\Big)
$$

$$
I_\ell = I_{\ell-1} + \alpha_\ell \odot \mathrm{LocalSolve}\!\big(Q_\ell, K_\ell,\; \underbrace{V - I_{\ell-1}}_{\text{unexplained residual}}\big)
$$

- **Stage 1 ($I_0$):** Non-negative degree-2 ridge memory (`12 → 96` fused Triton lift + FP32 Cholesky). Runs as one global solve on bidirectional grids (`BEAstGlobal`), or a data-dependent causal prefix scan $W$ in 1D LLMs (`BEAstCausal`) and 3D/4D video (`BEAstStream`).
- **Stage 2 ($\Delta J_\ell$):** Fits **only the residual $V - I_{\ell-1}$**—either on active Top-$K$ blocks of a flat Morton $2^k$-tree (`1D` binary tree, `2D` quadtree, `3D` octree) or a seam-free causal overlap window (`BEAstCausal`). Because the update is additive on the residual, whatever $I_0$ already solved stays intact ($V = I_0 \Rightarrow \Delta J_\ell = 0$).

![BEAst Architecture](docs/fig1_beast_arxiv.png)

---

## Key Prior Art & Inspirations

1. **Inverse-Gram / Least-Squares Attention** — Garnelo & Czarnecki (`arXiv:2305.10203`), Coulombe (`arXiv:2504.09663`).
2. **Online Delta Rule & Linear RNNs** — RWKV-7 (Peng et al.), Gated DeltaNet (Yang et al.), Mamba-2 `segsum` (Dao & Gu).
3. **Split Radiance Cascades** — Rouli Freeman, Alexander Sannikov, Joe Pitt-Francis (`arXiv:2607.20384`): Penumbra Axiom ($\Delta s_n = \Delta s_0 2^n$, $|\Omega_n| = |\Omega_0| K^n$) and hierarchical coarse-to-fine transport.
4. **Beyond Spherical Harmonics** — Ewa Miazga, Jorge Condor, Piotr Didyk (`arXiv:2606.09794`): Higher-order/anisotropic spherical bases and normalization stability.
5. **DDGI** — Majercik et al. (2019): Running hysteresis probe caches $\implies$ causal `(Gₜ, Rₜ)` state for streaming video & 1D text.

---

## Layout

- `beast/` — Clean, unified $N$-dimensional implementation factored by causality:
  - `beast/kernels.py` — Fused Triton `triton_l2_born_lift96`, zero-graph-break 1-`trsm` `sym_cholesky_solve`, $k$-D Morton Z-order permuter, and $k$-D Axial Partial-RoPE.
  - `beast/ops.py` — Shared math primitives (`CastedLinear`, data-dependent `ddgi_prefix_scan`, `l2_born_global_solve`, `morton_multigrid_vcycle`).
  - `beast/global_.py` — **`BEAstGlobal`**: Bidirectional $k$-D (`1D` genomics/audio, `2D` images, `3D/4D` grids).
  - `beast/causal.py` — **`BEAstCausal`**: Token-causal 1D LLMs (data-dependent $\gamma_j(\bar{x}_j)$, seam-free `overlap_size = chunk_size`, EOS document isolation, and exact $O(1)$ `step_token()` decode cache).
  - `beast/stream.py` — **`BEAstStream`**: Causal time × bidirectional $k$-D space (`3D` video, `4D` volumetric video, scene-cut data-dependent $\gamma_t(\bar{x}_t)$).
- `tests/` — Verification & multi-dimensional Sins torture battery:
  - `tests/test_contracts.py` — 11 machine-precision invariants (Born-L2 parity, `1D–4D` Morton bijection, strict 1D/3D causality, mid-chunk EOS isolation, Mamba-2 `segsum` guard, exact `forward() == step_token()`, `0` Dynamo graph breaks across all 3 classes, BF16 grads).
  - `tests/test_sins_nd.py` — Unified `1D • 2D • 3D • 4D` Sins torture suite + `4K` XL FP16 scaling.
- `evals/` — End-to-end training benchmarks:
  - `evals/train_modded_nanogpt.py` — 124M `modded-nanogpt` drop-in benchmark on FineWeb10B (`./data/fineweb10B/`).
- `docs/` — Camera-ready Figure 1 (`fig1_beast_arxiv.{svg,png}`) and architecture diagrams.
- `HOLISTIC_REPORT.md` & `results/` — Consolidated benchmark tables, JSON logs, and plots.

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
