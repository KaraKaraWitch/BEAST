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

### 1. Standard Attention works, but pays $O(N^2)$

$$
\mathbf{y}_i = \sum_{j=1}^{N} \mathrm{softmax}\!\left(\frac{q_i^\top k_j}{\sqrt{d}}\right) v_j
$$

Every token compares against every other token directly. Recall is strong, but compute scales as $O(N^2)$ and autoregressive KV-cache memory scales as $O(N)$—which hits a wall at long context (`32K+`) and high-resolution images (`4K = 65,536` patches).

### 2. Linear RNNs (`RWKV-7`, `DeltaNet`) prove a compact $d \times d$ state works in $O(N)$

$$
S_t = S_{t-1}\big(w_t - k_t k_t^\top\big) + v_t k_t^\top, \qquad \mathbf{y}_t = q_t^\top S_t
$$

We know this works in practice: maintaining a fixed-size associative memory $S_t$ gives linear $O(N)$ scaling and constant $O(1)$ decode memory. The catch is that updating $S_t$ one token at a time is an *online* rank-1 approximation—it introduces 1D scan-order bias (awkward in 2D/3D) and can only partially decorrelate overlapping keys before earlier tokens decay.

### 3. Solving that same Delta Rule in closed form gives Inverse-Gram Ridge Attention (`Gram-Delta`)

$$
S = \big(K^\top B K + \lambda I\big)^{-1} K^\top B V, \qquad Y = Q S
$$

*(Rooted in inverse-Gram / least-squares attention: Garnelo & Czarnecki, `arXiv:2305.10203`; Coulombe, `arXiv:2504.09663`.)*

Instead of approximate sequential updates, inverting the tiny $d \times d$ Gram matrix solves the exact global least-squares fit in one shot. Correlated background tokens (e.g. 950 sky patches) automatically whiten down into one subspace direction rather than drowning out a rare foreground token—still strictly $O(N)$ and order-free.

**Where flat `Gram-Delta` still hits a wall:**
1. **Linear signed kernel ($q^\top k$):** can flip sign and only fits flat hyperplanes rather than sharper positive peaks.
2. **Global rank ceiling ($d$ slots for the whole canvas/sequence):** once a scene has more distinct fine details than global slots (e.g. `128` local entities competing for `64` slots), a single global solve inevitably blurs them.

### 4. Real-time graphics solved this exact transport bottleneck decades ago

Kajiya's rendering equation is the exact same linear transport problem:

$$
L_{\text{out}}(\mathbf{x}) = L_e(\mathbf{x}) + \int K(\mathbf{x}, \mathbf{y})\, L_{\text{in}}(\mathbf{y})\, d\mathbf{y}
$$

- **Flat linear `Gram-Delta`** behaves like a single **L1 Spherical Harmonics probe**: fast, de-crowded broad context, too smooth and rank-capped for dense fine detail.
- **Lifting keys to a degree-2 non-negative basis $\Phi_2(k)$** behaves like upgrading **L1 → L2 SH** (strictly non-negative, sharper directional lobes, `100%` `RoPE`-compatible, with Ordinary Kriging $\sum w = 1$):

$$
\big\langle \Phi_2(q),\, \Phi_2(k) \big\rangle = \big(1 + q^\top k\big)^2 \ge 0
$$

- **How engines (`Radiance Cascades`, `Virtual Shadow Maps`) recover crisp local detail without $O(N^2)$:** stop cramming high-frequency detail into the global probe—use the global probe for the far-field, and refine **only the unexplained residual** locally through a coarse-to-fine hierarchy.

### 5. Where that lands: `BEAst`

Putting those observations together gives a two-stage coarse-to-fine $O(N)$ operator:

$$
I_0 = \Phi_2(Q_g)\Big(W \cdot \big(\Phi_2(K_g)^\top B \Phi_2(K_g)\big) + \Lambda_0\Big)^{-1}\Big(W \cdot \big(\Phi_2(K_g)^\top B V\big)\Big)
$$

$$
I_\ell = I_{\ell-1} + \alpha_\ell \odot \mathrm{LocalSolve}\!\big(Q_\ell, K_\ell,\; \underbrace{V - I_{\ell-1}}_{\text{unexplained residual}}\big)
$$

- **Stage 1 ($I_0$):** Non-negative degree-2 ridge memory (`12 → 96` fused Triton lift + FP32 Cholesky). Runs as one global solve in bidirectional grids (`BEAstGlobal`), or a data-dependent causal prefix scan $W$ in 1D LLMs (`BEAstCausal`) and 3D/4D video (`BEAstStream`).
- **Stage 2 ($\Delta J_\ell$):** Fits **only the residual $V - I_{\ell-1}$**—either on active Top-$K$ blocks of a flat Morton $2^k$-tree (`1D` binary tree, `2D` quadtree, `3D` octree) or a seam-free causal overlap window (`BEAstCausal`). Because the update is additive on the residual, whatever $I_0$ already got right stays untouched ($V = I_0 \Rightarrow \Delta J_\ell = 0$).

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
