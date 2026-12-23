# BEAst Benchmark Report

All runs below were measured on a single NVIDIA RTX 3090 (24 GB). Every table compares pure `BEAst` (zero global $O(N^2)$ Softmax layers) directly against pure `Softmax` (PyTorch SDPA / FlashAttention-2) and flat L1 baselines.

## Summary: Pure `BEAst` vs. Pure `Softmax`

| Benchmark | Pure `Softmax` $O(N^2)$ | Pure `BEAst` $O(N)$ | Notes |
|---|---:|---:|---|
| Code+Prose+LaTeX byte LM (14.7M, val@512 / ZS 2K Q4) | 3.250 / 3.812 BPB | **3.130 / 3.248 BPB** | Lower BPB at all 3 tested scales |
| FineWeb10B 124M iso-step (T=1K, 200 steps, 6.55M tok) | **5.3413** (84.9M) | 5.3763 (79.3M, -5.6M) | Softmax ahead at 1K (+0.035); BEAst slightly ahead on 4K Q4 (5.3407 vs 5.3422) |
| FineWeb10B 124M iso-wall-clock (T=2K, 355s) | 5.1691 (23.1k tok/s) | **4.9279** (31.3k tok/s) | -0.241 at 2K, -0.274 at 4K Q4 in the same wall time |
| 124M compiled fwd+bwd speed (1K -> 2K -> 4K) | 34.8k -> 25.3k -> 16.0k | **34.8k -> 35.1k -> 34.1k** | Flat throughput across length (2.13x faster at 4K) |
| 32K decode serving (BS=16, 24L XL) | 72.0 GB (OOM) / 18.9 ms | **0.82 GB / 1.44 ms** | Constant O(1) decode state (88x smaller cache) |
| 1D bidirectional motif pairing (ZS T=4K) | 6.90% | **63.77%** | Binary Morton tree |
| 2D 950:1 needle-in-sky (32x32 / ZS 48x48) | 17.2% / 0.9% | **94.9% / 79.7%** | Global Gram whitening |
| 2D XL layer latency at 4K (4096p, FP16) | 411.6 ms | **73.9-84.4 ms** (8.26M) | ~5x faster with 1.2M fewer params |
| 2D 28-NFE pixel ODE (256p single-image overfit) | **30.37 dB** | 28.47 dB (6.1% leaves) | Softmax ahead by +1.9 dB on single-image overfit |
| 3D video occlusion re-ID (ZS T=10) / T=64 VRAM | 63.2% / 12.77 GB | **96.9% / 0.58 GB** | 22x less VRAM at T=64 |
| Training peak VRAM (124M, T=1K-4K) | **5.0-7.8 GB** | 9.1-10.0 GB | SDPA recomputes in SRAM; BEAst saves FP32 scan buffers |

---

## 1. Contract Tests (`tests/test_contracts.py`, 11/11 Pass)

| Check | Measured Result |
|---|---|
| Triton `l2_born_lift96` forward / backward parity | `9.54e-07` / `3.81e-06` |
| Born-Rule kernel identity $\langle \Phi_2(q), \Phi_2(k)\rangle = (1 + q^\top k)^2$ | `1.19e-06` (FP32) / `3.55e-15` (FP64) |
| $k$-D Morton Z-order bijection (1D, 2D, 3D, 4D non-divisible grids) | exact |
| 1D causal isolation (data-dependent $\gamma_j(\bar{x}_j)$, $W_{\text{ov}} = C$) | `< 1e-05` future leak |
| Mid-chunk EOS cross-document isolation (writer and reader) | `0.00e+00` leak |
| Parallel `forward()` vs. $O(1)$ `step_token()` equivalence (213 tokens) | `7.45e-07` (FP32) |
| 3D frame causality (data-dependent $\gamma_t(\bar{x}_t)$) | `< 1e-05` future-frame leak |
| Dynamo graph breaks (`BEAstCausal`, `BEAstGlobal`, `BEAstStream`) | `0`, `0`, `0` |
| Ordinary Kriging ($V = c \Rightarrow Y = c$) and zero-residual fixed point | `2.53e-05` / `0.0` exact |
| Extreme `segsum` guard (`log_gamma = -50`, 64 chunks, upper diff `+3200`) | finite fwd and bwd |
| $O(N_c)$ hierarchical super-block scan vs. dense scan (`Nc = 300`) | `1.57e-05` |

---

## 2. Byte-Level Code + Prose + LaTeX LM Scaling (`T_train = 512`)

Trained in BF16 on a 1.48 MB UTF-8 corpus of Python, Markdown, and LaTeX files across three scales, then evaluated at `T = 512` and zero-shot at `T = 1024` and `T = 2048` (lower bits-per-byte is better).

| Scale | Architecture | Params | Val BPB @ 512 | ZS @ 1024 | ZS @ 2048 | Late 1.5K-2K BPB | Max $\kappa(G)$ @ 2K |
|---|---|---:|---:|---:|---:|---:|---:|
| 4L x 192d | `Softmax` | 1.82M | 3.565 | 3.801 | 4.067 | 4.508 | - |
| | `ChunkDelta L1` | 1.88M | 3.888 | 3.928 | 3.948 | 4.010 | 36.8 |
| | `BEAst` | 1.95M | **3.221** | **3.350** | **3.326** | **3.374** | 265.2 |
| 6L x 256d | `Softmax` | 4.89M | 3.387 | 3.571 | 3.846 | 4.271 | - |
| | `ChunkDelta L1` | 4.91M | 3.889 | 3.916 | 3.935 | 4.003 | 37.4 |
| | `BEAst` | 5.05M | **3.166** | **3.313** | **3.274** | **3.305** | 222.0 |
| 8L x 384d | `Softmax` | 14.26M | 3.250 | 3.431 | 3.557 | 3.812 | - |
| | `ChunkDelta L1` | 14.31M | 3.937 | 3.987 | 3.991 | 4.033 | 43.8 |
| | `BEAst` | 14.76M | **3.130** | **3.282** | **3.254** | **3.248** | 263.9 |

---

## 3. 1D Causal Synthetic Probes and Ablations (`4L x 192d`)

| Variant | MQAR (K=16, T=256) | RULER 8-Needle (T=512) | RULER 2-Hop VarTrack (T=320) |
|---|---:|---:|---:|
| `Softmax` | 22.97% | 33.74% | **26.56%** |
| `ChunkDelta L1` (no local) | 20.51% | 5.08% | 3.91% |
| `BEAst` ablation: L1 far (`d=32`) | **70.83%** | 5.18% | 2.83% |
| `BEAst` ablation: overwrite (no `V-I0`) | 29.88% | **37.70%** | 25.49% |
| `BEAst` ablation: no decay ($\gamma=1$) | 23.46% | 27.59% | 25.29% |
| `BEAst` (L2 Born-Kriging + residual) | 39.09% | 11.47% | 25.78% |

Note: the L1 `d=32` ablation scores higher on discrete ID MQAR because it has 32 raw key dimensions instead of 12, but drops to 2.83% on multi-hop variable tracking and 5.18% on 8-needle.

---

## 4. Inference Scaling (`dim=1536, 24 heads`, RTX 3090 FP16)

Single-layer prefill (`BS=1`, eager PyTorch):
- `1K`: Softmax `0.7 ms` (1.51M tok/s) vs. BEAst `2.1 ms` (494k tok/s)
- `16K`: Softmax `20.3 ms` (807k tok/s) vs. BEAst `25.0 ms` (655k tok/s)
- `32K`: Softmax `63.8 ms` (513k tok/s) vs. BEAst **`48.4 ms`** (677k tok/s)

Batched decode (`BS=16`, 24-layer cache footprint and single-layer step latency):

| Context (`BS=16`) | Softmax 24L KV Cache | BEAst 24L $O(1)$ State | Softmax 1L Step | BEAst 1L Step |
|---:|---:|---:|---:|---:|
| 1,024 | 2.25 GB | **0.82 GB** | **0.74 ms** | 1.44 ms |
| 4,096 | 9.00 GB | **0.82 GB** | 2.39 ms | **1.44 ms** |
| 16,384 | 36.00 GB (> 24 GB) | **0.82 GB** | 9.24 ms | **1.44 ms** |
| 32,768 | 72.00 GB (OOM) | **0.82 GB** | 18.92 ms | **1.44 ms** |

---

## 5. 1D Bidirectional, 2D Vision, and 3D/4D Video (`tests/test_sins_nd.py`)

- 1D bidirectional motif pairing (`T=1024` -> ZS `T=4096`): Softmax `17.19% -> 6.90%`, `BEAstGlobal` (binary Morton tree) **`70.84% -> 63.77%`**.
- 2D 950:1 needle-in-sky (`32x32` -> ZS `48x48`): Softmax `17.21% -> 0.91%`, `BEAstGlobal` (6.1% leaves) **`94.86% -> 79.74%`**.
- 2D sparse hot faces (87.5% background, 12.5% faces): Softmax `99.84% -> 99.60%`, `BEAstGlobal` (6.1% leaves) **`98.26% -> 95.10%`**.
- 2D dual-scale GI (`4x4` face + distant beacon): Softmax `79.98% -> 79.39%`, `BEAstGlobal` (6.1% leaves) **`99.37% -> 99.12%`**.
- 2D single-image 28-NFE pure-noise pixel ODE (`256x256`): Softmax `30.37 dB`, Gram-Delta v1 `28.47 dB`, `BEAst` (6.1% leaves) `28.47 dB`.
- 2D XL layer latency (`dim=1536, 24 heads`, FP16): at `4096x4096`, FlashAttention-2 takes `411.6 ms`, `BEAstGlobal` (`8.26M`) takes `73.9-84.4 ms` (`3.98 GB`).
- 3D video occluded character re-ID (`T=6` -> ZS `T=10`): frame-independent 2D `-3.34%`, 3D Softmax `63.23%`, `BEAstStream` **`97.49% -> 96.69%`**. At `T=64` frames (`512p`, `dim=1024`, 1 layer FP16): 3D Softmax `588.7 ms / 12.77 GB` vs. `BEAstStream` **`211.6 ms / 0.58 GB`**.
- 4D volumetric video (`T=4, 4x4x4` -> ZS `T=8`): `BEAstStream` (3D octree) **`98.72% -> 98.37%`**.

---

## 6. 124M `modded-nanogpt` on FineWeb10B (`evals/train_modded_nanogpt.py`, Compiled BF16)

### 6A. Full 12-Layer Forward + Backward Scaling (8,192 tok/microbatch)

| Variant (Non-Emb) | T = 1,024 (B=8) | T = 2,048 (B=4) | T = 4,096 (B=2) |
|---|---:|---:|---:|
| `softmax` (84.93M) | 34.8k (235ms / 5.0G) | 25.3k (324ms / 6.9G) | 16.0k (511ms / 6.9G) |
| `beast` (79.40M) | 34.8k (236ms / 9.1G) | **35.1k** (233ms / 9.1G) | **34.1k** (240ms / 9.2G) |

### 6B. Iso-Step Comparison (`T = 1,024`, 200 steps = 6.55M tokens)

| Variant (Non-Emb) | Steps / Tokens | val@1K | ZS 4K | Late 3K-4K Q4 | tok/s | Wall Time | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `softmax` (84.93M) | 200 (6.55M) | **5.3413** | **5.3514** | 5.3422 | 39.4k | 166.5s | **7.75 GB** |
| `beast` (79.34M) | 200 (6.55M) | 5.3763 | 5.3647 | **5.3407** | **40.6k** | **161.5s** | 9.79 GB |

At `T = 2,048` step 250 (8.19M tokens), `softmax` reached `5.1691` (355s, after LR cooldown) while `beast` was at `5.2530` (261s, still on plateau LR of its 340-step run).

### 6C. Iso-Wall-Clock Comparison (`T = 2,048`, ~355s GPU time)

| Variant (Non-Emb) | GPU Time | Tokens | val@2K | ZS 4K | Late 3K-4K Q4 | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| `softmax` (84.93M) | 355.1s | 8.19M | 5.1691 | 5.1687 | 5.1489 | 23.1k |
| `beast` (79.40M) | 355.5s | 11.14M | **4.9279** | **4.9110** | **4.8753** | **31.3k** |

---

## 7. Limitations and Caveats

1. **Custom kernels and precision:** The `modded-nanogpt` throughput numbers rely on our Triton `triton_l2_born_lift96` kernel, custom-op 1-trsm `sym_cholesky_solve`, `torch.compile`, and TF32 (`float32_matmul_precision="high"`). PyTorch SDPA likewise calls optimized CUTLASS/FlashAttention-2 kernels, so this is a compiled-vs-compiled comparison; uncompiled eager PyTorch `BEAst` is roughly 2x slower at `T <= 1K`.
2. **Short FineWeb10B runs:** The 124M runs cover 6.55M to 11.14M tokens (`val` around 4.9-5.4) on one RTX 3090. That is far short of the ~0.8B-2.5B tokens required to reach `val <= 3.28` or verify scaling at 1B+ parameters.
3. **Iso-step vs. iso-wall-clock and parameter count:** Pure `BEAstCausal` had 5.5M fewer non-embedding parameters than Softmax (`79.4M` vs. `84.9M`, `d_local = 64`). On an iso-step basis at `T = 1,024`, it is `+0.035` nats behind Softmax before edging slightly ahead on 4K Q4. Its `-0.241` nat advantage at `T = 2,048` is iso-wall-clock (processing 11.14M vs. 8.19M tokens in 355s).
4. **Far-field rank ceiling (91 modes) and selectivity:** Beyond the local causal window, context is compressed into 91 degree-2 modes per head. The $(1 + q^\top k)^2$ kernel has a 4:1 peak-to-orthogonal ratio compared to Softmax's exponential sharpness, so verbatim recall of 100+ unrelated distant entities hits a fixed capacity limit unless `d_far_in` is widened.
5. **Sparsity assumptions (`BEAstGlobal`):** Running 6.1% fine leaf tiles assumes most of the grid is smooth. On a 100% dense adversarial crowd with zero background, accuracy drops from `99.6%` (dense leaves) to `80.9%`. Under heavy adversarial Gaussian static (`std = 8.0` vs. `0.25` target faces), hard top-$K$ pruning still loses gradient on unselected tiles (`44.5%` with relative residual routing).
6. **Training VRAM:** Inference cache is 88x smaller at 32K (`BS=16`), but training peak VRAM is `+1.3-2.3 GB` higher than SDPA (`9.1-10.0 GB` vs. `5.0-7.8 GB`) because Stage-1 FP32 scan buffers are kept for backward rather than recomputed.
7. **Diffusion scope and hardware:** The 28-NFE ODE test is a single-image `256x256` diagnostic, not a full FID run. All measurements are from a single RTX 3090 (Ampere `sm_86`), with no H100 (`FA3`/`FP8`) or multi-node benchmarks yet.

---

## Artifacts

- Figures: `docs/fig1_beast_arxiv.{svg,png}`, `results/beast_quadtree_and_fft_proof.png`, `results/beast_holistic_dashboard.png`
- Raw JSON logs: `results/{llm_1d_results,vision_2d_and_video_3d_results,mngpt_2k_softmax,mngpt_2k_beast}.json`
