# Hourly Frontier Research Wave 1

**Panel seat:** Opus 5.5 (`claude-opus-5-5`) · **IDs:** `OPUS-W1-01` to `OPUS-W1-12` · **Date:** 2026-12-05

## 0. Shared planning assumptions (check against `config.json` before running any kill test)

Every byte and FLOP number below comes from this assumed Qwen4-35B-A3B shape, modeled on the Qwen3.5-35B-A3B hybrid layout. All numbers scale linearly if the real config differs.

| Field | Assumed value |
|---|---|
| Hidden `H` | 2048 |
| Layers | 40 = 30 Gated DeltaNet (GDN) + 10 full GQA attention (every 4th layer) |
| Full attention | 16 Q heads × 256 dims, 2 KV heads, partial RoPE (64 of 256 dims) |
| GDN | 16 QK heads × 128, 32 V heads × 128 |
| MoE | 256 routed experts (top-8) + 1 shared expert, expert intermediate `I = 512` |
| Vocab | 248,320 (untied) |

**Derived decode byte budget per token** (body at 3.0 bpw, `lm_head` coarse pass at 2 bpw, as in RERANK):

| Component | Active params | Bytes per token | Share |
|---|---|---|---|
| Routed + shared experts | 1.13 B | 424 MB | 41% |
| GDN projections | 1.00 B | 375 MB | 36% |
| Full-attention projections | 0.27 B | 101 MB | 10% |
| `lm_head` (coarse pass) | 0.51 B | 127 MB | 12% |
| **Total** | **2.91 B** | **≈1.03 GB** | 100% |

- **Decode bandwidth ceilings:** RTX PRO 6000 at 1,792 / 1.03 ≈ **1,740 tok/s**. DGX Spark at 273 / 1.03 ≈ **265 tok/s**.
- **KV cache per token:** 10 layers × (K + V) × 2 heads × 256 × 2 B = **20 KB** in BF16. At 256K context, each decode step reads **5.2 GB of KV**, which is 5× the weight bytes. Long-context decode is bound by KV reads, not weights.
- **GDN state per sequence:** 30 × 32 × 128 × 128 × 2 B ≈ **31 MB** in BF16.
- **Prefill FLOPs per token:** linear layers cost 4.8 GFLOP. Attention costs 82K·N FLOP per token on average for a prompt of length N. At N = 128K that is 10.7 GFLOP, so attention is 69% of prefill.

Each idea below is checked against the 163-item kill list and the Batch 1/2 list. Each one also names its nearest published prior art, so the "new" claim stays honest.

---

## AXIS 1 · Ultra-Small Quant Sizing

### OPUS-W1-01 · `HOLLOW` · One shared whitened subspace per layer for all 256 experts, plus a 1.25-bpw trellis residual

**Hook.** In a layer, all 256 experts' gate and up projections read the same normed hidden vector `x`. So they share one input covariance `Σ`. Because LLM activations are very anisotropic, the part of the weights that actually matters for the loss may sit in a small common subspace. HOLLOW stores that subspace once per layer and spends the trellis bits only on what is left. The method works for any MoE with a shared router input: DeepSeek, Qwen, GLM, MiniMax and Llama-MoE.

**Math (closed form, one eigendecomposition per layer).**
```
W_e ∈ R^{2I×H}  (gate‖up stacked),  p_e = route freq × mean gate weight
C   = Σ_e p_e · Σ^{1/2} W_eᵀ W_e Σ^{1/2}                 (H×H)
V   = top-r eigvecs of C,   η(r) = Σ_{i≤r} λ_i / tr(C)
B   = Σ^{-1/2} V            (H×r, FP8, shared by all experts in the layer)
A_e = W_e Σ^{1/2} V         (2I×r, 4 bpw, per expert)
R_e = W_e − A_e Bᵀ          (QTIP at 1.25 bpw with the usual Hessian Σ)
Runtime: z = Bᵀx (once per layer per token);  y_e = A_e z + R_e x
```
**Bit accounting at r = 256.** `A_e` is 1/8 of `W_e`, so 4 bpw on it costs +0.5 bpw. Total: 1.25 + 0.5 = **1.75 bpw**.

**Distortion versus plain QTIP at the same rate**, using `D(R) ∝ 2^{−2R}`:
```
D_plain  = 2^{−3.5}·tr(C)                           = 0.088·tr(C)
D_hollow = (1−η)·2^{−2.5}·tr(C) + η·2^{−8}·tr(C)    = (0.177 − 0.173η)·tr(C)
Break-even: η = 0.51.   At η = 0.75: D = 0.047·tr(C), which equals plain QTIP at 2.2 bpw.
```
Down projections get the mirror construction: a shared left basis in the residual-stream output space.

**Gain and cost.**

| | Value |
|---|---|
| Size | 32.2 B expert params at 1.75 bpw = **7.0 GB**. Non-expert weights add 1.9 GB. Total ≈ **9 GB**, so a 35B MoE fits 12 GiB with room for KV. |
| Quality | Matches a 2.2 bpw model if η ≥ 0.75 (about 0.45 bpw for free). |
| Decode bytes | Same as plain 1.75 bpw, plus 20 MB per token for `Bᵀx` (+2%). |
| `sm_120` | Adds one tiny GEMV per layer. No change to the tensor-core path. |
| `sm_121` | Bandwidth-bound, so it runs 20% faster than a 2.2 bpw model of equal quality. |

**30-min kill test.**
1. Collect `Σ` and `p_e` for layers 10 and 30 on 512K calibration tokens (about 5 min).
2. Compute `C` and its eigendecomposition (2048², takes seconds). Report η(256).
3. Check the shared-Σ assumption: for the 16 most-used experts, recompute η with the routing-conditioned `Σ_e`.

- **KILL** if η(256) < 0.55 on either layer, or if η with `Σ_e` differs from η with `Σ` by more than 0.05.
- **PASS → stage 2:** quantize one layer both ways at a matched 1.75 bpw. Require held-out layer-output MSE(HOLLOW) ≤ 0.7 × MSE(plain).

**Prior art and dedup.** Sub-MoE and MoE-SVD do joint expert SVD, but unwhitened, without routing weights, and they truncate the residual instead of coding it. NEON-08+09 Re-Basin measured *permutation* alignment, not a shared subspace under whitening, so its 0.52% result does not answer this question.

---

### OPUS-W1-02 · `NEURON-WATERFILL` · Reverse water-filling at single-neuron granularity across all experts, packed into QTIP tiles with an exact permutation

**Hook.** Mixed precision today stops at whole experts or whole tensors. In a SwiGLU block, the unit that actually carries information is one neuron: gate row *n*, up row *n* and down column *n* together. You can permute neurons freely without changing the output (an exact gauge symmetry). That lets you sort neurons by bit rate into contiguous 16-neuron tiles at zero runtime cost. The importance of neurons across 256 × 512 experts spans decades, and classic rate-distortion theory says that spread is worth real bits.

**Math.**
```
Neuron n of expert e:  λ_n = p_e · E[a_n²] · ‖W_d[:,n]‖²      (a_n = silu(g_n)·u_n)
Objective: min Σ_n λ_n 2^{−2R_n}   s.t.  Σ_n R_n = R̄·N
Water-filling: R_n = clip(½·log2(λ_n/θ), R_min, R_max), with θ set by the budget.
Snap R_n to integer QTIP K ∈ {1,2,3,4}. Permute so each class is tile-contiguous.
Each class block becomes its own QTIP sub-tensor with its own K.
Bits saved at equal distortion (unclipped):  ΔR = ½·[log2 AM(λ) − E log2 λ]
If ln λ ~ N(μ, s²):  ΔR = s² / (4 ln 2).   s = 1.0 → 0.36 bpw.   s = 1.5 → 0.81 bpw.
```
Routing frequency `p_e` is roughly Zipf-distributed across experts, which pushes `s` up.

**Gain and cost.**
- Predicted 0.3 to 0.8 bpw saved at equal loss. That is about 1.2 to 3.2 GB on the 32 B expert params, or a 1.75 bpw model behaving like 2.3 to 2.5 bpw.
- Decode bytes are unchanged at the same average bpw.
- The kernel must dispatch up to 4 K values per expert matrix. Trellis decode ALU cost scales with K, but the average is unchanged.
- It composes with OPUS-W1-05: sort lexicographically by (rate class, skip probability).

**30-min kill test.**
1. Run one pass of 1M calibration tokens to collect router statistics and `E[a_n²]` for all 40 × 256 × 512 neurons (about 10 min).
2. Fit `s`. Compute the clipped water-filling saving at R̄ = 2 with K ∈ {1,2,3,4}.

- **KILL** if the predicted saving is < 0.25 bpw.
- **PASS → stage 2:** 4 layers at an average of 1.75 bpw (water-filled) must reach per-layer output MSE ≤ uniform 2.0 bpw.

**Prior art and dedup.** MxMoE and MoQE allocate precision per expert. SqueezeLLM splits dense and sparse outliers per channel. Neither does joint neuron-level water-filling with gauge-permuted trellis tiles. This is not EXP-034 Equitz-Cover, which is successive refinement, and not Jaccard tile-packing, which groups tiles by co-activation across experts.

---

## AXIS 2 · Zero-Drift / Anti-Intelligence-Loss

### OPUS-W1-03 · `RICHARDSON-BITS` · Extrapolating logits across bit-width to cancel the systematic part of quantization error

**Hook.** Quantization noise is not all zero-mean at the network level. Extra variance inflates RMSNorm denominators, which shrinks signal. SiLU is convex, so noise shifts its mean. Softmax compresses noisy logits. All of these biases scale with the noise variance σ², and σ² ∝ 4^{−b}. Richardson extrapolation removes an error term with a known scaling law. We already store nested bit-planes (NEON-24), so a low-precision stream and a high-precision stream can share one weight read. In bandwidth-bound decode, the second stream is almost free. This applies to every quantized model with a nested or residual code.

**Math.**
```
Model:   ℓ(b) = ℓ* + β·σ_b² + ξ_b,   σ_b² ∝ 2^{−2b},   ξ zero-mean
Planes:  hi = b bits, lo = (b − Δ) bits,   ρ = σ_lo²/σ_hi² = 4^Δ   (Δ = 2 → ρ = 16)
Extrapolate:  ℓ̂ = ℓ_hi − (ℓ_lo − ℓ_hi)/(ρ − 1)       → bias term cancels exactly
Noise:   nested refinement gives ξ_lo = ξ_hi + η with η ⊥ ξ_hi and Var η ≈ (ρ−1)·Var ξ_hi
         Var(ℓ̂ − ℓ*) = Var ξ_hi · (1 + 1/(ρ−1)) = 1.067·Var ξ_hi
Net win iff  β²σ_hi⁴ > Var ξ_hi / 15.
```
A naive weight-space extrapolation would overshoot, because `e_hi ⊥ r`. The extrapolation has to happen in logit space, where the bias lives.

**Tangent mode (default).** The lo stream reuses the hi stream's KV and GDN state. It uses its own hidden state and lo weights for the current-token path only. Extra KV memory is zero. Each GEMV becomes `[x_hi, x_lo]` (batch 2) against one decoded tile.

**Gain and cost.**
- Removes the systematic share of KLD_net. The kill test fits λ and reports the achieved reduction.
- `sm_120`: +5 to 15% decode latency (shared trellis decode, 2× FMA).
- `sm_121`: about +5%, since Spark has spare compute.
- VRAM: one scratch hidden-state stream, under 1 MB.
- Optional: 3 planes allow a second-order Richardson step.

**30-min kill test.**
1. Run 128 hard prompts (math and code) × 512 tokens, teacher-forced. Record logits from BF16, the 4-bit hi stream and the 2-bit lo stream in tangent mode.
2. Fit a scalar λ on half the data: `ℓ̂ = ℓ_hi + λ(ℓ_hi − ℓ_lo)`. Evaluate on the other half.

- **PASS** if KLD(BF16 ‖ ℓ̂) drops ≥ 15% versus ℓ_hi, n_10 drops ≥ 15%, and the fitted λ lies in [0.5, 2] × the theoretical 1/15. That last condition confirms the scaling law.
- **KILL** if the KLD drop is < 5%, or if λ has the wrong sign.

**Prior art and dedup.** Richardson extrapolation is standard numerics. I have found no prior work applying it across quantization bit-widths. NEON-24/OPUS-08 *escalates* precision on selected tokens. This idea instead *extrapolates past* the top plane on every token.

---

### OPUS-W1-04 · `FENCE-BLEND` · Insurance at the top-k boundary, with the band width calibrated to the router's measured quantization noise

**Hook.** In a quantized MoE, the biggest discontinuous source of drift is routing flips. A small change to the hidden state swaps expert #8 for expert #9, and that expert's whole output changes. Hard top-k is a step function. FENCE-BLEND smooths it, but only inside a band whose width comes from the measured router-logit noise of *this specific quant*. Outside the band, behavior is exact top-k. This applies to every top-k MoE.

**Math.**
```
Router logits sorted: r_(1) ≥ … ≥ r_(256).   Margin m = r_(8) − r_(9).
σ_l = std(r^quant − r^bf16), measured per layer.   Flip prob ≈ Φ(−m/(√2·σ_l)).
Band: δ_l = 2√2·σ_l.   α = clip(m/δ_l, 0, 1).
y = Σ_{i≤7} g_i E_i + ½(1+α)·g_8 E_8 + ½(1−α)·g̃_9 E_9,   where g̃_9 = g_8·e^{r_(9) − r_(8)}
At m ≥ δ_l: exactly top-8.   At m → 0: symmetric blend.
Expected error versus the unknown full-precision choice: hard pick ½‖Δ‖², blend ¼‖Δ‖²  → 2× lower.
y is continuous in m, which removes the top-k step.
```

**Gain and cost.**
- Targets the n_10 tail on math and code, where one flipped expert in an early layer cascades.
- Cost: if a fraction *f* of (token, layer) pairs fall in the band, routed expert bytes rise by *f*/8. At f = 10%, that is +1.25% expert bytes, or +0.5% total. This is the same on `sm_120` and `sm_121`.
- No extra VRAM.

**30-min kill test.**
1. Run 256 hard prompts through BF16 and the 2.5 bpw quant. Log router logits for all layers. Compute the per-layer top-8 set mismatch rate and σ_l (about 15 min).
2. Run FENCE-BLEND on 128 held-out prompts.

- **KILL** if the mean top-8 mismatch rate is < 2% per layer (nothing to fix), or if ΔKLD_net > −10% relative.
- **PASS** if KLD_net drops ≥ 10% and n_10 drops ≥ 15% with ≤ 1% decode slowdown.

**Prior art and dedup.** Top-p routing and adaptive-k routing are training-time capacity mechanisms. The killed `w^1.2` router power reshapes gate weights globally. FENCE-BLEND is a post-quantization patch inside a calibrated noise band that is exact elsewhere.

---

## AXIS 3 · Decode Speed

### OPUS-W1-05 · `GATE-FIRST COLD-TILE` · Compute gate first, then skip whole 16-neuron up/down tiles that a calibrated bound marks as dead

**Hook.** SwiGLU gives a free predictor: once `g = W_g x` is computed, any neuron with `silu(g_n) ≈ 0` contributes nothing, so its up row and down column never need to be read. Prior activation-sparsity work skips individual channels in dense models, which does not match trellis tiles. COLD-TILE uses the exact neuron-permutation gauge to pack neurons that are likely to die together into the same 16-neuron QTIP tile. Then it skips whole tiles. This works for every SwiGLU MoE or dense model.

**Math.**
```
Per expert: compute g = W_g x in full.
Bound per neuron: |a_n|·‖d_n‖ ≤ |silu(g_n)| · ν_n · ‖d_n‖,  where ν_n = P99(|u_n·x|) from offline data
Skip neuron n if |silu(g_n)|·ν_n·‖d_n‖ < τ.   Skip a tile if all 16 of its neurons qualify.
Permutation: sort neurons by offline P(skip), applied to gate rows, up rows and down columns.
Expert bytes = 1/3 (gate) + 2/3·(1 − s_tile).
Total decode saving = 0.41 × (2/3) × s_tile.   s_tile = 0.5 → 13.7% fewer bytes → ≈1.16× decode
```

**Gain and cost.**
- `sm_120`: about 1.10 to 1.16×. The gate GEMV becomes a serial dependency per expert, which costs one extra sync inside the expert kernel.
- `sm_121`: the full bandwidth gain, since Spark is purely bandwidth-bound.
- 16–24 GiB GPUs: same bandwidth gain.
- VRAM: `ν_n` adds 1 FP16 value per neuron (10 MB).
- Requires splitting fused gate‖up tile layouts.

**30-min kill test.**
1. PyTorch reference with BF16 weights on 1M tokens. Sweep τ so that ΔKLD_net ≤ 0.002 on 64 hard prompts.
2. Apply the greedy permutation and report the achieved `s_tile`.

- **KILL** if `s_tile` < 0.30, meaning the saving would be under 8%.
- **PASS → kernel:** the tile-skip GEMV must reach ≥ +8% tok/s on Spark at the same KLD.

**Prior art and dedup.** CATS thresholds gate activations and TEAL thresholds magnitudes, both in dense models at channel granularity. This idea adds MoE, trellis-tile alignment through an exact permutation, and a calibrated per-neuron bound. It is not Jaccard tile-packing, which groups tiles across experts by co-activation.

---

### OPUS-W1-06 · `GUMBEL-A*-HEAD` · Exact sampling over a 248K vocab while reading about 3% of `lm_head`

**Hook.** RERANK still reads the full low-bit head on every token: 127 MB, or 12% of decode bytes, and up to 30% in small-active models with big vocabularies. A* sampling (top-down Gumbel-max) gives *exact* samples from softmax(ℓ/T) using branch-and-bound over row clusters. Greedy decoding is the T → 0 limit: exact argmax. Nobody has wired A* sampling into an LLM decode loop. This applies to every LLM, and the gain grows with vocab size.

**Math.**
```
Offline: k-means lm_head rows into C = 2048 clusters (≈121 rows each). Store rows cluster-contiguous.
Per cluster: PCA basis Φ (m = 32), box [lo_c, hi_c] in Φ-coords, residual radius ρ_c.
Exact bound: max_{i∈c} q·w_i ≤ U_c = Σ_k max(q̃_k·lo_ck, q̃_k·hi_ck) + ‖q − ΦΦᵀq‖·ρ_c
Sampling at temperature T:
  G_c^max ~ Gumbel(ln n_c)        (law of the max of n_c i.i.d. Gumbels)
  Priority B_c = U_c/T + G_c^max.  Pop clusters in descending B_c.
  Visit cluster: give G_c^max to a uniformly random row; the other rows get truncated Gumbels ≤ G_c^max.
                 Compute exact v_i = ℓ_i/T + G_i. Track v* = max.
  Stop when the next B_c ≤ v*.   Output is distributed exactly as softmax(ℓ/T)  (Maddison et al. 2014).
Penalties that only lower logits keep the bounds valid. Positive logit-bias tokens are evaluated explicitly.
Top-p: certified only when Z_visited plus the upper bound on unvisited mass decides the cut; otherwise fall back to a full pass.
```

**Gain and cost.**
- At a visited fraction v = 3%, `lm_head` reads drop from 127 MB to about 8 MB (4 bpw rows). That is ≈11.6% fewer total bytes, or **1.13× decode**.
- Metadata: 266 KB.
- `sm_120`: the bound evaluation is C × m = 65K FMA, negligible.
- `sm_121`: the full bandwidth gain.
- Risk flagged up front: box/ball bounds in 2048 dimensions may be loose. The kill test measures exactly that.

**30-min kill test.**
1. Dump 2K decode hidden states from real generations (5 min).
2. Offline, measure the visited cluster fraction for greedy and for T = 0.7.
3. Check exactness: 10⁵ draws at one fixed hidden state, chi-square test against the full softmax.

- **KILL** if the median v > 15%, or if the chi-square test gives p < 0.01 (a bug).
- **PASS** if v ≤ 5% on greedy.

**Prior art and dedup.** OPUS-13 RERANK reranks exactly after a full coarse pass. Approximate MIPS-softmax and SVD-softmax methods exist. This idea needs no full pass and stays exact for both sampling and argmax.

---

## AXIS 4 · Prefill Speed

### OPUS-W1-07 · `FP4-SWEEP` · W4A4 bulk prefill on MMA FP4, with an A8 tail chunk

**Hook.** Prefill is compute-bound and, on the Max-Q card, power-bound at 300 W. FP4 MMA (`mma.sync kind::mxf4nvf4`) has nominally 2× the FP8 throughput on both `sm_120` and `sm_121`, and uses less energy per op, so clocks hold up under the power cap. The bulk of a prompt only feeds KV and GDN state, while the final tokens decide the first sampled token. So the bulk runs in A4 and only the last chunk runs in A8. Precision is chosen per chunk; nothing is recomputed. This works for every model whose weights are FP4-representable.

**Math and scheduler.**
```
Prompt tokens [0, N−T_tail): MoE expert GEMMs and GDN in/out projections run in W4A4 NVFP4
  activations: 16-element blocks, E4M3 scale, after a 16×16 block-diagonal Hadamard (online)
Tokens [N−T_tail, N), T_tail = 2048: A8, the current path.
Attention, GDN recurrence, router and norms: unchanged (FP8/BF16).
Weights: NEON-25 E2M1-native QTIP gives exact E2M1 values, so the only new error is activation-side.
Amdahl: GEMM share of prefill time φ ≈ 0.85 at 1.8× → speedup = 1/(0.15 + 0.85/1.8) = 1.6×
```

**Gain and cost.**
- `sm_120`: 1.5 to 1.7×, more if the 300 W cap is currently throttling FP8.
- `sm_121`: 1.4 to 1.6×.
- VRAM: activation scales add 1/16 overhead on chunk buffers only.
- Honest scope: this is a multiplier on top of kernel-efficiency work. It cannot take 2.4K to 25K tok/s on its own.

**30-min kill test.**
1. Use 32 prompts × 16K tokens. Teacher = all-A8 prefill. Student = FP4-SWEEP.
2. Teacher-force 128 continuation tokens and measure KLD_net. Run single-needle NIAH at 64K × 20.
3. Log prefill tok/s and board power on both GPUs.

- **PASS** if prefill is ≥ 1.5× faster on `sm_120` and ≥ 1.4× on `sm_121`, mean KLD ≤ 0.003, P99 KLD ≤ 0.05, and NIAH scores 20/20.
- **KILL** on any miss.

**Prior art and dedup.** W4A4 inference work (QuaRot, NVFP4 recipes) applies A4 everywhere. Choosing precision per chunk, with the bulk in A4 and the tail in A8, is not in the 163 list. It reuses NEON-25 rather than repeating it.

---

### OPUS-W1-08 · `RELAY-MASK` · Each full-attention layer passes its exact block mass to the next one, four layers later

**Hook.** At a 128K prompt, attention is 69% of prefill FLOPs, and nearly all of it sits in the 10 full layers. In a hybrid model these layers are spaced 4 apart, and the GDN layers between them only refine the residual stream. The full layer before already knows, exactly, which key blocks carried attention mass. RELAY-MASK makes its FlashAttention epilogue emit that mass at block granularity, and the next full layer runs block-sparse on it. This targets every hybrid model (Qwen3.5/4, MiniMax, Jamba-style) and, with weaker correlation, every dense transformer.

**Math.**
```
Full layers ℓ_1 < … < ℓ_10. Block size 128.
Layer ℓ_k FA epilogue accumulates M_bc = Σ_{i∈b} Σ_{j∈c} p_ij, unioned over heads in each KV group.
  (The probabilities are already in registers, so this is +1 atomic per tile.)
Mask for ℓ_{k+1}: for each query block b, keep the smallest key-block set covering (1 − ε) of M_b·,
  plus the sink block and a 4-block local diagonal.
ℓ_{k+1} emits mass on its kept blocks, and that propagates. Dense refresh at ℓ_1 and ℓ_5.
Attention time: 10 → 2 + 8d.   At d = 0.2: 2.8× on attention.
End-to-end at 128K: 1/(0.31 + 0.69/2.8) = 1.8×.   At 1M: ≈2.6×.
```

**Gain and cost.**
- The gain grows with prompt length, on both `sm_120` and `sm_121`.
- Mask storage: (N/128)² × 1 bit per KV group, which is 1 MB at 128K.
- No gain at short context, so FP4-SWEEP covers that regime.

**30-min kill test.**
1. Use 16 prompts × 128K (RULER mix plus a concatenated code repo). Run dense FA at all 10 layers and log `M_bc`.
2. Offline, compute the mass that layer k's mask captures at layer k+1, under density ≤ 0.25.

- **KILL** if the mean captured mass is < 0.97.
- **PASS → kernel:** ≥ 1.5× prefill at 128K, with RULER-8 within 1 point of dense.

**Prior art and dedup.** OmniKV and TidalDecode reuse token selection during *decode*. MInference, XAttention and FlexPrefill estimate prefill masks from scratch. Exact mass relayed by the previous layer, built around hybrid layer spacing, is new to this list.

---

## AXIS 5 · Extreme Long Context

### OPUS-W1-09 · `CERT-PAGE` · Page skipping with a certified bound on lost attention mass (≤ ε), and host-resident KV

**Hook.** Quest-style per-dimension min/max bounds are loose in 256 dimensions. CERT-PAGE bounds each page in a PCA box plus a residual ball, then skips pages only while a *provable* bound on lost softmax mass stays under ε. That gives a mathematical guarantee against needle degradation, not just an empirical one. Partial RoPE helps: 192 of the 256 key dimensions are position-free and compress well under PCA. This applies to every transformer with a KV cache.

**Math.**
```
Per KV head: global PCA Φ (256×32), fit on calibration post-RoPE keys.
Per 64-token page p: box [lo_p, hi_p] ∈ R³² in Φ-coords;  ρ_p = max_j ‖k_j − ΦΦᵀk_j‖
Exact bound: max_{j∈p} q·k_j ≤ U_p = Σ_i max(q̃_i·lo_pi, q̃_i·hi_pi) + ‖q_⊥‖·ρ_p
  (the decomposition q·k = q̃·k̃ + q_⊥·k_⊥ plus Cauchy-Schwarz makes this rigorous)
Always compute exactly: sinks + local window A.   s_lo = max_{j∈A} q·k_j
Skip set S (lowest U_p first) such that  Σ_{p∈S} n_p·exp(U_p − s_lo) ≤ ε
Certificate: attention mass on S ≤ ε,   ‖o − o_kept‖ ≤ 2ε·max_j ‖v_j‖
GQA: take the union over the 8 query heads per KV head.
```
**Metadata.** About 130 B per page, or 0.4% of K. At 2M tokens: 31K pages × 10 layers × 2 heads = 81 MB in VRAM. Pages live in pinned host memory and are read by the kernel through zero-copy UVA. There is no host sync, so this is not EXP-079/081/083.

**Gain and cost** (assuming 1% of pages are read):

| Target | Effect |
|---|---|
| PRO 6000 @ 256K | KV read per step drops from 5.2 GB to 52 MB. Decode ceiling rises from 290 to about 1,600 tok/s. |
| Spark @ 256K | Ceiling rises from 44 to about 250 tok/s. |
| 24 GiB @ 2M | 20 GB of FP8 KV sits in host RAM. Each step fetches about 200 MB over PCIe 5 (≈4 ms), giving a ceiling around 120 tok/s. Weights stay in VRAM. |

**30-min kill test.**
1. Use 8 sequences × 256K (RULER plus long code); prefill takes about 12 min on PRO 6000.
2. Run 64 dense decode steps. Log `U_p` and the actual skipped mass at ε = 10⁻³.

- **KILL** if the mean fraction of pages read is > 20% (the bounds are too loose), or if any step's actual skipped mass exceeds ε (a bug).
- **PASS** if the fraction read is ≤ 8%.

**Prior art and dedup.** Quest uses per-dimension box bounds with no certificate. ANCHOR2 compresses KV; this idea selects pages and composes with ANCHOR2. 128B interleaved KV is a layout change, which is not this.

---

### OPUS-W1-10 · `INDUCTION-PIN` · Force-including pages that hold earlier occurrences of the current bigram, via a GPU hash table

**Hook.** Needle retrieval and identifier copying are performed by induction and retrieval heads. Their target is "the token right after a previous occurrence of my current context." That is a *literal string match*, so a hash table finds it in O(1). Score-based page selectors miss it when query-key alignment is diffuse. INDUCTION-PIN adds an orthogonal signal on top of any fixed-budget selector. Every transformer has induction heads, so this is universal.

**Math and data structure.**
```
GPU hash table: key = hash(x_{i−1}, x_i) → ring of the last 32 positions.  8 B per token (16 MB at 2M).
At step t: P = pages containing (i + 1) for each match i of (x_{t−1}, x_t), plus ±1 neighbor page.
If a bigram has > 64 occurrences, switch to the trigram key; give the rarest n-gram priority.
Final set = P ∪ top-(budget − |P|) by CERT-PAGE U_p or the Quest score.
Insert is O(1) per token during prefill and decode.
```

**Gain and cost.**
- Rescues multi-key NIAH, variable tracking and long-range code copies under tight budgets of 0.5 to 1% of pages.
- Cost: 16 MB per 2M tokens, plus a 2-probe lookup per step. This is identical across all GPUs.

**30-min kill test.**
1. Prefill 30 RULER samples (MK-2, MK-3, variable tracking) at 128K once, and reuse the cached KV for both arms (about 15 min).
2. Arm A: page budget 0.5%, top pages by Quest score. Arm B: arm A plus INDUCTION-PIN at the same total budget.

- **KILL** if the gain is < +5 points.
- **PASS** if arm B recovers ≥ 80% of the gap to dense attention.

**Prior art and dedup.** `JSON-DUAL-SAM16` and `DIFF-MIRROR` use suffix structures to *draft tokens*. Using a literal-match index to *select KV pages* is a different job and is not in the list.

---

## AXIS 6 · Universal Wildcard Moonshots

### OPUS-W1-11 · `FORK-AT-ENTROPY` · Branching only at high-entropy "forking tokens", made cheap by O(1) GDN state snapshots

**Hook.** In chain-of-thought reasoning, a small fraction of high-entropy tokens decides the outcome. Branching there is cheap in a hybrid model: forking a transformer means copy-on-write KV, but forking GDN means copying 31 MB of state. Batched rollouts share weight reads, and the winning branch's lookahead tokens are kept, not thrown away. This applies to any model, and hybrids pay the least.

**Math.**
```
Trigger: H_t > h* where h* = 98th-percentile entropy (fork rate f = 2%).
Branches: the top-3 tokens.  Copy GDN states (3 × 31 MB) and COW KV pages.
Lookahead L = 8 tokens per branch, batched (B = 3).
Score: s_b = −(1/L)·Σ H(p_{t+k}), i.e. lowest mean entropy (self-certainty).
Keep the argmax branch and its 8 tokens.
Wall cost: a branch step costs 1 + 0.41·(U₃/8 − 1) ≈ 1.51× (U₃ ≈ 18 unique experts across 3 rollouts).
Fraction of tokens in branch mode ≈ f·L = 16%  →  overhead ≈ 0.16 × 0.51 = 8% wall time.
```

**Gain and cost.**
- The target is +3 to 5 points pass@1 on hard math and code at ≈1.08× wall time.
- VRAM: 93 MB of state plus 24 tokens of KV per fork.
- `sm_120` and `sm_121`: the same ratio, since both are bandwidth-bound at batch 3.

**30-min kill test.**
1. Run MATH-500 level 5 (134 problems) with a 4K-token cap, batch 16 on PRO 6000, both arms, 2 seeds. That is about 1.1M tokens.

- **PASS** if the gain is ≥ +3 points with paired McNemar p < 0.1, and wall overhead ≤ 12%.
- **KILL** if the gain is ≤ +1 point.
- Treat this as a screen. Confirm a pass on AIME and LiveCodeBench afterward.

**Prior art and dedup.** Entropy-triggered decoding and DeepConf-style confidence filtering exist. The difference here is the hybrid cost model: O(1) state forks and kept lookahead. `NEON-20`/`OPUS-17` MTP trees are speculative decoding for speed, which is a different thing.

---

### OPUS-W1-12 · `DÉJÀ-EXPERT` · Memoizing expert outputs on hidden-state proximity for agentic and code workloads

**Hook.** Coding agents re-read the same files, logs and diffs over and over. In early layers, the hidden state of a repeated span is close to a function of (token, local context). When it nearly matches a recent input to the same expert, the expert output is reused without reading that expert's weights. This applies to every MoE, and the payoff is largest on agentic traces.

**Math.**
```
For layers l ≤ L_m (start with 12), per expert e: a ring of M = 4 pairs (x, y = E_e(x)).
Hit if ‖x − x_c‖ ≤ ε_l·‖x‖.   Error ≤ L̂_e·‖x − x_c‖, where L̂_e = P99.9 local Lipschitz
  from finite differences on calibration. This is calibrated, not certified.
ε_l is chosen per layer so that ΔKLD_net ≤ 0.002.
Lookup: 8 experts × 4 cached vectors = 32 dot products over 2048 dims → 128 KB read
  versus 9.4 MB of expert weights per layer.
Saving = Σ_l hit_l × (expert bytes in layer l).
```

**Gain and cost.**
- VRAM: 4 × 256 × 12 × 2 × 2048 × 2 B = **100 MB** (reduce M or L_m for 16 GiB cards).
- Decode bandwidth saving equals hit rate × expert share. Spark benefits most.
- Zero effect on non-repetitive text, which is safe.

**30-min kill test.**
1. Replay 20 real coding-agent transcripts (file reads, test logs, diffs) and record per-layer expert inputs.
2. Sweep ε_l per layer at the ΔKLD ≤ 0.002 budget. Report the hit rate per layer and the total expert-byte saving.

- **KILL** if the total saving is < 6%.
- **PASS** if it is ≥ 12%.

**Prior art and dedup.** ASTRA-24 Engram Receipt deduplicates at the host or request level. This is per-expert reuse inside one sequence, keyed on hidden-state distance. Expert-prefetch prediction only hides latency; it does not remove reads.

---

## Run order (fastest falsification first)

| Order | ID | Kill-test runtime | Main risk | Payoff if it passes |
|---|---|---|---|---|
| 1 | OPUS-W1-01 HOLLOW | ~10 min | η < 0.55 | 35B fits ≤ 12 GiB at 2.2 bpw-equivalent quality |
| 2 | OPUS-W1-02 NEURON-WATERFILL | ~15 min | low importance spread `s` | +0.3 to 0.8 bpw free |
| 3 | OPUS-W1-06 GUMBEL-A*-HEAD | ~10 min | loose bounds in 2048-D | 1.13× decode, exact |
| 4 | OPUS-W1-04 FENCE-BLEND | ~20 min | low baseline flip rate | n_10 tail cut |
| 5 | OPUS-W1-03 RICHARDSON-BITS | ~25 min | error is mostly random | KLD drop at about +10% latency |
| 6 | OPUS-W1-05 COLD-TILE | ~25 min | s_tile < 0.30 | 1.10 to 1.16× decode |
| 7 | OPUS-W1-08 RELAY-MASK | ~25 min | weak cross-layer correlation | 1.8× at 128K, 2.6× at 1M |
| 8 | OPUS-W1-09 CERT-PAGE | ~25 min | > 20% of pages read | 5.5× decode at 256K |
| 9 | OPUS-W1-10 INDUCTION-PIN | ~25 min | small gain | NIAH rescue under 0.5% budgets |
| 10 | OPUS-W1-07 FP4-SWEEP | ~25 min | KLD or NIAH miss | 1.5 to 1.7× prefill |
| 11 | OPUS-W1-12 DÉJÀ-EXPERT | ~20 min | low hit rate | 6 to 15% agentic decode |
| 12 | OPUS-W1-11 FORK-AT-ENTROPY | ~30 min | statistical power | +3 to 5 points reasoning |

**Composition notes.**
- 01, 02 and 05 can stack on the same expert weights. All three use the exact neuron or subspace gauge, so they must be applied in a fixed order: basis first, then water-filling permutation, then cold-tile sort within each rate class.
- 06 and 09 share the same PCA-box-plus-residual-ball bound code.
- 09 and 10 are designed to run together.