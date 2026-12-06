# Opus 5.5 Frontier Invention Dossier (OPUS-01..OPUS-25)

## 0. Shared Ground Rules for This Dossier

**Metrics used in every kill test**
- `eta_0 = 0.023`: the hardware KLD noise floor (BF16 vs BF16 across runs). Excess KLD is `KL - eta_0`.
- `STT`: Same-Top-Token rate vs BF16 on the same prefix.
- `n_10`: items BF16 answered correctly that the quantized model answers wrongly. `n_01` is the reverse. The McNemar statistic is `(n_10 - n_01)^2 / (n_10 + n_01)`. **Every quality idea must reduce `n_10` without raising `n_01`.** Net accuracy is not a pass criterion, because the Bench Lab and `arXiv:2611.15671` results show net accuracy hides churn.
- Reference logits: BF16 `Qwen4-35B-A3B` fits on the 96 GiB RTX PRO 6000 (about 70 GB of weights). Cache BF16 top-64 logits plus logsumexp once for a fixed eval pack: 512 sequences x 2k tokens (KLD/STT), 1,500 held-out MCQ items (MMLU-Pro + GPQA + ARC-C mix, for `n_10`), and 8 documents x 32k tokens (long-horizon drift).

**Byte model I use for costs (replace with measured numbers)**
- Routed active per token: `8 x 3 x 2048 x 512 x 40 = 1.007B` params. At 2.5 bpw that is about **315 MB/token**.
- Shared expert: `3 x 2048 x 512 x 40 = 126M` params. At 4 bpw that is about **63 MB/token**.
- Non-expert matmuls (GDN/QSA projections, HC, routers): assumed about 1.35B params. At 4 bpw that is about **675 MB/token**.
- `lm_head`: assumed `V ≈ 248k`, so `508M` params. At 4 bpw that is about **254 MB/token**.
- Total is about **1.31 GB/token**. Batch-1 roofline: **sm_120 ≈ 1,370 tok/s** (1,792 GB/s), **sm_121 ≈ 208 tok/s** (273 GB/s).
- One non-obvious consequence follows: **dense and `lm_head` bytes, not expert bytes, dominate decode traffic at these bpw.** Several speed ideas below target that.

**24 GiB VRAM budget baseline**
- Routed experts at 2.5 bpw take 10.06 GB. Dense at 4 bpw takes about 1.4 GB. The BF16 embedding table takes about 1.0 GB. QSA KV at 128k context takes 2.6 GB (`10 layers x 2 KV x 256 x 2 x 2 B = 20 KB/token`). GDN state is about 30 MB. Workspace is about 1.5 GB.
- The total is about **15.5 GiB, leaving about 8.5 GiB of headroom** for the inventions below.

---

# Part A: Zero-Drift and Anti-Intelligence-Loss Inventions (OPUS-01..OPUS-15)

## OPUS-01 · MARGINLOCK: Margin-Certified Trellis Quantization

**Insight.** KLD averages over the whole vocabulary and every position. A flip (`n_10`) only happens where the BF16 top-1 margin is small and the quantization error projects onto the one direction that separates the winner from the runner-up. QTIP's Viterbi search minimizes input-weighted weight distortion and does not care whether the error lands on that decision direction. Nobody has quantized against a *margin certificate*: a bound that proves no flip can occur at a calibration position.

**Math.**
- At each calibration position `t`, the BF16 logits are `z_t`, the winner is `y_t`, the runner-up is `r_t`, and the margin is `m_t = z_t[y_t] - z_t[r_t]`.
- The decision direction is `u_t = W_U[y_t] - W_U[r_t]`. The margin error is `δm_t ≈ Σ_l g_{l,t}^T ΔW_l x_{l,t}`, where `g_{l,t} = J_{l,t}^T u_t` (the backprop of the scalar margin to layer `l`'s output).
- Certificate: `Σ_l ‖g_{l,t}‖·‖ΔW_l x_{l,t}‖ < m_t` implies no flip at `t`.
- Objective per layer: `min_{Ŵ} tr(ΔW^T D ΔW H) + Σ_t w_t [(|g_t^T ΔW x_t| - c·m_t)_+]^2`, with `w_t = exp(-m_t/τ)` and `D = diag(Σ_t w_t g_{t}^{⊙2})` (output-row weights).
- Compute `D` without per-token backprops using Hutchinson: draw random signs `ε_t` and backprop `Σ_t ε_t √w_t m_t` for 32 probes. Then `E[g_i^2] = Σ_t w_t g_{t,i}^2`.
- QTIP absorbs `D` as per-row scaling (quantize `D^{1/2}W` and unscale into the existing row scale, which costs nothing). The hinge term drives a final pass that re-runs Viterbi on the 5% of row-groups with the largest certificate violations.

**Why it kills `n_10`.** It spends distortion budget only where answers can actually change. Confident positions, which dominate KLD but never flip, stop eating precision.

**Cost.** VRAM: 0. Bandwidth: 0. It is calibration-only, about 1 extra hour of BF16 backprop on sm_120. sm_120 and sm_121 run the identical artifact.

**1-hour kill test.** Requantize MoE experts in layers 30–39 at 2.25 bpw with and without MARGINLOCK, and leave everything else equal. **Kill if** STT gains less than +1.0 pp, or if the certified-safe fraction of positions with `m_t < 1 nat` does not rise by at least 20 points.

---

## OPUS-02 · SPONGE: Shared-Expert Error Absorption

**Insight.** The shared expert runs on every token. The routed experts' quantization errors have a nonzero *conditional mean*, a smooth function of `x`, which is exactly what produces consistent, reproducible drift instead of noise. Quantize the routed experts first, then refit the always-on shared expert so it cancels the systematic part of the routed error before you quantize the shared expert itself. This is error feedback into an always-on module. It is not a low-rank adapter, because it adds no new parameters.

**Math.**
- Routed residual: `r(x) = Σ_{i∈TopK(x)} g_i(x)[E_i(x) - Ê_i(x)]`.
- The shared expert is `S(x) = W_d a(x)`, with `a(x) = σ(W_g x) ⊙ (W_u x) ∈ R^512`.
- Refit: `W_d' = argmin E‖W_d a + r - W a‖^2 = W_d + R A^T (A A^T + μI)^{-1}`, with `R = [r(x_t)]`, `A = [a(x_t)]`.
- Then quantize `W_d'` with QTIP. Optionally take one joint Gauss-Newton step on `W_u, W_g`.
- Absorbable fraction: `ρ_l = ‖P_A R‖_F^2 / ‖R‖_F^2`.

**Why it kills `n_10`.** Systematic error adds coherently across 40 layers, while zero-mean error adds as `√40`. SPONGE removes the coherent component.

**Cost.** VRAM: 0. Bandwidth: 0. Calibration needs one pass that accumulates a 2048x512 and a 512x512 matrix per layer.

**1-hour kill test.** Measure `ρ_l` on 64k tokens for all 40 layers (about 20 minutes). **Kill immediately if** the mean `ρ_l < 3%`. Otherwise apply SPONGE to all layers and **kill if** excess KLD drops less than 10% at matched bpw.

---

## OPUS-03 · RNES: Router-Nullspace Error Steering

**Insight.** A routing flip is a discrete catastrophe, because one swapped expert injects an entirely different function. Keeping the router weights exact does not help when the *input* to the router has already been corrupted by upstream quantization. The top-k decision is sensitive only along the direction separating the boundary experts, `w_(8) - w_(9)`. Steer upstream quantization error into the orthogonal complement of that small subspace.

**Math.**
- Router sensitivity metric for the routers of the next `K=4` layers, transported through HC mixing `T_{l→j}`:
  `M_R = Σ_t Σ_j T^T (w^j_{(8),t} - w^j_{(9),t})(…)^T T / max(gap_{j,t}, γ)^2`.
- Take the top `r=64` eigenpairs: `M = I + U Σ U^T`.
- Writer layers quantize the pre-whitened target `M^{1/2} W_out`. At runtime, apply `M^{-1/2} = I + U((I+Σ)^{-1/2} - I)U^T` after the writer.
- This is a fixed rank-64 output-space transform, not a learned residual on the weights. Quantization error becomes `M^{-1/2}ε`, which is shrunk by `(1+σ_i)^{-1/2}` along router-critical directions.

**Why it kills `n_10`.** It cuts expert-set churn at its source without spending bits on the router.

**Cost.** VRAM: `2 x 2048 x 64 x 2 B = 0.5 MB` per writer, about 40 MB total. Bandwidth: +40 MB/token (+3%). sm_120 hides it in the writer epilogue. sm_121 pays it at full price, so restrict RNES to the 20 writers with the highest `M_R` trace (+20 MB).

**1-hour kill test.** Compute the top-8 expert-set Jaccard vs BF16 over 64k tokens. **Kill if** RNES fails to cut mean expert-set disagreement by at least 25% at equal total bytes, counting the transform's own bytes against its bpw.

---

## OPUS-04 · GAUGEFIX: Gauge-Fixed Hyper-Connections

**Insight.** With `hc_count=4`, the stream space has an exact gauge symmetry. Any invertible 4x4 `T_l` per depth leaves the function unchanged if you transform the mixing, write, and read parameters together. The PR #33685 cliff shows `hc_*` parameters are fragile. They are fragile partly because of an arbitrary gauge with wildly unequal stream scales, which is bad for both 4-bit HC parameters and BF16 stream accumulation. Choose the gauge that makes HC quantization-friendly. This costs zero bits and changes nothing at full precision.

**Math.**
- Streams: `H_{l+1} = A_l H_l + b_l o_l^T`, `o_l = F_l(a_l^T H_l)`.
- Gauge: `H̃_l = T_l H_l`, `Ã_l = T_{l+1} A_l T_l^{-1}`, `b̃_l = T_{l+1} b_l`, `ã_l = T_l^{-T} a_l`, readout `β̃ = T_L^{-T} β`. The dynamic low-rank generator's output head transforms linearly the same way.
- Choose `{T_l}` by minimizing `Σ_l [κ(Ã_l) + λ·range(Ã_l, b̃_l, ã_l)/scale + μ·Var_k(log‖H̃_{l,k}‖)]` with L-BFGS over 40 x 16 parameters, initialized at `T=I`.

**Why it kills `n_10`.** Equalized stream magnitudes stop small streams from being swamped in BF16 accumulation. Well-conditioned `Ã` makes 4-bit `hc_*` behave close to 8-bit.

**Cost.** VRAM: 0. Bandwidth: 0. Runtime: 0. sm_120 and sm_121 are identical.

**1-hour kill test.** Quantize all `hc_*` to 4 bit, with the rest of the model in BF16, with and without GAUGEFIX. First verify the BF16 function is preserved (KLD vs original < 1e-4). **Kill if** the hc-only quantization KLD drops less than 30%.

---

## OPUS-05 · STATIONARY: Moment-Matched Gated DeltaNet Projections

**Insight.** Shin's roughly 1-nat drift comes from coherent accumulation. In the delta rule, zero-mean projection errors average out over thousands of steps, but a *biased* cross-moment `E[v kᵀ]` accumulates linearly into the state. Leave the state precision alone (Grok covered that) and make the quantized `W_k, W_v, W_q` preserve the second moments that govern the stationary state.

**Math.**
- Recurrence: `S_t = α_t S_{t-1}(I - β_t k_t k_tᵀ) + β_t v_t k_tᵀ`. Under stationarity, `E[S] ≈ f(C_vk, C_kk, ᾱ, β̄)`, with `C_vk = E[v kᵀ]` and `C_kk = E[k kᵀ]` on L2-normalized keys.
- After QTIP, fit the existing per-row scales `D_k, D_v, D_q` (zero extra storage):
  `min ‖D_v Ĉ_vk D_k - C_vk‖_F^2 + ‖D_k Ĉ_kk D_k - C_kk‖_F^2 + ‖D_q Ĉ_qk D_k - C_qk‖_F^2 + λ‖μ̂_k - μ_k‖^2`.
- Solve with alternating least squares on the diagonals. Moments are computed after the L2 normalization and the short conv.

**Why it kills `n_10`.** Long-context answers flip because the memory systematically misremembers. Matching the stationary statistics removes the bias that grows with context length.

**Cost.** VRAM: 0. Bandwidth: 0. Calibration needs per-head `d_k x d_k` and `d_v x d_k` accumulators.

**1-hour kill test.** Use 8 documents x 32k tokens from PG-19 and code. **Kill if** excess KL in the window 16k–32k does not drop by at least 30% vs the matched-bpw baseline at identical state precision, or if the 0–2k window KL rises by more than 2%.

---

## OPUS-06 · FLIPMINE: Adversarial Flip-Boundary Calibration

**Insight.** Calibration corpora are natural text, and flips live in rare decision states that natural text seldom visits. Mine contexts that *maximize* BF16-vs-quant divergence with GCG-style discrete search, and feed them back as calibration. This is active learning of the flip boundary.

**Math.**
- `max_x D(x) = KL(p(·|x; W) ‖ p(·|x; Ŵ))` at the final position.
- GCG loop: candidate swaps come from `-∇_{e_i} D` over the top-256 tokens per slot, evaluated in batches of 512, with a fluency penalty `+ν·NLL_BF16(x)` so mined contexts stay on-manifold.
- Calibration objective (any quantizer): `L = E_nat[obj] + ρ·E_adv[obj]`, with `ρ` capped so mined data is at most 20% of the set. Run two rounds, re-mining against the round-1 model.

**Why it kills `n_10`.** It directly enlarges calibration coverage of the states where answers flip, instead of hoping natural text contains them.

**Cost.** VRAM: 0 at runtime. Offline, BF16 (70 GB) plus the quantized model (about 13 GB) fit together on the 96 GiB sm_120. Mining is not feasible on sm_121.

**1-hour kill test.** Mine 2k contexts (40 minutes), then requantize the experts of layers 24–31 with the augmented calibration. **Kill if** `n_10` on the held-out 1,500 MCQ items (zero overlap with mined text, enforced by 13-gram dedup) drops less than 15%, or if `n_01` rises.

---

## OPUS-07 · GENOME: Re-Basined Cross-Expert Delta Coding

**Insight.** 256 experts are 256 functions up to a hidden-neuron permutation. After git-re-basin alignment (Hungarian matching of each expert's 512 neurons to a family template, applied consistently to gate, up, and down), experts in the same family are close. Store a 4-bit family centroid plus a 2-bit per-expert delta. The delta has a fraction of the energy, so 2 bits on the delta behave like roughly 3 bits on the raw weights.

**Math.**
- Align: `π_i = Hungarian(-[W_g^i; W_u^i; W_d^{iT}] · C_f^T)`. Cluster with k-means over aligned flattened experts, `F` families per layer.
- Store `C_f` at 4 bpw and `Δ_i = W_i^{π_i} - C_f` at `b_Δ`.
- Error energy: `ε^2 ≈ c·‖C_f‖^2 2^{-8} + c·‖Δ_i‖^2 2^{-2b_Δ}`. With `ρ = ‖Δ‖^2/‖W‖^2 = 0.3` and `b_Δ = 2`, this matches roughly 2.9-bit direct coding.
- Runtime: `y = C_f x + Δ_i x`, where `C_f x` is computed once per family hit and shared by all selected experts in that family.

**Why it kills `n_10`.** It is more effective precision per stored byte, so routed experts drop below 2.5 bpw of storage while behaving like about 3 bpw.

**Cost.** VRAM with `F=8` per layer: centroids at 4 bpw take `8 x 1.57 MB x 40 = 503 MB`. Deltas at 2 bpw take 8.05 GB. The total is 8.55 GB vs 10.06 GB, saving 1.5 GB at better quality. Bandwidth at batch 1: about 5 families hit per token adds `5 x 1.57 MB x 40 ≈ 315 MB/token` minus `0.5 bpw x 1.007B = 63 MB` saved, a net +252 MB/token (+19%). **sm_120 batched serving (batch ≥ 8) amortizes centroids and wins. sm_121 batch-1 loses about 16% tok/s.** Ship it only as a quality-per-VRAM option or a batched build.

**1-hour kill test.** Align and cluster layer 20 (about 10 minutes on GPU). **Kill if** `ρ > 0.55` after alignment. Otherwise build layers 16–23 and **kill if** excess KLD is not at least 15% below direct 2.5 bpw QTIP at equal stored bytes.

---

## OPUS-08 · ESCALATE: Margin-Triggered Precision Escalation via Nested Bit-Planes

**Insight.** Flips concentrate where the quantized margin is small. Run a cheap 2-bit base forward pass. If the on-device margin falls below a calibrated threshold, re-run the tail of the network with a stored enhancement plane, and commit that token instead. Low-margin tokens are roughly 10% of positions but carry nearly all of `n_10`. This makes precision a per-token, decision-driven variable.

**Math.**
- Nested layout: `W ≈ s(Q_b + 2^{-2} R)`, where `Q_b` is the 2-bit trellis base and `R` is a 2-bit trellis on the residual `W/s - Q_b`.
- Predicate: `e_t = [ẑ_(1) - ẑ_(2) < τ]`. Model: `P(flip | m) ≈ Φ(-m/σ_q)`, with `σ_q` the measured std of the margin error. Choosing `τ = 3σ_q` covers more than 99.8% of flips under a Gaussian model.
- On `e_t = 1`, restore the snapshot `H_{20}` (4x2048), restore the double-buffered GDN states for layers 20–39, and re-run layers 20–39 plus `lm_head` with `Q_b + R` on the active experts. QSA KV for the token is overwritten.
- Expected cost: `C = C_base + P(e)·(0.5·C_base + B_R)`.

**Why it kills `n_10`.** It buys about 4-bit behaviour exactly on the tokens that can flip, at about 2.6-bit average cost.

**Cost.** VRAM: `R` for layers 20–39 experts takes `16.1B x 2/8 = 4.0 GB`, plus 15 MB of state double buffers. This fits the 8.5 GiB headroom. Bandwidth: escalation adds about 655 MB plus about 80 MB of `R` reads, so at `P(e) = 10%` the average cost is +73 MB/token (+5.6%). The predicate is evaluated **device-side through a CUDA graph conditional node (OPUS-25)**, so there is no host round trip and no relation to the killed sync-stall experiments. sm_121 pays the 5.6% in bytes. sm_120 pays less because the re-run tail overlaps the next step's early layers.

**1-hour kill test.** Offline simulation: run the eval pack under base-only and base+R, then emulate the escalation policy over a `τ` grid. **Kill if** escalation recovers less than 60% of base's excess `n_10` at `P(e) ≤ 12%`.

---

## OPUS-09 · WIENER: Final-State Norm Governor and Wiener Denoiser

**Insight.** The architecture has **no `output_norm`**. The logits are a direct linear readout of the HC streams, so quantization noise that inflates `‖r‖` (since `E‖r̂‖^2 = ‖r‖^2 + tr Σ_noise`) silently changes the softmax temperature. That raises KLD even when argmax survives, and noise aligned with a runner-up token causes near-tie flips. Signal in `r` lives in a low-dimensional subspace while the noise is close to isotropic, so a fixed Wiener filter on the final state removes most of the noise energy outside the signal subspace.

**Math.**
- `r̃ = μ + P_K(r̂ - μ) + c·(I - P_K)(r̂ - μ)`, where `P_K = U_K U_Kᵀ` holds the top-K principal directions of BF16 `r` (K=512) and `c = σ_s^2/(σ_s^2 + σ_n^2)` is fitted per tail band.
- Norm governor: `r̃ ← r̃ · exp(θᵀφ)`, with `φ = [log‖r̂‖, log‖H_{L,k}‖_{k=1..4}, 1]` (6 parameters). Fit `θ` by least squares on `log(‖r‖/‖r̃‖)`.

**Why it kills `n_10`.** It restores calibrated confidence and strips off-manifold noise just before the decision.

**Cost.** VRAM: `U_K` in FP16 takes 2 MB. Bandwidth: +2 MB/token. Compute is negligible on both sm_120 and sm_121.

**1-hour kill test.** Fit on 256k tokens (5 minutes), evaluate on the held-out 512 x 2k. **Kill if** KLD drops less than 8% at 2.5 bpw, or if STT does not improve.

---

## OPUS-10 · DARKSPACE: Downstream-Blind Subspace Noise Shaping

**Insight.** Each sublayer writes into the residual streams, but all downstream readers (the input projections of layers `l+1..L` plus the readout) are blind to some directions: massive-activation dims, dead dims, directions crushed by RMSNorm gains. This is sigma-delta noise shaping in depth. Push each writer's quantization error into the "dark" subspace that nothing downstream reads, using two-sided (Kronecker) shaping at zero runtime cost.

**Math.**
- Downstream visibility: `V_l = Σ_{j>l} T_{l→j}ᵀ (diag(γ_j) W_in^{j})ᵀ (diag(γ_j) W_in^{j}) T_{l→j} + β β^T`, where `γ_j` are the norm gains.
- Writer objective: `min tr(ΔWᵀ V_l ΔW H_l)`, solved by alternating LDL feedback, rows with `V_l` and columns with `H_l`, for 2 rounds. The trellis runs inside the column pass with row error feedback.
- Unlike OPUS-03, no runtime transform is needed. The shaping lives entirely in which codewords get picked.

**Why it kills `n_10`.** The error still exists, but nothing downstream can see it.

**Cost.** VRAM: 0. Bandwidth: 0. Calibration is about 2x QTIP time.

**1-hour kill test.** Compute the eigenspectrum of `V_l` for 8 layers. **Kill if** the bottom 10% of dimensions hold more than 2% of the trace (no dark subspace exists). Otherwise shape the writers of layers 8–15 and **kill if** excess KLD drops less than 10%.

---

## OPUS-11 · DRIFTGRAM: Hashed N-Gram Drift-Correction Table

**Insight.** Quantization error is a *deterministic* function of the context, and contexts with the same local n-grams produce correlated drift. The model already has Engram/PLE hashed n-gram infrastructure. Add a tiny second table, keyed by hashed suffix n-grams, that stores a learned correction to the final hidden state, trained to cancel BF16-vs-quant divergence. The model's own architectural trick becomes the drift corrector.

**Math.**
- `c_t = Σ_{n∈{2,3,4}} T_n[hash_n(x_{t-n+1..t})] ∈ R^{32}`, with `Δr_t = V c_t` and `V ∈ R^{2048x32}`.
- Train `T_n, V` with `min E_t KL(p_BF16,t ‖ softmax(W_U(r̂_t + V c_t)))` using cached BF16 top-64 logits plus logsumexp, with L2 regularization on `T`.

**Why it kills `n_10`.** It memorizes and cancels the systematic, context-reproducible part of the drift. That is exactly the part that makes the same question fail the same way every time.

**Cost.** VRAM: 3 tables x 2^20 x 32 x FP8 = 96 MB, plus `V` at 128 KB. It lives in VRAM, not in host RAM. Bandwidth: 3 x 32 B gathers per token. sm_120 and sm_121 are both negligible.

**1-hour kill test.** Generate BF16 targets for 30M tokens (about 30 minutes on sm_120), use `2^18` buckets, and train for 15 minutes. **Kill if** held-out KLD drops less than 5% or STT gains less than 0.5 pp. Also check the reverse direction: the eval must contain zero training documents.

---

## OPUS-12 · DECAYCLAMP: Noise-Optimal Forgetting for Quantized GDN

**Insight.** Under noisy writes, the Bayes-optimal recurrent memory forgets slightly faster than the noiseless one, because accumulated error variance scales like `σ^2/(1-α^2)`. Retune each GDN layer's effective decay horizon for the quantized model. This trades a hair of recall for a large cut in accumulated drift, and the trade is decided by measurement.

**Math.**
- `log α_t ← (1 + δ_l)·log α_t`, which equals scaling the `softplus·Δ` term. Optionally `β_t ← β_t·(1 - ε_l)`.
- Accumulated error: `Var[E_∞] ≈ σ_q^2 Σ_k α^{2k(1+δ)} = σ_q^2 / (1 - α^{2(1+δ)})`.
- Choose `δ_l ∈ {0, 0.02, 0.05, 0.1}` per layer by coordinate descent on `KL_{16k..32k}` subject to `KL_{0..2k}` rising at most 1% and passkey accuracy at 32k unchanged.

**Why it kills `n_10`.** Long-context answers stop degrading from memory noise.

**Cost.** VRAM: 0. Bandwidth: 0. It is 30 scalars on both sm_120 and sm_121.

**1-hour kill test.** Grid over 30 layers in 3 coordinate sweeps on 4 documents x 32k plus a 32k passkey set. **Kill if** long-window excess KL drops less than 20% under the constraints.

---

## OPUS-13 · RERANK: Exact-Rerank LM Head

**Insight.** Quantizing `lm_head` creates rank swaps among near-tie tokens, which is the purest form of flip. With a well-calibrated quantized head, the BF16 winner is essentially always inside the quantized top-64. Score everything with a cheap low-bit head, then recompute the top-64 rows exactly in BF16. If embeddings are tied, the BF16 rows already exist in VRAM for the input embedding lookup, so the cost is near zero.

**Math.**
- `ẑ = Ŵ_U r` (2.5 bpw). `C = TopK_64(ẑ) ∪ {j : ẑ_j > ẑ_(1) - Δ}`.
- `z_j = W_U^{BF16}[j]·r` for `j ∈ C`.
- Sampling uses `p_j ∝ exp(z_j)` on `C` and `exp(ẑ_j + b)` off `C`, where `b` is a calibrated bias correction for the head's systematic offset.

**Why it kills `n_10`.** Given the same final hidden state, the top-1 decision is provably the BF16 head's decision whenever the true winner lies inside `C`, which you verify at less than 1e-5 miss rate.

**Cost.** VRAM: 0 if tied. If untied, BF16 rows take about 1.0 GB, which still fits the headroom. Bandwidth: the head drops from 4 to 2.5 bpw, saving 95 MB, and the rerank adds 64 x 4 KB = 256 KB. **The net is about -95 MB/token, so this is also a speedup (sm_121 +7%).**

**1-hour kill test.** On 1M positions, measure `P(BF16 argmax ∉ C)`. **Kill if** it exceeds 1e-4. Then check `n_10` against the 4-bit head: rerank at 2.5 bpw must be no worse.

---

## OPUS-14 · HEDGE-9: Bayesian Boundary-Expert Hedging

**Insight.** When the quantized router's 8th and 9th scores are closer than the router-logit noise, the model cannot know which expert BF16 would pick. Committing hard to one guess is the worst choice in MSE terms. The MMSE estimate of the BF16 output, given the noisy observation, blends both experts by the posterior probability. Apply this only at statistical ties.

**Math.**
- Per-expert router noise is `σ_i^2 = Var(ŝ_i - s_i)` from calibration. The gap is `Δ = ŝ_(8) - ŝ_(9)`, with `σ_Δ = √(σ_(8)^2 + σ_(9)^2)`, and `p = Φ(Δ/σ_Δ)`.
- If `p < 0.9`: `y = Σ_{i≤7} g_i E_i + ĝ_8 [p E_(8) + (1-p) E_(9)]`, using the gate normalization BF16 would use under each hypothesis.
- This is `E[y_BF16 | ŝ]` under the Gaussian noise model, which minimizes `E‖y - y_BF16‖^2`.

**Why it kills `n_10`.** It converts discrete routing catastrophes into bounded, smooth errors exactly where they would occur.

**Cost.** VRAM: 256 FP16 scalars per layer. Bandwidth: if 15% of (token, layer) pairs hedge, the cost is +15% x 1/8 of routed bytes, about +6 MB/token (+0.5%). sm_120 and sm_121 both see it as negligible.

**1-hour kill test.** Log tie rates and evaluate on the 512 x 2k pack. **Kill if** KLD drops less than 5% or the hedge rate exceeds 30% (meaning router noise is too large and the router should be fixed instead).

---

## OPUS-15 · FLIPAUCTION: Expected-Flip Bit Allocation

**Insight.** Bit allocators optimize KLD or Hessian proxies. The deliverable is fewer flipped answers, and flips are a tail event on the margin. Measure each module's contribution to *margin variance* by noise injection, then run a knapsack auction that minimizes the expected number of flips. Modules that hurt KLD only on confident positions get de-prioritized automatically.

**Math.**
- `F(b) = Σ_t Φ(-m_t / σ_t(b))`, with `σ_t^2(b) = Σ_m σ_{t,m}^2 · 2^{-2(b_m - b_0)}`.
- Measure `σ_{t,m}^2` by adding Gaussian noise with QTIP's empirical error spectrum to module `m` (antithetic pair `±ξ`, 2 forward passes): `σ_{t,m}^2 = ((m_t^+ - m_t^-)/2)^2`.
- Allocate greedily on `-∂F/∂b_m / size_m` over `b ∈ {2, 2.25, 2.5, 3, 4, 5}` subject to the 24 GiB budget. Modules are per layer x matrix type, with experts grouped into 8 buckets per layer by measured `σ` (not by frequency).

**Why it kills `n_10`.** It optimizes the quantity that defines `n_10`, not a surrogate that dilutes it.

**Cost.** VRAM: whatever budget you pick. Bandwidth: 0 extra beyond the allocation. Profiling is about 17 minutes on sm_120 (about 320 batched passes of 64k tokens).

**1-hour kill test.** Build the FLIPAUCTION allocation and a KLD-Hessian allocation at identical bytes. **Kill if** `n_10` is not at least 10% lower than the KLD allocation on the held-out MCQ set.

---

# Part B: Radical TensorFold Speed and Blackwell Co-Design (OPUS-16..OPUS-25)

## OPUS-16 · FP8LATTICE: Exactly-Transcodable Trellis Codebook

**Insight.** QTIP's computed codebook produces arbitrary reals, so tensor-core prefill must either decode to BF16 (half the FP8 rate) or transcode to FP8/FP4 with extra error, which is drift. Constrain the trellis codebook so every reconstruction value, before the row scale, is **exactly representable in E4M3**. The trellis search then optimizes over FP8 lattice points, and decoding into FP8 MMA tiles becomes bit-exact. You get FP8 tensor-core prefill with zero added drift.

**Math.**
- Codebook `𝒞 = snap_E4M3(c(s))` for each 16-bit trellis state `s`. Viterbi runs over `𝒞` directly, so the quantized model *is* the FP8-snapped model.
- Prefill GEMM: `Y = diag(s_row)·(X_h · Q_E4M3ᵀ)`, where `X_h = Hadamard(X)` is quantized to E4M3 per 32 elements with a UE8M0 block scale (`mma.sync … kind::f8f6f4` on sm_120), and the row scale is applied in the epilogue.
- To keep activations exact enough, activation quantization error is measured separately. If it is not near-lossless for a layer, that layer falls back to BF16 activations with FP8-to-BF16 exact upcast weights, which still saves the trellis decode cost.

**Why it beats the roofline.** Prefill is compute-bound, and trellis decode plus BF16 MMA wastes tensor-core rate. Exact FP8 tiles roughly double usable prefill MMA throughput.

**Cost.** VRAM: 0. Snapping the codebook costs a measured, small amount of distortion. sm_120: expected 1.6–1.9x expert prefill GEMM. sm_121: same ratio on its smaller compute; decode is unaffected on both.

**1-hour kill test.** Requantize layers 0–3 with the snapped codebook. **Kill if** KLD vs the standard codebook rises more than 1%. Microbench the expert GEMM at `M=512`; **kill if** the speedup is under 1.4x.

---

## OPUS-17 · BYTEWISE: Byte-Aware MTP Draft Trees

**Insight.** Draft-tree builders maximize expected accepted tokens. On MoE, the verification cost is not the node count but the *union of experts* the tree touches, per layer. Two candidate branches with equal acceptance probability can differ 2x in bytes. Build the tree to maximize accepted tokens per byte. Routing is never altered, which makes this fundamentally different from the killed expert-gravity line.

**Math.**
- `max_U E[acc(U)] / (B_dense + Σ_l |∪_{u∈U} Ê_l(u)| · B_exp)`.
- `Ê_l(u)` is predicted from the MTP layer's own router output for draft token `u` through a learned co-activation map `C_l ∈ R^{256x256}`: `P(expert j at layer l | MTP expert i)`. Take the top-12 predicted per layer.
- Greedy tree growth uses marginal utility `ΔE[acc]/ΔBytes`, where `ΔBytes` counts only experts new to the union.

**Why it beats the roofline.** On bandwidth-starved sm_121, every avoided expert byte is throughput. Verification stays exact, so output is lossless.

**Cost.** VRAM: `C_l` in FP16 takes `40 x 128 KB = 5 MB`. sm_121: expected +15–25% tok/s over a probability-only tree. sm_120: +5–10% at batch 1.

**1-hour kill test.** Replay 2k prompts with logged true routing and acceptance, and simulate both tree policies offline. **Kill if** accepted tokens per GB improve less than 15%.

---

## OPUS-18 · ZEROCOPY-ENGRAM: Side-Warp Host Engram Fetch

**Insight.** Engram keys depend only on token ids, which are known before the forward pass starts, and for draft trees they are known when the tree is built. So the 41 GB host-resident table never needs a blocking copy. Dedicate a side warp group inside the layer-0/1 kernels to read the needed rows straight from mapped pinned host memory into a VRAM ring buffer, overlapped with layers 0–1. There is no `cudaMemcpy`, no host thread on the critical path, and no stream synchronization.

**Math.**
- Fetch deadline: `t_fetch = R·b_row / BW_PCIe ≤ t_{L0} + t_{L1}`, where `R` is the number of rows per token over all tree nodes.
- With an assumed 64 KB per token and PCIe 4.0 x16 at about 25 GB/s (3090), `t_fetch ≈ 2.6 µs`, well under the layer-0/1 time.
- Hash rows for all tree nodes are deduplicated before issue.

**Why it beats the roofline.** It moves 41 GB off the 24 GiB GPU with zero stall, which keeps the 3090-class target honest.

**Cost.** VRAM: an 8 MB ring buffer. PCIe: about 1.6 GB/s at 25 tok/s-equivalent load, far below the link. sm_120 over PCIe 5.0 has 2x headroom. sm_121 uses unified LPDDR5X, so the fetch is a plain load costing about 0.005% of per-token bytes.

**1-hour kill test.** Run end-to-end tok/s with Engram host-resident via side-warp versus VRAM-resident on the 6000. **Kill if** the gap exceeds 3%.

---

## OPUS-19 · GREENSPLIT: SM-Partitioned Decode and Prefill Under the 300 W Cap

**Insight.** Batch-1 decode saturates 1,792 GB/s long before it uses 188 SMs, yet a monolithic scheduler gives decode all SMs and lets chunked prefill fight it for clocks under the 300 W cap. Use CUDA green contexts to give decode the smallest SM partition that still saturates bandwidth, and give the rest to prefill. Decode on fewer SMs draws less power, which raises the sustained clock prefill sees under the same cap. This is not the killed 8192-row prompt approach; prefill chunk sizes are unchanged.

**Math.**
- `N_d* = min N : BW_decode(N) ≥ 0.95·BW_peak`.
- Prefill throughput under the cap is `≈ k·(188 - N_d*)·f(P_cap - P_decode(N_d*))`.
- Sweep `N_d ∈ {32, 48, 64, 96, 128}` and choose the value that maximizes `tok/s_decode × tok/s_prefill` subject to a decode p99 latency SLO.

**Why it beats the roofline.** It recovers the compute that decode wastes and the watts it burns while idling SMs.

**Cost.** VRAM: 0. sm_120: expected +25–40% aggregate server throughput under mixed load. sm_121 (fewer SMs, bandwidth-bound everywhere) gains little, so ship it disabled there.

**1-hour kill test.** Run a mixed workload (4 decode streams plus continuous 2k-token prefills) at 300 W. **Kill if** aggregate throughput gains less than 15% at equal decode p99 latency.

---

## OPUS-20 · BLOCKFOLD: Persistent Megakernel per 3xGDN+1xQSA Group

**Insight.** At the byte-model roofline (about 0.73 ms/token on sm_120), decode is dominated by roughly 480 small kernels per token and their gaps, not by bandwidth. The model is a perfectly regular stack of ten identical `[GDN, GDN, GDN, QSA]` groups. Fuse each group, including MoE, HC mixing, and the router, into one persistent kernel with grid barriers and a device-side expert work queue. SMs that finish early prefetch the next layer's weights into their own shared memory. That is SM-local prefetch, not L2 pinning.

**Math.**
- Per-group latency: `T_group = max(B_group/BW, Σ_ops t_op) + n_barrier·t_barrier`, replacing `Σ_ops (t_op + t_gap)`.
- Expert dispatch: after the router, push `(expert, row_tile)` items into a global queue that all SMs pull from with an atomic counter. HC streams (4x2048 FP32 = 32 KB) stay L2-resident by natural reuse.

**Why it beats the roofline.** It removes the launch-gap floor so decode can actually approach the bandwidth roofline.

**Cost.** VRAM: 0. sm_120: expected 1.5–2x batch-1 tok/s if gaps are currently about 40% of step time. sm_121: +15–30%, because it is closer to bandwidth-bound already.

**1-hour kill test.** Measure the current step-time breakdown with Nsight. **Kill immediately if** gaps plus launch overhead are under 15% of step time. Otherwise prototype one group with dense (non-MoE) matmuls and **kill if** group latency improves less than 25%.

---

## OPUS-21 · BOUNDED-INDEX: Exact Branch-and-Bound QSA Indexer

**Insight.** The QSA indexer scans every indexer key every step, which costs `N x d_idx` bytes per QSA layer and grows linearly with context. Keep per-block (512-token) box summaries of indexer keys, compute an upper bound per block, and evaluate exact scores only for blocks whose bound can still beat the current k-th best. The output is exactly the same top-2048. This does not concern indexer precision, which Grok covered; it is exact pruning.

**Math.**
- For block `b`, store `k_b^max, k_b^min ∈ R^{d}`. Then `UB_b(q) = Σ_d max(q_d k^max_{b,d}, q_d k^min_{b,d})`.
- For a ReLU-weighted multi-head indexer `score = Σ_h w_h ReLU(q_h·k)`, `UB = Σ_h w_h^+ ReLU(UB_h) - Σ_h w_h^- ReLU(LB_h)`.
- Visit blocks in descending UB order and stop when `UB_next < s_(2048)`.

**Why it beats the roofline.** Long-context decode bytes drop with zero drift.

**Cost.** VRAM: summaries take `2 x d_idx x FP16` per 512 tokens, under 0.1% of indexer keys. Bandwidth: at 128k tokens with `d_idx = 128` in FP8, a full scan reads 16 MB per layer per token (160 MB/token, +12% of total bytes). If 15% of blocks are evaluated, that falls to 24 MB. This matters most on sm_121 at long context.

**1-hour kill test.** Log the fraction of blocks needing exact evaluation at 32k and 128k on real long prompts (code, books, multi-document QA). **Kill if** it exceeds 50%. Verify that the selected token sets are identical.

---

## OPUS-22 · SELECT-DELTA: Selection-Delta KV Tiering

**Insight.** QSA attends to only 2048 selected tokens per step, and the selection is temporally stable: consecutive steps reuse most of the same blocks. So million-token KV can live off-GPU, in host RAM for the 3090 build or in DGX Spark memory over ConnectX-7 RDMA for the dual-Blackwell lab. Only blocks newly entering the selection need to be streamed. Indexer keys stay resident, and OPUS-21 makes scanning them cheap. The KV is exact, so there is no drift.

**Math.**
- Per-step transfer: `B_t = Σ_layers |Sel_t \ Sel_{t-1}| · b_tok`, with `b_tok = 2 x 256 x 2 x 2 B = 2 KB` per layer.
- The GPU block cache uses LRU over blocks scored by `UB_b` recency.
- Fetch overlap: issue layer `l+1`'s missing blocks as soon as its indexer finishes, which is one layer of lead.

**Why it beats the roofline.** Context length is no longer capped by 24 GiB. 1M tokens of QSA KV (20 GB) move to host while VRAM holds about a 64k-token block cache (1.3 GB).

**Cost.** VRAM: about 1.3 GB of cache instead of 20 GB. Link: with 5% selection churn, about 100 tokens x 2 KB x 10 layers = 2 MB/token. That is about 80 µs over PCIe 4.0 and about 80 µs over 200 GbE RDMA, partly overlapped. sm_120 and sm_121 both benefit. On sm_121 the "host" is the same LPDDR5X, so this only frees addressable GPU allocation.

**1-hour kill test.** Measure selection churn per step on 128k–512k contexts. **Kill if** median churn exceeds 20% of selected blocks. Otherwise, end-to-end at 256k context, **kill if** tok/s falls more than 15% versus fully resident KV.

---

## OPUS-23 · CASCADE-VERIFY: Bit-Plane Pre-Verification of MTP Trees

**Insight.** MTP trees are cheap to propose but expensive to verify, because every surviving node drags its experts into the union. Reuse the nested layout from OPUS-08, a 1.5-bit base plus a 1-bit residual plane. Pre-verify the tree with the base plane only (60% of routed bytes), prune branches the cheap model rejects with high confidence, and then run the full-precision verify on the survivors. The final verification is full precision, so output is lossless with respect to the full model.

**Math.**
- Two-stage acceptance: keep node `u` if `p_base(u) ≥ λ·q(u)`, where `q` is the draft probability, then apply standard full verification on the pruned tree `U'`.
- Byte cost: `B = B_dense + B_exp^{base}(U) + B_exp^{full}(U')`. Tune `λ` so `P(prune | full would accept) < 2%`.

**Why it beats the roofline.** On sm_121 the full verify touches fewer unique experts at full price, and the pre-verify reads only the base planes.

**Cost.** VRAM: 0 extra if OPUS-08's nested format is adopted. sm_121: expected +10–20% tok/s over plain MTP. sm_120: +5%.

**1-hour kill test.** Replay logged MTP trees on 2k prompts with base-only and full scoring. **Kill if** accepted tokens per GB improve less than 10%, or if wrongly pruned accepts exceed 3%.

---

## OPUS-24 · VOCAB-BOUND: Branch-and-Bound LM Head

**Insight.** With `V ≈ 248k`, `lm_head` is about 19% of per-token bytes, yet only a handful of tokens matter. Cluster the head rows, bound each cluster's best possible logit from its centroid plus a residual bound, and evaluate exact rows only for clusters that can still matter. Greedy decoding is exact. Sampling is ε-exact with a provable tail-mass bound. Combined with OPUS-13, the exact rows come from BF16.

**Math.**
- Rows `w_j = μ_c + U_c a_j + e_j`, with `U_c` a rank-16 per-cluster basis and `ρ_c = max_j ‖e_j‖`.
- `UB_c(r) = μ_c·r + max_j (U_cᵀ r)·a_j + ρ_c ‖r‖`, where the middle term is bounded with a per-cluster box on `a`.
- Visit clusters in descending `UB` order. For greedy, stop when `UB_next < z_(1)`. For sampling, stop when `Σ_{unvisited} n_c exp(UB_c - LSE_seen) < ε`.

**Why it beats the roofline.** If bounds prune 80% of rows, it saves about 200 MB/token at 4 bpw, which is +18% tok/s on sm_121.

**Cost.** VRAM: 4096 clusters x (2048 + 16x2048) FP16, about 285 MB. Use rank 4 if VRAM is tight. Bandwidth: summaries are about 70 MB/token at rank 16. **Use rank 4 (about 20 MB) unless measurements favour rank 16.** Concentration of measure in 2048 dims is the main risk.

**1-hour kill test.** Run k-means with 4096 clusters on `W_U` (10 minutes), then measure the visited-row fraction on 1M positions for greedy and for `ε = 1e-4` sampling. **Kill if** more than 40% of rows are visited.

---

## OPUS-25 · SYNCLESS: Device-Resident Speculative Decode Loop

**Insight.** The killed experiments (EXP-079/081/083) failed because they *added* host synchronization. Go the opposite way and make the host irrelevant. Use CUDA graph conditional and while nodes so the whole step runs on device: MTP draft, tree build (OPUS-17), cascade pre-verify (OPUS-23), full verify, acceptance, GDN state commit and rollback, QSA KV commit, and the escalation predicate (OPUS-08). The host launches one graph per N tokens and reads tokens from a pinned ring buffer asynchronously.

**Math.**
- `T_step = T_device` instead of `T_device + T_host_roundtrip`, where the round trip is typically 15–40 µs per step.
- GDN rollback: per tree depth `d`, keep a state snapshot of `30 layers x 1 MB` (about 30 MB per depth). Commit is a pointer swap on device.
- The acceptance length decides the while-loop trip count. All control lives in device-side handles (`cudaGraphConditionalHandle`).

**Why it beats the roofline.** At about 1,000+ tok/s on sm_120, a 25 µs host round trip per step is 2.5–5% of step time, and it grows with tree and escalation logic. Removing it also enables OPUS-08, 17, and 23 at zero sync cost.

**Cost.** VRAM: about 30 MB per draft depth, so 120 MB at depth 4. sm_120: +5–15% at high tok/s. sm_121: +2–5%, because its steps are longer.

**1-hour kill test.** Wrap the existing MTP decode in a conditional graph without changing kernels. **Kill if** p50 step time improves less than 4% on sm_120, or if output tokens differ from the host-driven loop (they must match bit-for-bit).

---

# Priority Order for the Lab

| Rank | ID | Why first | Runtime cost |
|---|---|---|---|
| 1 | OPUS-13 RERANK | It improves quality and speed at once, with near-zero VRAM if embeddings are tied | -95 MB/token |
| 2 | OPUS-04 GAUGEFIX | It attacks the proven `hc_*` cliff at zero cost and is exact at full precision | 0 |
| 3 | OPUS-20 BLOCKFOLD | Launch gaps likely dominate sm_120 decode | 0 |
| 4 | OPUS-08 ESCALATE + OPUS-25 SYNCLESS | Per-token precision directly targets `n_10` | +5.6% bytes |
| 5 | OPUS-05 STATIONARY + OPUS-12 DECAYCLAMP | Shin long-horizon drift fixed at zero cost | 0 |
| 6 | OPUS-15 FLIPAUCTION | It replaces the allocator objective with the actual target | 0 |
| 7 | OPUS-02 SPONGE / OPUS-09 WIENER / OPUS-11 DRIFTGRAM | Cheap systematic-drift cancellers | ≤ 0.2% |
| 8 | OPUS-21 + OPUS-22 | Long-context bytes and the 24 GiB context cap | Exact |
| 9 | OPUS-17, OPUS-23, OPUS-24 | sm_121 bandwidth multipliers | Lossless |
| 10 | OPUS-07 GENOME | Quality per VRAM, but it costs batch-1 bandwidth | +19% bytes at batch 1 |

**Mandatory reporting rule for every test:** report `n_10`, `n_01`, the McNemar p-value, excess KLD (`KL - 0.023`), and STT together, each with its denominator. A test that reports only net accuracy did not run.