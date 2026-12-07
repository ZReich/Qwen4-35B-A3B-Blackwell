# Wave 9: 14 far-out moonshots (`W9-*`)

These are untested proposals. I have not run anything on silicon for them. Each idea's novelty is claimed for its specific mechanism, checked against the 571-title exclusion list. Throughput figures are always given as `1x` single-stream first. Paired costs are written in `sm_120 (300 W) / sm_121 (GB10)` order.

**Sizing basis.** `EXL3-3090-v1` is 2.633 bpw and fits in ≤ 22.11 GiB, which implies about 72B total parameters. At 1.0 / 1.25 / 1.5 bpw the model weighs 9.0 / 11.3 / 13.5 GB.

**Run first:**
1. `W9-Z01`. It is cheap and directly tests why 4-bit KV lost Hard-20 points.
2. `W9-P02`. It is an exact-math prefill lever that works on both chips.
3. `W9-D02`. It decides whether EXL3 can beat NVFP4 on GB10 at all.

---

## 1. Universal wildcard moonshots (4)

### W9-U01 · `NORM-NATGRAD` — one natural-gradient step on RMSNorm gains per request

- **Hook.** Each long prompt teaches the model about itself. We take one trust-region natural-gradient step on only the RMSNorm gains, using the prompt's own next-token loss. The weights stay frozen, and it adds zero MoE bytes at decode.
- **Math.** The parameters are θ = {γ_ℓ}, which is L·d scalars. The loss is ℒ(θ) = −Σ_{t=2}^{T} log p_θ(x_t | x_{<t}).
  - Gradient g = ∇_γ ℒ, from one checkpointed backward pass over the prefill.
  - Diagonal empirical Fisher: F_ii = Σ_t (∂ℓ_t/∂γ_i)².
  - Step: Δγ = −η g ⊘ (F + λ). Choose η so that ½ ΔγᵀFΔγ = κ, with κ = 0.01 nats/token, which caps the KL drift.
  - Fold γ ← γ + Δγ into the norm kernel for this request only, then discard it at request end.
- **Gain and budget.** Decode is unchanged, so the `1x` cost is 0 tok/s. The hypothesis is +2–4 points on long-prompt agentic and reasoning tasks. Prefill costs about 3× (forward, backward, re-forward). That is about 35 s extra at 128K on `sm_120` and about 85 s on GB10, so this only suits prompts that are reused across many turns. State overhead is L·d·4 B ≈ 1 MiB.
- **<30 min kill test.** Use 40 long-prompt items (Hard-20 plus 20 LCB v6 with ≥16K of context). **PASS** if the adapted model gains ≥ +2 correct, has 0 Hard-20 regressions, and held-out continuation KL to the base model is ≤ 0.05. **KILL** if the gain is ≤ +1 or any Hard-20 item flips to wrong.

### W9-U02 · `FIEDLER-GROUND` — spectral grounding certificate from QSA block masses

- **Hook.** A grounded span keeps drawing on one coherent cluster of evidence. A hallucinated span spreads thin attention across disconnected blocks. The algebraic connectivity of the generated-span ↔ prompt-block graph measures this, and it uses only selection masses QSA already computes.
- **Math.** For a span of n generated tokens, let A ∈ R^{n×m} be the QSA attention mass on the m selected prompt blocks, averaged over QSA layers.
  - Token affinity: W = A D_c^{−1} Aᵀ, where D_c holds the column sums.
  - Normalized Laplacian: ℒ = I − D^{−1/2} W D^{−1/2}.
  - The score is λ₂(ℒ), from Lanczos with 8 iterations on an n ≤ 64 matrix.
  - Low λ₂ means the span splits into disconnected evidence. Low λ₂ plus falling prompt mass triggers a GDN-snapshot rollback and a re-read of the top-λ₂-cut blocks.
- **Gain and budget.** `1x` cost is under 0.3%. It needs n·m ≤ 64·512 floats per span, which is 128 KiB. Lanczos is about 20 µs per 64 tokens on either chip. There is zero bandwidth on the MoE path.
- **<30 min kill test.** Run 300 labeled spans from a long-context QA hallucination set. **PASS** if λ₂ achieves AUC ≥ 0.75 and beats the entropy and prompt-mass baselines by ≥ 0.05 AUC. **KILL** if it stays within 0.02 AUC of the prompt-mass baseline.

### W9-U03 · `QMC-GUMBEL` — Cranley–Patterson stratified sampling tapes for self-consistency

- **Hook.** Self-consistency wastes samples because i.i.d. draws revisit the same modes. Each sample stays an exact draw from the model, but the k samples share one randomly shifted lattice of uniforms. Together they sweep the quantiles of every forking token instead of clumping.
- **Math.** Sample with the inverse CDF over vocabulary sorted by probability: token = F_t^{−1}(u). For sample i ∈ {0..k−1} at step t:
  - u_{i,t} = frac((i + ξ_t)/k ∘ σ_t), with a fresh shift ξ_t ~ U(0,1) per step and a scrambled Sobol permutation σ_t across i.
  - Every u_{i,t} is marginally U(0,1), so each trajectory has exactly the model distribution.
  - At the first divergence, the variance of the vote estimator drops from p(1−p)/k to at most 1/(4k²) for the stratified coordinate.
- **Gain and budget.** `1x` throughput is unchanged at B=1 sequential. The hypothesis is that maj@8 with QMC matches i.i.d. maj@12–16, which saves 1.5–2× the samples and joules. The cost is one sort or partial top-p scan per step, which already exists.
- **<30 min kill test.** Use 40 AIME25 or LCB items with 5 seeds. **PASS** if mean QMC maj@8 ≥ i.i.d. maj@12. **KILL** if QMC maj@8 is within one standard error of i.i.d. maj@8.

### W9-U04 · `PROPHET-STOP` — optimal-stopping thresholds for best-of-n under soft verifiers

- **Hook.** For best-of-n with a soft score (PRM, fraction of tests passed), the prophet inequality supplies a stopping rule. It keeps most of the oracle best-of-n value while drawing about half the samples.
- **Math.** Scores X_i arrive sequentially, drawn i.i.d. from an empirical F that is fitted online per task class.
  - Backward-induction thresholds: τ_n = −∞ and τ_j = E[max(X, τ_{j+1})].
  - Stop at the first X_j ≥ τ_j.
  - Guarantees: E[X_stop] ≥ ½ E[max_{i≤n} X_i] in the worst case (Samuel-Cahn), and optimal under i.i.d. F.
  - A hard verifier hit (all tests pass) stops immediately.
- **Gain and budget.** `1x` is unchanged. The target is mean samples per problem 8 → ≤ 4 with accuracy ≥ 98% of best-of-8, which halves joules per solved item. The fitted F is a 64-bin histogram per class.
- **<30 min kill test.** Use 100 LCB problems with stored best-of-8 runs, replayed offline. **PASS** if accuracy is ≥ 98% of best-of-8 at ≤ 50% of the samples. **KILL** if keeping ≥ 98% accuracy needs ≥ 75% of the samples.

---

## 2. Radical quantization and ultra-small sizing (2)

### W9-Q01 · `KRON-SUM-TRELLIS` — Van Loan–Pitsianis Kronecker sum plus a 1.25 bpw trellis residual

- **Hook.** If expert matrices hide repeated block structure, a short sum of Kronecker products captures it almost for free. The trellis then spends bits only on what is left over.
- **Math.**
  - Write W ∈ R^{m×n} with m = m₁m₂ and n = n₁n₂. Rearrange it as R(W) ∈ R^{m₁n₁ × m₂n₂}. Then W ≈ Σ_{i=1}^{r} A_i ⊗ B_i is equivalent to a rank-r SVD of R(W).
  - Before any incoherence rotation, search row and column permutations P, Q that maximize the top-r energy ρ = Σ_{i≤r} σ_i²(R(PWQ)) / ‖W‖_F². Use spectral clustering of rows into m₁ groups.
  - Residual: E = PWQ − Σ A_i⊗B_i. Then apply a Hadamard rotation and a 1.25 bpw EXL3-style trellis using the non-antipodal `CB_MCG` table at full 128 KiB.
  - Kernel: (A⊗B)x = vec(B X Aᵀ), where X = reshape(x, n₂×n₁). That costs m₂n₂n₁ + m₂n₁m₁ FLOPs per term, which is negligible against the bytes.
- **Gain and budget.** The residual MSE scales by (1−ρ), which is worth 10·log₁₀(1/(1−ρ))/6.02 effective bits. At ρ = 0.3 that is +0.26 bit, so 1.25 bpw would act like about 1.5 bpw.
  - Overhead is r(m₁n₁ + m₂n₂)·16/(mn) bpw. With 64×64 blocks and r = 16, it is ≤ 0.04 bpw.
  - Total size at 1.29 bpw is about 11.6 GB, so it fits a 16 GiB card. `1x` bytes are 49% of EXL3-2.633.
- **<30 min kill test.** Measure ρ on 32 experts from 4 layers.
  - **KILL** immediately if ρ < 0.10 at r = 16. This is the likely outcome, because trained weights may not carry this structure.
  - **PASS** if ρ ≥ 0.25 and the 4-layer teacher-forced KL at 1.29 bpw is ≤ the KL of plain EXL3 at 1.55 bpw.

### W9-Q02 · `MDC-TWIN` — multiple-description weights: two half-models that sum to one good model

- **Hook.** Store every expert as two jointly trained 1.0 bpw descriptions. Either one alone gives a working 1-bit expert. Together they reconstruct at about 2.1 bpw quality. Hot experts load both and cold experts load one, so one artifact serves 9 to 16 GiB with no requantization.
- **Math.** This follows El Gamal–Cover balanced multiple-description coding.
  - Decoders: Ŵ₁ = T(c₁; S₁), Ŵ₂ = T(c₂; S₂), and the central decoder Ŵ₁₂ = ½(Ŵ₁ + Ŵ₂) + ½Δ.
  - T is a trellis decoder, and S₁ ≠ S₂ are staggered non-antipodal codebooks offset by half a cell.
  - Joint objective: min λ₀ D(Ŵ₁₂) + λ₁[D(Ŵ₁) + D(Ŵ₂)], with Hessian-weighted D and alternating trellis Viterbi passes.
  - The Gaussian MDC bound limits the redundancy cost to ≤ 0.1 bit/weight when λ₁/λ₀ ≤ 0.1.
  - Residency: give a second description to experts covering the top 70% of route mass, by measured frequency.
- **Gain and budget.** Total size is 9.0 GB (D₁ everywhere) plus about 3.8 GB (D₂ on the hot set), roughly 12.8 GB.
  - Route-mass-weighted effective quality is about 1.9–2.1 bpw, with the goal of beating `EXL3-3090-v1` Top-1 98.15% at 52% of the bytes.
  - `1x` bytes per token are about 0.70× EXL3-2.633, because hot experts read both descriptions. The extra trellis decode costs about 1.4× ALU on hot experts. That is safe on GB10, which is bandwidth-bound, but must be measured at 300 W.
- **<30 min kill test.** Use 4 layers.
  - **PASS** if central MSE is ≤ 1.15× single-description 2.0 bpw MSE and side MSE is ≤ 1.3× single 1.0 bpw MSE.
  - Then run the full model at ≤ 13 GiB: it must reach Top-1 ≥ 97.5% and Hard-20 ≥ 18/20.
  - **KILL** if the central/single ratio is > 1.3, which means the redundancy tax ate the gain.

---

## 3. Failed-run zombie-synergy and zero-drift rescues (2)

### W9-Z01 · `LOGNORMAL-DEBIAS` — rescue `FP4_E2M1` and `Q4_KV` from 15/20 and 13/20 toward 19/20

- **Hook.** Quantized keys do more than add noise to scores. Through the exponential, they systematically inflate softmax weight on blocks with large quantization steps. The bias is computable in closed form from the stored codes and can be subtracted exactly at zero extra bytes.
- **Math.** Let k̂ = k + ε with per-element error variance σ_j². For FP4 E2M1, σ_j² = s_b² δ(c_j)²/12, where δ(c) is the local gap in {0, .5, 1, 1.5, 2, 3, 4, 6}. A 16-entry LUT indexed by the code holds this.
  - Across keys, E[e^{q·k̂/√d}] = e^{s + qᵀΣ_k q/(2d)}, so key i's weight is biased by exp(Σ_j q_j² σ_{ij}²/(2d)).
  - Debiased score: s̃_i = q·k̂_i/√d − Σ_j q_j² σ_{ij}²/(2d).
  - Apply the same correction to the QSA indexer's block scores, so that selection uses debiased scores.
  - V errors are zero-mean and need no correction. Q4_KV uses its own step-size LUT.
- **Gain and budget.** Zero extra bytes. One extra FMA dot (q² · σ²_LUT[code]) on the memory-bound score path costs ≤ 1% of `1x` at 256K on either chip. It keeps FP4's measured 19.60 GiB at C4@262K. The goal is Hard-20 ≥ 18–19/20.
- **<30 min kill test.** First, a diagnostic. On 2,000 sampled (q, block) pairs, the measured mean of ŝ − s must track the predicted qᵀΣq/(2d) with R² ≥ 0.5. If it does not, the bias model is wrong: **KILL**.
  - **PASS:** FP4_E2M1 with debias reaches Hard-20 ≥ 18/20, passes the 255K needle, and cuts last-token logit KL versus FP8 KV by ≥ 30%.
  - **KILL** if it scores ≤ 16/20 or reduces KL by < 10%.

### W9-Z02 · `SINK-FOLD-FP4` — rescue `out_fp4` from 14/20 while keeping PF16k at 4,582

- **Hook.** The output projection fails in FP4 because attention outputs carry the attention-sink token's huge, fixed value vector. Linearity lets us pull that component out exactly, apply it in BF16 as a once-per-sequence vector, and run FP4 on an outlier-free remainder.
- **Math.** For head h: a_h = Σ_i p_{h,i} v_{h,i}. Let 𝒮 be the sink set, the first m ≤ 4 tokens plus QSA's always-selected initial block.
  - o = W_o a = W_o^{FP4}(a − Σ_h Σ_{i∈𝒮} p_{h,i} v_{h,i}) + Σ_h Σ_{i∈𝒮} p_{h,i} u_{h,i}.
  - u_{h,i} = W_o[:, h] v_{h,i} is computed once in BF16 at prefill and stored as H·m·d_model·2 B per layer, about 1 MiB per layer for H = 32 and m = 4.
  - The p_{h,i} come free from the softmax epilogue. The FP4 activation scale is now set by the residual, not the sink, which shrinks per-16 microscale amax by about 5–20×.
- **Gain and budget.** It keeps PF16k ≥ 4,540 on GB10. The subtraction costs H·m·d_h FLOPs per token, under 0.1%. Decode `1x` is about 62.5 tok/s on that path, or FP8 can be kept for decode while FP4 runs in prefill. The goal is Hard-20 ≥ 18/20.
- **<30 min kill test.** First attribute the failure: run `out_fp4` on QSA `o_proj` only, then on the GDN output projection only.
  - If the 14/20 failure lives in GDN out, which has no sink, the mechanism does not apply: **KILL**.
  - Otherwise **PASS** if sink-fold scores Hard-20 ≥ 18/20 with PF16k ≥ 4,540 and the per-tile activation amax drops by ≥ 4×.

---

## 4. Decode speed moonshots (2)

### W9-D01 · `EDIT-REALIGN` — recycle rejected DFlash2 tails through single-edit alignment

- **Hook.** When DFlash2 is rejected at position a+1, the tail after it is often still correct but shifted by one inserted or deleted token. Realigning that tail against the target's correction token gives the next round a free, high-acceptance draft branch.
- **Math.** Draft d_{1..K}, accepted prefix length a, target correction c. Build candidate continuations:
  - Substitution: (c, d_{a+2..K}).
  - Insertion: (c, d_{a+1..K}).
  - Deletion: (d_{a+3..K}) when c = d_{a+2}.
  - Score each with the drafter's own log-probabilities, rescored as the conditioning of the next block. The best candidate becomes branch B of a 2-leaf verify tree whose union is capped by expert count (|U| ≤ |U_A| + 8).
  - Accept B when the drafter's confidence for A is low: p_max(A₁) < 0.6.
- **Gain and budget.** Throughput scales as τ_eff/t_round. The projected τ gain is +8–15%.
  - `sm_120`: EXL3 code 310 → about 340 tok/s; FP8 300 → about 330 tok/s.
  - `sm_121`: 65.9 → about 72 tok/s.
  - Extra cost: ≤ 1 KiB of state and a 2-leaf tree that adds ≤ 8% union bytes.
  - This does **not** reach 606.8 on its own. Reaching that needs τ × (1/t_round) ≈ 2× more. This idea is one rung of that ladder.
- **<30 min kill test.** Offline replay of 2,000 DFlash2 rejections from logged traces.
  - **PASS** if ≥ 25% of rejections fall into one of the three edit classes and recycled branches accept ≥ 2 tokens.
  - On live `sm_120` code, `1x` must rise ≥ +6% with token SHAs equal to plain decode, and 0 flips.
  - **KILL** if fewer than 15% of rejections are single-edit cases.

### W9-D02 · `ROOFLINE-KNAPSACK` — per-expert format choice by measured roofline, under a KL budget

- **Hook.** No single weight format is fastest on both chips. GB10 is starved for bytes, and a 300 W `sm_120` is starved for watts and ALU. Solve a multiple-choice knapsack that gives each expert whichever of FP8, NVFP4, EXL3-2.63, or EXL3-2.0 minimizes route-weighted time on that chip, within a total KL budget.
- **Math.**
  - Time model: t_e(f) = max(bytes_e(f)/BW_eff, ops_e(f)/ALU_eff(P)), microbenchmarked per expert shape at M ∈ {1, 16}, the verify block size.
  - Quality cost κ_e(f): route-mass-weighted ΔKL when only expert e switches format. Assume additivity, and check it.
  - Problem: min Σ_e π_e t_e(f_e) subject to Σ κ_e(f_e) ≤ K and Σ bytes ≤ VRAM, where π_e is the DFlash2 union frequency. Solve with a Lagrangian sweep, which takes milliseconds.
  - Kernel: grouped `qmmf` with a warp-uniform format tag per expert and 4 code paths.
- **Gain and budget.** If Basalt's NVFP4 at 4.5 bpw (119.8 `1x` on GB10) is bandwidth-bound, EXL3-2.63 needs 0.58× the bytes. That allows up to about 200 tok/s `1x` if trellis ALU keeps up on 48 SMs. With DFlash2, that is ≥ 120 tok/s even at 60% ALU efficiency.
  - On `sm_120` at 300 W, the solver mixes formats, and the gain is set by the power-bounded roofline.
  - VRAM: one artifact per chip, built from shared masters.
- **<30 min kill test.** Microbenchmark t_e(f) for the 4 formats on GB10 at its real power state.
  - **PASS** if EXL3-2.63 time is ≤ 0.70× NVFP4 at M=1 and ≤ 0.85× at M=16.
  - **KILL** if EXL3 is ALU-bound and slower than NVFP4. Then the knapsack collapses to NVFP4/FP8 and cannot beat Basalt.

---

## 5. Prefill speed moonshots (2)

Both respect p90(α) ≥ 0.9991. Neither truncates GDN memory.

### W9-P01 · `CERT-FP4-EXPERTS` — per-expert W4A4 certificates for prefill (target: `sm_120` 22.1K at ≤ 300 W)

- **Hook.** Prefill error matters only through the KV and GDN state it hands to decode. We certify each expert offline by how much the downstream state and the first-token logits move when that expert alone runs W4A4 NVFP4. Certified experts take the 2× FP4 tensor-core path, and the rest stay FP8.
- **Math.**
  - Sensitivity: c_e = KL(p_FP8 ‖ p_{e→FP4}) + λ‖ΔKV‖² on 32 calibration prompts.
  - Choose a set S that maximizes the FLOP share φ = Σ_{e∈S} FLOPs_e / Σ FLOPs subject to Σ_{e∈S} c_e ≤ B. Use greedy selection by c_e/FLOPs_e, then check additivity.
  - Dispatch: route tokens to the FP4 or FP8 grouped GEMM by expert tag. Decode stays FP8, so decode numerics are unchanged given the KV.
  - Prefill speedup = 1/(1 − mφ/2), where m is the MoE share of prefill time.
- **Gain and budget.** With m = 0.65 and φ = 0.8, the gain is 1.35×. FP4's lower energy per FLOP raises clocks under the 300 W cap, for a total of about 1.40–1.45×.
  - `sm_120`: PF32k 13.68K → 19.2–19.8K.
  - `sm_121`: PF16k 4.5K → about 6.2K.
  - Reaching 22.1K needs stacking with W9-P02.
  - VRAM: a 4.5 bpw copy of S. That costs about 30 GiB of the 74 free on `sm_120`, and fits within 128 GiB UMA on GB10.
- **<30 min kill test.** Sample 64 experts from 8 layers. The predicted KL of the combined set must be within 1.5× of measured.
  - **PASS** if PF32k improves ≥ +25% at ≤ 300 W, Hard-20 stays ≥ 19/20, and first-token KL is ≤ 0.01.
  - **KILL** if φ < 0.5 at budget, or Hard-20 drops below 19.

### W9-P02 · `MAGNITUDE-SPLIT-SPARSE` — exact 2:4 split into FP8-big and FP4-small halves (target: GB10 6,839)

- **Hook.** Every 4-weight group splits exactly into its 2 largest and its 2 smallest weights, so each half is a perfect 2:4 sparse matrix. The large half runs on sparse FP8 tensor cores at 2×. The small half runs on sparse FP4 at 4×. Its quantization error is tiny because those weights are small and the A4 error is multiplied by small weights.
- **Math.** W = W_s + W_r, both 2:4, with W_s holding the top-2 magnitudes per group.
  - y = W_s^{FP8,sp} x̂₈ + W_r^{FP4,sp} x̂₄.
  - Error: e = W_r(x − x̂₄) + (W_r − Ŵ_r)x.
  - For Gaussian groups of 4, the smallest two hold about 15% of the energy, so ‖e‖²/‖Wx‖² ≈ 0.15 · (2^{−4})² ≈ 6×10^{−4}. That sits at or below the FP8 baseline noise.
  - Relative to dense FP8, the time is 0.5 + 0.25 = 0.75.
  - It stacks with W9-P01: certified experts run fully FP4, and the rest run as split pairs.
- **Gain and budget.** MoE runs 1.33× faster, so prefill improves 1/(1 − 0.65·0.25) ≈ 1.19–1.25×.
  - GB10: 4.5K → about 5.5K alone. Stacked with P01: about 6.9–7.3K, which beats 6,839.
  - `sm_120`: 13.7K → about 16.5K alone. Stacked: about 21–23K.
  - Storage is the same as dense FP8 plus 2-bit metadata per group.
- **<30 min kill test.** First, confirm that `mma.sp` exists for f8f6f4 and FP4 on both `sm_120` and `sm_121` and measure its throughput. If either sparse path runs below 1.7× its dense counterpart, **KILL**.
  - **PASS** if 4-layer KL versus FP8 is ≤ 1.2× the FP8 noise floor η₀ and PF16k on GB10 improves ≥ +18%.
  - **KILL** if Hard-20 falls below 19/20.

---

## 6. Extreme long context and lossless KV (2)

### W9-L01 · `RETRIEVAL-HEAD-CENSUS` — find the heads that 4-bit KV breaks, and give only those 8 bits

- **Hook.** The drop to 11–15/20 for Q4, FP4, SEALKV3, and ANCHOR2 is probably not spread evenly. A small set of sharp retrieval heads in QSA layers reads needles and binds variables, and a 4-bit error there is fatal. Measure each head's sensitivity once, then spend bytes only on it.
- **Math.**
  - Per (layer ℓ, KV head h): S_{ℓh} = mean ΔKL of last-token logits when only that head's KV is FP4 (with W9-Z01 debias).
  - Also R_{ℓh} = attention mass on needle tokens at answer emission, on synthetic needle prompts.
  - Give FP8 to heads in descending S per byte until ΣS_remaining ≤ 10% of the total. All other heads get FP4 plus debias.
  - The per-head format tag is uniform within a CTA, so there is no divergence.
- **Gain and budget.** If 15% of heads take FP8, KV bytes are 0.15 + 0.85·0.53 ≈ 0.60× FP8. That cuts about 40% of KV VRAM at 1M on both chips. `1x` decode at long context rises by up to about 1.2×, because QSA reads fewer bytes.
- **<30 min kill test.** Run the census on one chip within 20 minutes.
  - **PASS** if the top 15% of heads carry ≥ 70% of total ΔKL and the mixed configuration scores Hard-20 ≥ 19/20 at ≤ 0.62× FP8 KV bytes.
  - **KILL** if sensitivity is diffuse, meaning the top 15% carry < 40%.

### W9-L02 · `SPIKE-FETCH-V` — 2-bit mean-anchored V with exact fetch for spiky attention (8M in small VRAM)

- **Hook.** V errors are zero-mean, so they average away over diffuse attention. They hurt only when attention is sharp, and a needle is exactly that case. Store V as a block mean plus a 2-bit residual, and fetch the exact archived V for the few tokens whose attention weight spikes. That gives a certified bound with needle-exact reads.
- **Math.** v_i = μ_b + r_i, with μ_b in BF16 per 64-token block and r_i stored as 2-bit with a scale.
  - Output error: Var(o − ô) = Σ_i p_i² σ_i².
  - Trigger: for every i with p_i ≥ τ (τ = 0.05, so at most 20 tokens per head-step), replace v̂_i with the exact FP8 v_i from the archive.
  - Certified bound after the fetch: Var ≤ τ · Σ_{p_i<τ} p_i σ_i² ≤ τ σ_max².
  - K stays FP8, or FP4 with W9-Z01 debias. The QSA indexer is unchanged.
- **Gain and budget.** V shrinks to 2.25 bits per element versus 8. Total KV is (8 + 2.25)/16 = 0.64× FP8 with FP8 keys, or 0.41× with debiased FP4 keys. That stretches the measured 980K footprint toward 2.4M on the same VRAM.
  - `sm_120`: 8M needs the FP8 V archive in host RAM.
  - Fetch traffic per step is 20 × KV heads × QSA layers × d_h bytes, about 60 KiB. Over PCIe 5 that is about 10 µs including latency, pipelined behind the indexer. The projected `1x` decode cost is ≤ 5%.
  - GB10: the archive lives in the same 128 GiB UMA, so the gain there is VRAM headroom, not capacity extension.
- **<30 min kill test.** Run a 1M haystack with 8 needles plus Hard-20 on `sm_120`.
  - **PASS** if all 8/8 needles pass, Hard-20 is ≥ 19/20, and `1x` at 256K is ≥ 0.95× the FP8 KV baseline.
  - **KILL** if spike fetches exceed 64 tokens per head-step, which means attention is not spiky, or if Hard-20 falls to ≤ 17/20.

---

## Stacking ledger

| Target | Path | Projection | Honest status |
|---|---|---|---|
| `sm_120` `1x` > 606.8 @ ≤ 300 W | D02 + D01 + W9-Q02 bytes | about 360–420 | Does not beat Basalt. It needs about 1.5× more τ from future work. |
| GB10 `1x` > 119.8 | D02 (EXL3 if ALU passes) + D01 | about 120–140 | Plausible only if the D02 microbenchmark passes. |
| `sm_120` PF32k > 22.1K | P01 + P02 | about 21–23K | Borderline. |
| GB10 PF > 6,839 | P01 + P02 | about 6.9–7.3K | Plausible if `mma.sp` throughput is confirmed. |
| 4-bit KV Hard-20 → 19/20 | Z01 + L01 | 18–19/20 | Cheapest tests. Run first. |