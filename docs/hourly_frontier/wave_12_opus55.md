# Wave 12 · Opus 5.5 · 14 Far-Out Proposals

This wave contains fourteen untested proposals. Every number below is a projection or a pass/kill bar. None of it is a measurement. Paired costs read `sm_120 / sm_121`. Unless a line says otherwise, decode speed means `1x` single-stream.

## 1. Universal Wildcard Moonshots

### W12-U01 · SB-QUBO-ORACLE: hand the combinatorial core to a simulated-bifurcation Ising machine

**Hook.** When the model reaches a scheduling, coloring, covering, or assignment core, it writes a QUBO instead of searching in tokens. The GPU runs ballistic simulated bifurcation for a few milliseconds, and the model checks the decoded assignment with its own checker.

**Math.** The model emits a grammar-constrained block `<qubo n=..>(i,j,w)*</qubo>` plus a Python `check(assignment)`. The objective `min x^T Q x + h^T x` over `x ∈ {0,1}^n` maps to the Ising form `s = 2x−1`, `E(s) = −½ s^T J s − b^T s`, with `J = −Q/2` (zero diagonal) and `b = −(h + Q·1)/2`. Ballistic SB (bSB) runs `y ← y + Δ[−(a0 − a(t))x + c0(Jx + b)]` and `x ← x + Δ a0 y`. It uses inelastic walls: if `|x_i| > 1`, then `x_i ← sgn(x_i)` and `y_i ← 0`. The schedule ramps `a(t)` linearly from 0 to `a0`, with `c0 = 0.7 / (σ_J √n)`. `R = 1024` replicas run as one GEMM `J·X` with `X ∈ R^{n×R}`. The solver returns the lowest-energy `sgn(x)` that passes `check`, serialized as a short token list. The model then decodes that into the answer.

**Gain and budget.** Decode speed is unchanged: `1x` stays at `303.45 / 68.55`. On the target task class, a 4–8K-token search CoT (13–26 s at `303.45`) shrinks to about 600 emitted tokens plus about 300 of verification. That is roughly 5× fewer tokens. One bSB solve with `n = 512`, `R = 1024`, and 2,000 steps costs `2n²R·2000 = 1.07 TFLOP` of FP16 MMA. That takes about `4.3 / 11 ms` and uses about 2.5 MiB of VRAM and roughly 1.3 J on `sm_120`. The 3K tokens it replaces would cost about 2.85 kJ at 288 W. Bandwidth is negligible, so the idea is safe at `B=1` and under MoE bandwidth limits. It works with any model that can write a QUBO and a checker.

**Kill test (<30 m).** Use 40 generated prompts with exact checkers: 3-coloring with `n = 30–60`, 6×6 job-shop, set cover, and max-cut stated in prose. Compare against thinking-mode pass@1. **PASS:** pass@1 rises by at least 15 pp, or tokens fall at least 3× at equal pass@1, and the model's QUBO encoding agrees with its own checker on at least 80% of prompts. **KILL:** encoding validity is below 60%, or the gain is under 5 pp while using at least 2× the tokens.

### W12-U02 · AFL-DIFF: coverage-guided differential fuzzing selects among candidate programs

**Hook.** Generate N candidate programs. An AFL-style greybox fuzzer hunts for inputs where the candidates disagree. Partition the candidates into behavioral classes on those inputs, then ask the model one short question about the single input that separates the top two classes.

**Math.** Candidates are `P_1..P_N`. Corpus `C` starts from the model's example inputs. A mutant `m(c)` is kept if it covers a new edge (from `sys.settrace` line-pair coverage) in any `P_i`, or if it produces a new disagreement signature `σ(c) = canon(P_1(c), …, P_N(c))`. The behavioral partition is `Π = ⋀_{c∈C} part(σ(c))`. Each class K gets the score `S(K) = log|K| + λ·#public-tests-passed(K) − μ·crash(K)`. The witness is `c* = argmax_{c} |distinct outputs among the top-2 classes|`. The model gets one 30-token query: "For input c*, which output is correct: A or B?" This differs from MetamorphicSelect, which uses relations rather than search, and from W1-11, which splices programs rather than adjudicating between them.

**Gain and budget.** Decode speed is unchanged. Candidates come from secondary multi-stream decoding: `C8 = 862 / C4 = 199` tok/s. That makes 8 × 600 tokens take about `5.6 / 24 s`, plus a CPU fuzz budget of at most 20 s. VRAM, bandwidth, and watts do not change beyond the decode itself. The design works with any model.

**Kill test (<30 m).** Use 40 hard LCB v6 problems with hidden tests and `N = 8`. Arms are (a) greedy, (b) CodeT-style majority on public tests, and (c) AFL-DIFF. **PASS:** (c) beats (b) by at least 6 pp. **KILL:** the gain is under 2 pp, or the fuzzer finds a distinguishing input on under 30% of problems that have two or more classes.

### W12-U03 · WP-PINPOINT: weakest-precondition back-propagation finds the one bad statement

**Hook.** The model writes a precondition and postcondition from the spec. A symbolic engine pushes the postcondition backward with Dijkstra's wp and the precondition forward with sp. The first statement where the two cannot both hold is the defect, and the model edits only that line.

**Math.** Loops are unrolled to bound k. The rules are `wp(x:=e, Q) = Q[e/x]` and `wp(if b S1 S2, Q) = (b→wp(S1,Q)) ∧ (¬b→wp(S2,Q))`. Starting from `Q_n = post`, compute `Q_{i−1} = wp(S_i, Q_i)`. Starting from `P_0 = pre`, compute `P_i = sp(S_i, P_{i−1})`. The defect index is `i* = min{i : SAT(P_i ∧ ¬Q_i)}`, checked by Z3 in QF_LIA/QF_BV. The SAT model gives a concrete state. The edit prompt contains statement `i*`, that state, and the required `Q_{i*}`. A repair is accepted only if `P_n ∧ ¬post` is UNSAT at bound k and the tests pass.

**Gain and budget.** Decode speed is unchanged. A localized repair costs about 150 tokens, versus about 800 for regenerating the function. Z3 calls take milliseconds to seconds of CPU and add no GPU bytes. The method works with any model.

**Kill test (<30 m).** Use 40 single-fault Python integer/list functions built from mutated LCB solutions. **PASS:** top-1 localization accuracy is at least 60%, and repair success is at least 10 pp above "show the failing test and regenerate" while using at most half the tokens. **KILL:** model-written postconditions contradict the hidden tests on over 40% of functions, or localization accuracy is below 35%.

### W12-U04 · TABUADA-TRIGGER: event-triggered replanning for agent loops

**Hook.** The agent writes a typed prediction of each tool result when it plans. It re-deliberates only when the real result deviates from that prediction beyond a state-dependent threshold. This applies event-triggered control to ReAct loops.

**Math.** Plan step k carries a predicted observation `ô_k` with schema, key fields, numeric ranges, and expected set membership. The error `e_k = d(o_k, ô_k)` is a field-wise normalized distance: a type mismatch counts as ∞, a number as `|o−ô|/scale`, and a set as `1 − Jaccard`. The agent replans iff `e_k > σ‖x_k‖ + ε`, where `‖x_k‖` is the number of unresolved subgoals. This is Tabuada's ISS-preserving trigger. Between triggers the agent emits only the next action, with no thought. Re-arming after at least one step rules out Zeno behavior.

**Gain and budget.** `1x` agentic speed is unchanged at `636.1 GEO_ALL / 723.8 JSON`. Suppose 60% of steps do not trigger, a thought costs 250 tokens, and an action costs 40. Tokens per step then fall from 290 to 140, roughly halving task wall time. There is no added VRAM or bandwidth.

**Kill test (<30 m).** Use 30 deterministic mock-API tasks of 8–15 steps each. **PASS:** success is within 2 pp of always-think, and tokens per task are at most 0.65×. **KILL:** success drops more than 5 pp, or the trigger fires on over 80% of steps.

## 2. Radical Quantization and Ultra-Small Sizing

### W12-Q01 · NEURON-ATOM: a cross-expert dictionary of whole SwiGLU neurons

**Hook.** An expert neuron is a triple: a gate row, an up row, and a down column. Fine-grained MoEs tend to repeat near-duplicate neurons across experts. Store one L2-resident atom dictionary per layer. Each neuron then needs an index, two gains, and a residual coded at 1.25 bpw instead of 2.6.

**Math.** Neuron `n = (g, u, d)` contributes `f_n(x) = d·silu(g^T x)(u^T x)`. The map `(g, u, d) → (g, a·u, d/a)` leaves `f_n` unchanged, so normalize `‖Σ^{1/2}u‖ = 1`. Whiten with the input second moment `Σ` for `g, u` and the downstream Fisher diagonal for `d`. Cluster all `E·d_ff` triples per layer into K atoms by gain-fitted k-means in the whitened space, so `n ≈ (γ_g a^g_k, a^u_k, γ_d a^d_k) + r_n`. A neuron counts as **matched** when `‖r_n‖² ≤ −8 dB` of its energy. Matched residuals are coded at `b_lo = 1.25` bpw and unmatched ones at `b_hi = 2.25`, both with the existing EXL3 trellis encoder. The index plus two FP8 gains add 24 bits per neuron, about 0.004 bpw at `3d = 6144`. The reconstruction is `ŵ = γ·atom + r̂`.

**Gain and budget.** With matched fraction ρ = 0.40, the rate is `0.4·1.25 + 0.6·2.25 + 0.004 ≈ 1.85` bpw, which gives `22.11 × 1.85 / 2.633 = 15.5 GiB` (under 16 GiB). The dictionary is `K = 256` atoms × 6144 × 1 B = 1.5 MiB per layer, or 72 MiB for 48 layers. That fits in the `sm_120` L2, so DRAM serves only residual bytes. On `sm_121`, use `K = 64` atoms per layer (18 MiB) or accept atom traffic. Decode on the `<= 24 GiB` EXL3 path: expert bytes fall to about 0.70×. With experts at about 70% of pass bytes, `1x` goes from `320.67` to roughly 390–400, if the ALU keeps up. The quality goal is EXL3's `98.15%` / KL `0.0151` at 0.78 bpw less, with the saved bits then spent toward GSQ-RCO's 99.6%. This is not CB_MCG rank folding, because every neuron keeps its own residual.

**Kill test (<30 m).** Minutes 1–10: dump whitened triples for 4 layers, run GPU k-means with `K = 256`, and report ρ. **Pre-PASS:** ρ ≥ 0.30. Minutes 10–25: quantize one layer with the matched/unmatched split and compare full-vocabulary KL against that layer at EXL3 2.633 bpw. **PASS:** ΔKL ≤ +0.0005 at least 0.6 bpw lower for that layer. **KILL:** ρ < 0.15, or ΔKL > +0.002.

### W12-Q02 · SPARC-LUT: sparse superposition weight codes decoded by table lookup

**Hook.** Each 128-weight block is a sum of 32 columns, one chosen per section from a seeded Gaussian dictionary shared across the layer. Encoding is Hessian-weighted successive cancellation plus AMP. Decoding is 32 lookups into `x·A`, which is computed once per token. That gives 2 bpw with zero trellis ALU work and a dictionary that costs no stored bytes, which suits GB10 where every byte matters.

**Math.** Use `n = 128`, `L = 32` sections, and `M = 256`, with `A = [A_1..A_L] ∈ R^{n×LM}` and entries `N(0, 1/n)` from `Philox(seed_layer)`. The reconstruction is `ŵ = s·Σ_ℓ c_ℓ A_{ℓ, j_ℓ}`, where `c_ℓ ∝ 2^{−κℓ/L}` is a fixed power allocation and `s` is an FP8 block scale. The rate is `L·log2M / n = 2.0` bpw, plus 0.0625 for the scale. The encoder minimizes `(w−ŵ)^T H_b (w−ŵ)` by greedy section-wise selection in the `H_b^{1/2}` metric, followed by one AMP refinement sweep with the Onsager term. The GEMV is `y_r = Σ_b s_{r,b} Σ_ℓ c_ℓ T_b[ℓ, j_{r,b,ℓ}]`, with `T_b = x_b^T A` (8,192 FP16 values, 16 KiB, SMEM-resident). For gate and up, the table is built once per layer and shared by every routed expert and the shared expert: `d·8192 = 16.8M MAC`. Each expert's down projection builds its own `512·8192 = 4.2M MAC` table.

**Gain and budget.** Table building costs `48·(16.8M + 10·4.2M) ≈ 2.8 GMAC` per token. On tensor cores that is about 15 µs on `sm_120`. Gathers run 0.25 per weight, roughly 7.5e8 SMEM reads per token: about `70 / 270 µs`. Neither bounds a pass. On `sm_121`, moving experts from FP8 (8.25 bits) to 2.06 bits cuts expert bytes 4.0×. With experts at about 75% of pass bytes, the ceiling is `1/(0.25 + 0.75/4.0) = 2.29×`, so `68.55` becomes about 157 as a ceiling and 120–135 realistically. **Honest risk:** at n = 128, SPARC's finite-length gap to the rate-distortion bound is probably 0.5–1 dB, worse than QTIP's 0.1–0.2 dB. This is a speed moonshot that has to survive a quality bar. It does not beat GSQ on rate-distortion.

**Kill test (<30 m).** Encode one layer. Compare whitened SNR against EXL3 at 2.0 bpw, and benchmark the LUT-GEMV against the `sm_121` DRAM roofline. **PASS:** SNR is within 0.3 dB of EXL3-2.0, and the kernel reaches at least 0.8× roofline. **KILL:** the SNR gap exceeds 0.6 dB, or the kernel reaches under 0.5× roofline.

## 3. Failed-Run Zombie-Synergy and Zero-Drift Rescues

### W12-Z01 · TAIL-ESCALATE: push `P1-B0 OUT_COMP=2` from 18/20 to 19–20/20

**Hook.** `OUT_COMP=2` removed the rank-16 part of the FP4 error and cut mean relative error 2.3×. The remaining tail is small on average but probably spikes on the few tokens that flip a Hard-20 answer. Refit the compensation in the two-sided Fisher metric. Then predict tail spikes from a rank-32 sketch and re-run only that projection in BF16 for those tokens.

**Math.** The refit minimizes `tr(F_y E Σ_x E^T)`, which gives `C' = F_y^{−1/2}·svd_16(F_y^{1/2}(W − Q4(W))Σ_x^{1/2})·Σ_x^{−1/2}` plus Col-64. Here `F_y` is the diagonal plus rank-8 covariance of the logit-KL gradient at this layer's output, and `Σ_x` is the input second moment. Let `E' = W − Q4 − C'`. The sketch `R` holds the top-32 right singular vectors of `E'Σ_x^{1/2}`, with singular values `S`. The predicted tail energy is `ê(x) = ‖S R^T x‖²`, exact for that rank-32 part. A per-layer threshold `τ_ℓ` is calibrated to fire on 0.5% of (token, layer) pairs. When it fires, compute `y = W_bf16·x` for every verify row of that pass. BF16 copies of the affected projections live in UMA, about 576 MiB for 36 layers at 16 MiB each.

**Gain and budget.** `sm_121`: reading the sketch costs 128 KiB × 36 = 4.6 MiB per pass, and escalation costs `16 MiB × 36 × 0.5% ≈ 2.9 MiB` per pass. Together that is about +0.3% bytes, so `1x` goes from `73.16` to about 72.9 and `C4` from `228.9` to about 228. The target is `Hard-20 = 19–20/20` with exact `6/6+6/6`. That would make P1-B0 the certifiable Spark leader at about +6% over `68.55`.

**Kill test (<30 m).** Minute 1: on the two still-failing Hard-20 items, log `‖E'x‖` and `ê(x)` per layer at the first divergent token. **Pre-PASS:** tail error on divergent tokens sits at least 3σ above its median, and the sketch captures at least 50% of it. **PASS:** `Hard-20 ≥ 19/20`, exact `6/6+6/6`, `1x ≥ 72.0`, and `C4 ≥ 225`. **KILL:** 18/20 or worse at a 2% trigger rate, or `1x < 71`.

### W12-Z02 · TEMPORAL-ΣΔ-MX: noise-shape MXFP8 activation error in token time to rescue `GDN_QUANT=mxfp8` (17/20 to 19/20)

**Hook.** MXFP8 rounding error in the activations that feed the GDN recurrence gets integrated over about `1/(1−α) ≈ 1,100` tokens. Quantize each token's projection input with first-order error feedback from the previous token. The error spectrum then has a zero at DC, exactly where the recurrence's gain peaks. This is a token-time ΣΔ on activations. It is not PINGPONG's alternating twin codings, LOOP-GAIN's or BIAS-INTEGRAL's weight-DC nulling, or the depth-wise and V-cache ΣΔ ideas.

**Math.** Per channel: `w_t = x_t − λ e_{t−1}`, `x̂_t = MX8(w_t)`, `e_t = x̂_t − w_t`. The injected noise is `n_t = e_t − λe_{t−1}`, with transfer `1 − λz^{−1}`. Because `W_v` is linear and time-invariant, `δv_t = W_v n_t` keeps the DC zero. Linearize with frozen `k`, `β`: `δS_t = αδS_{t−1} + β δv_t k^T`. Unshaped white noise gives `Var ∝ σ²/(1−α²) ≈ 556σ²` at `α = 0.9991`. With `λ = 1`, `Σα^j(e_{t−j} − e_{t−j−1}) = e_t − (1−α)Σα^j e_{t−j−1}`, so `Var = σ²[1 + (1−α)/(1+α)] ≈ σ²`. The theoretical ceiling is a 556× reduction. The real gain is capped by how much the carrier `β_t k_t` moves between tokens. Pick `λ_c ∈ [0, 1]` per channel from the measured lag-1 carrier correlation. Set `λ = 0` on paths that are not integrated (the q-only path), and keep `in_proj_ba` in BF16 as in Round C4. In a verify block, the K ≤ 16 rows are quantized serially per channel inside registers, at about 16 FMAs per element. Store `e` per row and carry `e_a` past the accepted prefix.

**Gain and budget.** The error buffer is `2048 × 36 × 4 B = 288 KiB`. There are no extra weight bytes. Speed should stay within 1% of `328.21 / 320.67` on the `<= 24 GiB` path, keeping its −0.92 GiB, and within 1% of `303.45` on `sm_120` FP8. The goal is to turn the 17/20 mxfp8 record into a certifiable one.

**Kill test (<30 m).** Minute 1–5 attribution: run weights-MX8/activations-BF16 and weights-BF16/activations-MX8 (emulated) on Hard-20 trajectories. **KILL** immediately if the activation part accounts for under 40% of logit-KL against BF16. **PASS:** state-error RMS after 4K tokens falls at least 3×, `Hard-20 ≥ 19/20` on `sm_120` FP8 and at least 18/20 on EXL3, and `1x ≥ 325` on `btree_512`. **KILL:** RMS falls less than 2×, or Hard-20 stays at 17/20 or below.

## 4. Decode Speed Moonshots (`1x` First, Plus Multi-Stream)

### W12-D01 · SHADOW-KFAC-DRAFTER: train the drafter online with idle tensor cores during memory-bound verification

**Hook.** A decode verify pass is memory-bound, so about 90% of tensor-core cycles sit idle. Use them to train a rank-64 adapter on DFlash2's last block. Supervision is free: the target's exact logits at every verified position. Each pass takes one K-FAC natural-gradient step. Output stays lossless, because verification is unchanged.

**Math.** Per pass, rows `i = 1..K` carry the target logits `z_i` that verification already produced and the drafter logits `p_i`. The loss is `L = Σ_i KL(softmax(z_i/T) ‖ softmax(p_i))` over the uint4-rerank top-64 plus one tail bucket. The adapter is `ΔW = BA` with `A ∈ R^{64×d}` and `B ∈ R^{d_o×64}` on the last block's output projection. K-FAC keeps EMA factors `Ā = E[aa^T]` and `G = E[δδ^T]` at decay 0.95. The update is `ΔW ← ΔW − η(G+λI)^{−1}∇_{ΔW}(Ā+λI)^{−1}`, with factors projected into the 64-dimensional adapter space and inverses refreshed every 16 passes. The update runs as a low-priority node after acceptance in the SWITCH graph and lands one pass late. W10-D02 is a vocabulary bias and NORM-NATGRAD updates the target's norms. This idea adapts the drafter's representation.

**Gain and budget.** Per pass, forward plus backward over K = 16 rows of a 50M-parameter block is about 4.8 GFLOP, roughly 12 µs on `sm_120`. Adapter traffic is about 0.5 MiB per pass, which is noise against roughly 1.5 GiB of pass bytes. Power rises by about 1–3 W against 11.5 W of headroom under the cap. The projection is +8–15% acceptance length on long code and agentic sessions. `sm_120` `1x`, stacked multiplicatively from `303.45` with splice (×1.0976), bias (×1.0378), and KFAC (×1.08–1.15), lands near 360–395. Spark goes from `68.55` to about 76–79. On its own this does not reach 606.8; it gets there only when stacked with W12-D02's byte lever.

**Kill test (<30 m).** Replay 64 sessions of 1,024 tokens (code plus agentic JSON), adapter on versus off, in A-B-B-A order. **PASS:** mean accepted length rises at least 6%, `1x C1` rises at least 4%, Hard-20 is unchanged, and power stays at or below 300 W. **KILL:** the acceptance gain is under 3%, or any session class loses more than 2% after 512 tokens.

### W12-D02 · TOPGATE-PLANE: EXL3 everywhere, plus an FP4 residual plane only for each row's top-gate expert

**Hook.** Both chips can hold EXL3-3090-v1 (2.633 bpw) plus a 4.25-bpw NVFP4 residual plane `W_fp8 − W_exl3` (128 GiB UMA on Spark, 96 GiB on `sm_120`). Read the residual only for the highest-gate expert of each verify row. The heaviest-weighted expert runs at about FP8 fidelity and the rest at EXL3, so expert bytes drop 2.7×.

**Math.** A pass reads all union experts `U(K)` at 2.633 bits, plus residuals for `U_top(K) ≤ K` distinct top-1 experts. With `U ≈ 45` and `U_top ≈ 5`, the effective rate is `2.633 + 4.25·5/45 ≈ 3.10` bits against FP8's 8.25, a ratio of 0.376. Pass bytes then scale as `(1 − f_e) + f_e·0.376`. The reconstruction for the top expert is `ŵ = ŵ_exl3 + Q_NVFP4(W_fp8 − ŵ_exl3)`. Verification rows must use the `rows ≥ 16` EXL3 path under ORDER-LOCK numerics, because of the MQ3A logprob-discrepancy history.

**Gain and budget.** Residual storage is `72G params × 4.25/8 ≈ 38 GB`. With 22 GiB of EXL3 and FP8 non-expert weights, the total is about 63 GB, which fits both chips with KV room left. It does not fit a 24 GiB card. With `f_e = 0.75` (measured in minute 1), bytes fall to 0.532×, a 1.88× ceiling. Spark goes from `68.55` to about 129 as a ceiling, or about 116 at 0.9 kernel efficiency, and about 125 when stacked with W12-D01, past `119.8`. `sm_120`: `303.45 × 1.88 × 0.9 ≈ 513`, and about 560–600 with D01 plus the live splice. That reaches 0.92–0.99× of `606.84` at 300 W, against Basalt's 511–529 W. Multi-stream gains should be similar, since union bytes dominate (`C8 862` rises to about 1,450 as a ceiling).

**Kill test (<30 m).** Minute 1: profile `f_e` and `U_top/U` on `sm_121`. **KILL** if `f_e < 0.55`. Then emulate quality on `sm_120` by swapping in residual-corrected top-1 experts. **PASS:** `Hard-20 ≥ 19/20`, exact `6/6+6/6`, top-1 agreement with FP8 at least 99.3%, and a Spark `1x` microbenchmark of at least 1.6× the FP8 pass. **KILL:** 18/20 or worse, or below 1.35×.

## 5. Prefill Speed Moonshots

### W12-P01 · CRPD: certified router pre-dispatch hides the MoE dispatch chain (`sm_120` at 300 W)

**Hook.** At `13.4K tok/s` the prefill runs at only about 25–30% of FP8 tensor throughput, and FUSE-FP4 bought nothing. Latency, not FLOPs, is the binding cost. Predict layer ℓ+1's routing while layer ℓ's experts run. Build the histograms, permutations, TMA descriptors, and token gathers ahead of time. Then patch the mispredicted pairs exactly.

**Math.** The predictor is `r̂_{ℓ+1} = topk(R_{ℓ+1}(h_ℓ + P_ℓ h_ℓ))`, where `P_ℓ` is a rank-64 drift map fit by least squares on calibration hidden states. Once the true `h_{ℓ+1}` arrives, compute the exact router `r_{ℓ+1}`. Pairs in `r ∩ r̂` keep their staged results. Pairs in `r̂ \ r` are computed and discarded. Pairs in `r \ r̂` go through a second small grouped GEMM, and the final combine uses only true pairs, so the result is bit-exact. If `T_disp` is the serialized dispatch-chain share of wall time, recall is ρ, and precision is π, then time scales as `1 − 0.75·T_disp + (1−π)·f_moe + (1−ρ)·f_moe·c_small`.

**Gain and budget.** VRAM is `48 × 2048 × 64 × 2 × 2 B ≈ 25 MiB`. With `T_disp = 0.15`, ρ = π = 0.9, and `f_moe = 0.55`, the net is about −7% time, roughly 14.4–15K tok/s at the same watts. Finishing sooner also cuts static joules per token. That is a partial step toward 22.1K, not the whole gap. On Spark it yields a similar 5–8%.

**Kill test (<30 m).** Run an Nsight trace of `PF16k` and sum the router, top-k, scan, permute, and inter-GEMM gaps. **KILL** if `T_disp < 8%`. Fit `P_ℓ` on 2K tokens and measure top-10 recall on held-out tokens. **PASS:** ρ ≥ 0.85 and an A-B-B-A prefill gain of at least 5% at max power ≤ 300 W with exact logits. **KILL:** recall below 0.75, or a gain under 2%.

### W12-P02 · ESC-SOC: extremum-seeking control of GB10's whole prefill operating point (`sm_121`)

**Hook.** GB10's GPU and Grace cores share one SoC power and memory budget. Spinning host threads and a static chunk size probably leave clock and bandwidth on the table. Continuously dither four knobs and climb the measured tok/s gradient with a model-free extremum-seeking controller. JOULE-TILE is offline tuning and MEMCLOCK-ARBITRAGE was one fixed guess. This is online, gradient-based, and SoC-wide.

**Math.** The knobs are `θ = (GPU clock cap, CPU power cap and core parking, chunk size C ∈ {4K, 8K, 16K}, SM split between GDN scan and MoE)`. Dither `θ_i(t) = θ̂_i + a_i sin(ω_i t)` with `ω = 0.5, 0.7, 0.9, 1.1 Hz` and `a_i = 3%`. The measured `J(t)` is tok/s from chunk completion timestamps. The controller high-passes J and demodulates, `ĝ_i = LPF[HPF(J)·sin(ω_i t)]`, then integrates `θ̂_i ← θ̂_i + k_i ĝ_i`. Discrete C uses a stochastic-approximation step on a dithered pair. Host orchestration moves onto a single pinned core, and the chunk loop runs inside CUDA graphs so the CPU sleeps.

**Gain and budget.** There are no bytes and no VRAM cost. If the GPU is power-throttled during prefill and Grace burns about 15–25 W idle-spinning, shifting that budget plus picking the right C and SM split is worth about +8–20%. `PF16k` would go from `4,426–4,523` to about 4,900–5,400. That narrows but does not close the gap to `6,839`. It also tells the kernel work which knob dominates.

**Kill test (<30 m).** Ten minutes of ESC on looping `PF16k` cold prefill, then a frozen-θ A-B-B-A against the stock configuration. **PASS:** at least 6% gain with identical logits. **KILL:** under 3%, or θ fails to converge (oscillation above 2× the dither amplitude after 300 s).

## 6. Extreme Long-Context and Lossless-KV Moonshots

### W12-L01 · TRELLIS-KV: QTIP bitshift-trellis quantization of the QSA KV cache at 4 bits

**Hook.** Scalar 4-bit codes, even Lloyd-Max after FWHT-16, sit about 3.9 dB below the rate-distortion bound for a Gaussian source. A bitshift trellis at the same 4 bits recovers about 3.4 dB of that. That is worth roughly 0.55 extra bits per element at zero extra bytes.

**Math.** Apply FWHT-16 incoherence to each head vector as today. Encode each vector with an `L = 12`, 4,096-state bitshift trellis at `k = 4` bits per element, the QTIP HYB/1MAD codebook, and a Viterbi search under squared error. Weight the V-side error by the expected attention leverage from the existing promotion statistics. Decoding is random-access per 16-element segment through the bitshift state, the same arithmetic as the EXL3 kernels. Distortion: scalar Lloyd-Max at 4 bits gives 20.2 dB SNR, the RD bound at R = 4 is 24.1 dB, and an L = 12 trellis reaches about 23.6 dB.

**Gain and budget.** Bytes are those of the current 4-bit path plus a 12-bit initial state per 256-element vector (+1.2%). That stays inside the `23.66 GiB @ 262K C4` envelope of `Opus W9-L01 m1`, plus about 0.3 GiB. Write-time Viterbi costs `4096 × 256 × 48 vectors ≈ 50M ops` per token. That is noise in decode and under 1 s across a 262K prefill on `sm_120`. Read-time dequant applies only to the QSA-selected 512 blocks. The target is `Hard-20 ≥ 19/20` at `C4@262K` inside 24 GiB, with `1x C1` within 2% of today.

**Kill test (<30 m).** On a cached 64K-token trajectory, encode the real K/V of all QSA layers offline and report per-head SNR versus FWHT-16 scalar. **Pre-PASS:** at least +2.5 dB median. Then run Hard-20 with the emulated trellis KV. **PASS:** at least 19/20, Hard Math 12/12, and peak at or below 24.0 GiB. **KILL:** under +1.5 dB, or 17/20 or below.

### W12-L02 · QK-GRAPH-8M: a query-trained navigable graph replaces the O(N) indexer scan at 8M tokens

**Hook.** At 8M tokens, the QSA indexer scan over about 125K blocks per query per layer becomes the decode bottleneck, and its keys alone outgrow small VRAM. Build a block-level navigable graph whose edges come from real query-to-key retrievals, not key-to-key neighbors. Run a beam search over PQ codes in VRAM. Fetch the top blocks' exact FP8 or W12-L01 KV from host memory or UMA.

**Math.** Nodes are 64-token blocks, each represented by its indexer key centroid and a 16-byte PQ code. Edges: for prefill queries sampled at stride 64, take the exact top-32 blocks under the indexer score and link each block to the others co-retrieved by the same query. Prune with Vamana's α-rule at degree R = 32. Search is a beam of width 64 with ADC distances, followed by exact indexer rescoring of the 4× over-fetched candidates. Audit: every 64 steps, one random layer runs the full scan. Recall of the indexer's top-512 below 0.98 rebuilds that layer's local edges. Positions use the certified RoPE scaling. Extrapolation beyond the needle-tested 982K is a separate gate.

**Gain and budget.** Per QSA layer and KV head: 125K × (16 B PQ + 128 B edges) = 18 MiB. Over 12 layers × 2 heads that is about 430 MiB of VRAM, plus a 32 MiB token tape and the GDN state. FP8 KV for 8M tokens is about 98 GB host-side on `sm_120`. Stacked with W12-L01 at 4 bits it is about 49 GB, which fits Spark's UMA next to 22 GiB of EXL3 weights. Each step fetches about 32 blocks × 64 tokens × 512 B × 2 per head: roughly 0.17 ms over PCIe 5, and zero-copy on GB10. Indexer cost drops from O(125K) to about 1.5K node visits per layer, so `1x` decode at 8M stays within about 1.5× of the 1M speed instead of collapsing.

**Kill test (<30 m).** Build the graph for one 2M-token synthetic haystack (planted needles at 10 depths, `sm_120`, host KV). **PASS:** at least 0.98 recall of the indexer top-512, 10/10 needles exact, and per-step indexer time at most 0.15× the full scan. **KILL:** recall under 0.95, or any needle miss that the audit does not catch.

## Run Order

1. **W12-Z02** minute-1 attribution (5 min). It either dies cheaply or rescues the `<= 24 GiB` `1x` record.
2. **W12-D02** minute-1 `f_e` profile on `sm_121`. It is the only proposal here with a credible path past both `119.8` and about 0.95× of `606.84`.
3. **W12-L01** offline SNR on cached KV, which needs no new kernel to falsify.
4. **W12-Z01** spike-hypothesis check on the two failing Hard-20 items.