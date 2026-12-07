# Wave 14: Far-Out Moonshots (`W14-...`)

**Evidence boundary.** These are 14 proposals with no new silicon measurements. Every `1x` reference uses the supplied ground truth: **`331.63` tok/s** (`sm_120`, `<= 300 W`, `C1 @ 1024`) and **`70.66` tok/s** (Spark `sm_121`). Speed figures are design points derived from stated assumptions. Each one is paired with a kill bar that can reject it in under 30 minutes. I screened every mechanism against the 933 exclusions. Where a mechanism comes close to a prior one, a "Distinct from" line names the separating idea.

**Suggested first GPU slots:**
- `W14-P01`: its minute-1 FP4-rate microbench decides the whole prefill branch.
- `W14-Z01`: it has the cheapest kill test and protects the `328.21` record.
- `W14-Q01`: its residual-energy kill test takes 10 minutes and is decisive.

---

## 1. Far-Out Universal Wildcard Moonshots

### W14-U01 · `PDR-LEMMA`: the model as the lemma oracle inside IC3/property-directed reachability

**Hook.** The model writes a loop and then proposes the invariants that prove it. An SMT solver checks each lemma for relative inductiveness. Rejected lemmas come back as concrete counterexamples-to-induction (CTIs), which give the model compact and exact feedback.

**Math / algorithm.**
- The program is encoded as a transition system `(I, T, P)` with frames `F_0 = I ⊆ F_1 ⊆ … ⊆ F_k`.
- A proof obligation is a cube `s ⊨ F_k ∧ ¬P`.
- The model receives `s` as a concrete variable assignment. It emits at most 4 candidate clauses, constrained by a grammar.
- A lemma `ℓ` is accepted iff `F_{i-1} ∧ ℓ ∧ T ⇒ ℓ'` and `s ⊭ ℓ`.
- Generalization uses MIC literal-dropping in an order the model chooses.
- The run stops when `F_i = F_{i+1}`, which is a proof, or when a concrete trace reaches `¬P`. That trace becomes a failing test fed back to the model.

**Distinct from** `ČECH-REPAIR` and `WP-PINPOINT`. Those repair or localize. This one synthesizes inductive strengthenings inside a complete model-checking loop.

**Gain and budget.**
- `1x` is unchanged (`331.63 / 70.66`).
- Target metric: verified-correct programs per GPU-hour on loop-heavy code.
- Cost per CTI is about 50–200 tokens. A proof takes about 10–40 CTIs. Each solver query takes 0.1–2 s on CPU. VRAM cost is zero.

**Kill test (<30 min).**
- Run 40 loop-heavy problems with reference specifications, at an equal token budget against best-of-n with tests.
- **PASS:** verified pass rate rises by at least 15 points absolute.
- **KILL:** the gain is below 5 points, or the median CTI loop exceeds 12 rounds.

### W14-U02 · `PUTINAR-SOS`: sum-of-squares witnesses for every inequality step

**Hook.** When the model claims an inequality, it sketches a Positivstellensatz certificate. A small SDP either certifies the claim exactly or returns a numeric counterexample.

**Math / algorithm.**
- The claim is `f(x) ≥ 0` on `K = {g_j(x) ≥ 0}`.
- Putinar's theorem gives `f = σ_0 + Σ_j σ_j g_j` with `σ = m_d(x)^T Q m_d(x)` and `Q ⪰ 0`.
- The model emits the monomial support and the multiplier degrees `d`.
- For `n ≤ 4` and `d ≤ 3`, the Gram blocks are at most `35×35`. Clarabel solves them on CPU.
- Peyrl–Parrilo rounding turns the numeric solution into an exact rational certificate.
- If the SDP is infeasible, the dual moment matrix gives a near-minimizer `x*`. That point goes back to the model as a counterexample.

**Distinct from** `STURM-PRS` (univariate), `FARKAS-IIS` (linear), and `HC4-KRAWCZYK` (interval). This idea covers nonlinear, multivariate polynomial certificates.

**Gain and budget.**
- `1x` is unchanged.
- Cost: under 0.2 s CPU per check and 100–300 extra tokens per claim.
- Target: inequality and optimization items in AIME/olympiad-style sets and in Hard-20 Math.

**Kill test (<30 min).**
- Run 60 inequality claims in a mix of true and false.
- **PASS:** certificates for at least 50% of true claims, counterexamples for at least 80% of false claims, and end-to-end accuracy +10 points at equal tokens.
- **KILL:** fewer than 25% of true claims certified.

### W14-U03 · `OGY-ESCAPE`: chaos control for reasoning limit cycles

**Hook.** A runaway repetition loop is a stable limit cycle in hidden-state space. The Ott–Grebogi–Yorke method exits that cycle with the smallest possible one-step nudge along its least-stable direction. It replaces blunt repetition penalties.

**Math / algorithm.**
- **Poincaré section.** The final-layer hidden state `h_t` is projected to a 64-d PCA basis whenever the anchor token of a detected period-`p` cycle recurs.
- **Return map.** Fit `h_{n+1} - h* ≈ J (h_n - h*)` by rank-8 least squares over at least 6 returns. The Floquet multipliers are `λ = eig(J)`. The cycle counts as locked when `max|λ| < 1` holds for 3 consecutive returns.
- **Control.** Take the eigenvector `u` of the largest `|λ|`. Measure the control gain `w = ∂h/∂b` for a logit bias `b` on the top non-cycle token, using one finite-difference decode step. Apply `b = r / |u^T w|` for exactly one step, where `r` is the basin radius estimated from the return scatter.

**Distinct from** `CUTOFF-HALT` and `PERSIST-HOMOLOGY-LOOP`. Those detect loops or stop generation. This idea steers out of the loop with a minimum-norm intervention.

**Gain and budget.**
- `1x` costs one extra decode step per intervention, which is under 0.5% when loops are rare.
- PCA basis: `64 × 2048 bf16 = 256 KB`. Projection cost: 131K FLOP per token.
- Quality target: fewer runaway-length failures in long Hard-20 thinking.

**Kill test (<30 min).**
- Run 200 long math/code generations at a 32K budget.
- **PASS:** loop incidence drops by at least 50%, accuracy is not lower, and zero Hard-20 regressions.
- **KILL:** loop reduction below 25%, or any Hard-20 flip.

### W14-U04 · `TRACE-JIT`: a tracing JIT for agent token streams

**Hook.** Agent loops re-emit near-identical tool-call scaffolding. A tracing JIT records hot traces with holes bound to fields of the latest tool result. It emits a whole instantiated trace as one draft. One parallel verify pass accepts that draft exactly, and a side exit catches any divergence.

**Math / algorithm.**
- A trace is `τ = t_1 … h_j … t_m`, where each hole `h_j` is bound to a JSONPath into the most recent tool output.
- A trace becomes hot after 3 hits.
- **Guard:** the trailing `n` tokens match the trace head, and every bound field exists.
- **On entry:** instantiate up to 128 tokens and verify them as one draft block.
- **Acceptance:** accept the longest greedy-exact prefix.
- **Side exit:** at the first mismatch, return to normal DFlash2 decoding. Blacklist a trace whose bail-out rate exceeds 50%.

**Distinct from** suffix lookup and prompt lookup. The holes are filled with values that never appeared in context before the tool returned.

**Gain and budget.**
- `1x` C1 prose is unchanged because the guard never fires.
- Design point: 40% of agentic tokens come from traces at 85% acceptance. That gives Agentic GEO_JSON `717.9 → ~970` on `sm_120` and `164.1 → ~220` on Spark.
- A 128-row verify pass reads nearly the full expert union once, about 1.5–2.5× a normal pass. That cost is amortized over roughly 100 accepted tokens.

**Kill test (<30 min).**
- Replay 50 recorded agent sessions.
- **PASS:** at least 25% of tokens are trace-emitted with at least 80% acceptance, agentic tok/s improves by at least 20%, and outputs are byte-identical.
- **KILL:** fewer than 10% of tokens are trace-emitted, or the speed gain is below 5%.

---

## 2. Radical Quantization and Ultra-Small Sizing Moonshots

### W14-Q01 · `HOLONOMY-TRANSPORT`: code each expert bank as the previous layer's bank, carried across by an orthogonal connection

**Hook.** Store the base layer once at 2.2 bpw. Every later layer stores only how the bank rotates, as compact Householder transports, plus a small trellis residual.

**Math / algorithm.**
- **Model:** `W_{ℓ,e} ≈ R_ℓ · Ŵ_{ℓ-1, π_ℓ(e)} · S_ℓ + Δ_{ℓ,e}`, where `Ŵ` is the decoded previous bank. This closed loop prevents chain drift.
- **Matching:** `π_ℓ` comes from a Hungarian assignment on output CKA over calibration data.
- **Transports:** `R_ℓ` and `S_ℓ` are each a product of 64 Householder reflectors, at `64·d·2 B = 256 KB` for `d = 2048`. They are fit by alternating Hessian-whitened orthogonal Procrustes: `max tr(R^T H^{1/2} W_ℓ S^T Ŵ_{ℓ-1}^T H^{1/2})`.
- **Residual:** `Δ` is coded with the existing EXL3 trellis. The `CB_MCG` table is unchanged and there is no rank-256 folding.
- **Rate:** `b ≈ b_Δ + 0.003`. The idea is viable only if the whitened residual ratio `ρ = ‖Δ‖_H / ‖W‖_H ≤ 0.35`. Then `b_Δ ≈ 2.2 − log2(1/ρ) ≈ 0.7`, and the blended rate across 48 layers lands in **1.2–1.5 bpw**.

**Gain and budget.**
- At 1.5 bpw the body is `22.11 · 1.5/2.633 = 12.6 GiB`, which fits a 16 GiB card with KV room.
- Expert bytes fall 43% against 2.633 bpw. On the bandwidth-bound EXL3 path, `1x` could improve by up to about 1.6×, minus the transport cost.
- Transport cost is `2·64·d` FLOP per expert per token, which is trivial.
- Fidelity targets: `KL < 0.0151`, AIME25 at or above 28/30, and above 99.6% of GSQ-RCO.

**Kill test (<30 min).**
- Take two adjacent layers.
- Minutes 1–10: compute `ρ` after Procrustes and Hungarian matching. **KILL** if the median `ρ > 0.6`, meaning the banks are unrelated. This is the expected failure mode, so the test runs first.
- Otherwise, code the second layer at 1.5 bpw. **PASS:** block-level teacher-forced KL at most 1.3× EXL3-v1 while using 57% of its bytes.

### W14-Q02 · `SOFT-VITERBI-ANNEAL`: train the trellis path against end-to-end KL through a relaxed dynamic program

**Hook.** Replace Viterbi's hard minimum with a temperature-annealed soft minimum. KL gradients from the quantized model's own reasoning traces then flow into the choice of trellis path. The final hardening produces an ordinary EXL3 file.

**Math / algorithm.**
- **Hard encode:** `argmin_path Σ_t (w_t − c(s_t))²` over states `s_t ∈ {0..2^L−1}`, with the emission table `c(·)` fixed.
- **Soft encode:** `p_τ(path) ∝ exp(−cost/τ)`. A log-semiring forward-backward pass over a beam of 256 pruned states per step gives `ŵ_t = E_τ[c(s_t)]`, following Mensch–Blondel smoothed DP.
- **Trainable tilts:** one fp16 tilt `θ_t` per weight exists during training only, and is discarded after. The tilted cost is `(w_t + θ_t − c(s_t))²`.
- **Loss:** `KL(teacher ‖ student)` on on-policy CoT generated by the student.
- **Schedule:** anneal `τ` from 1 to 0.01 over 300 steps, then run a final hard Viterbi on the tilted targets.
- The decode format is byte-identical to EXL3, so no kernel changes.

**Distinct from** `NEWTON-VITERBI`, which takes projected Newton steps with an exact encoder, and `DAGGER-QUANT`, which tunes continuous parameters. This idea differentiates through the path-selection DP itself.

**Gain and budget.**
- Target: `KL ≤ 0.0151` at **2.0 bpw**, with a 16.8 GiB body. That is 24% fewer expert bytes than v1.
- On the bandwidth-bound EXL3 path, `1x` could rise by up to about 1.25× from `290.45` on `sm_120`.
- Training cost: about 10 GPU-minutes per layer.

**Kill test (<30 min).**
- One block at 2.0 bpw. The rest of the model stays in BF16. Compare full-vocabulary teacher-forced KL against hard Viterbi.
- **PASS:** KL drops by at least 25%.
- **KILL:** KL drops by less than 10%, or hardening throws away more than half of the soft-path gain.

---

## 3. Failed-Run Zombie-Synergy and Zero-Drift Rescues

### W14-Z01 · `RESIDUAL-ECHO`: rescue `GDN_QUANT=mxfp8` (`328.21` record, 17/20 → 19/20)

**Hook.** The MXFP8 activation rounding residual is known exactly at the moment of rounding. Sending it through a rank-16 echo of the projection cancels the part of the error that the weight actually amplifies.

**Math / algorithm.**
- **Error source:** `x̂ = Q_mx(x)` and `e = x − x̂`, which is exact and sits in registers. The output error is `W e`.
- **Covariance:** `Σ_e` is block-diagonal, with entries `(2^{E_b}Δ)²/12` set by the shared exponents. This idea uses its calibration average.
- **Optimal echo:** `A B^T = argmin_{rank r} E‖W e − A B^T e‖²`. With the SVD `W Σ_e^{1/2} = UΣV^T`, this gives `A = U_r Σ_r` and `B^T = V_r^T Σ_e^{−1/2}`.
- **Corrected output:** `y = W_mx x̂ + A (B^T e)`.
- **Captured fraction:** `Σ_{i≤r} σ_i² / ‖W Σ_e^{1/2}‖_F²`.

**Distinct from** `OUT_COMP=2`, the SVD weight-error fixes, `DECAY-PATH-EXEMPT`, `TEMPORAL-ΣΔ-MX`, and `POLELOCK`. This idea cancels the activation-side error with exact runtime input.

**Gain and budget.**
- Five GDN projections at `r = 16` cost about `196 KB` each, so `5 × 30 layers ≈ 29 MB` per token.
- On `sm_120` that adds about `16 µs` against a `3.05 ms` token, or 0.5%. **`1x` drops from `328.21` to at least `326`.**
- On Spark the overhead is 0.75%. Extra FLOPs are negligible.

**Kill test (<30 min).**
- Minute 1: measure the `r = 16` captured fraction on 5 GDN layers. **KILL** if it is below 35%.
- Then run KLD and Hard-20.
- **PASS:** at least 19/20 with `1x ≥ 325`.
- **KILL:** still 17/20.

### W14-Z02 · `NUISANCE-NULL-ROUTER`: rescue `W12-NEON-07` (`80.75` Spark `1x`, 16/20)

**Hook.** The fast path flips experts because its hidden-state error points along directions the router listens to. Null exactly those directions, the ones where error power exceeds signal power. This is MVDR-style interference cancellation applied to the router input.

**Math / algorithm.**
- Offline, on on-policy calibration tokens, compute `ε = h_fast − h_ref`, its covariance `Σ_ε`, and the signal covariance `Σ_h`.
- **Boundary subspace:** `D = PCA_{≤64}{ r_i − r_j }` over boundary pairs at ranks 7–10.
- **Generalized eigenproblem inside D:** `Σ_ε v = λ Σ_h v`. The null set is `N = { v : λ > λ* }`.
- **Router input:** `z = R (I − V_N W_N^T) h`, with an oblique projector that preserves the complement.
- `λ*` is chosen by minimizing the held-out top-8 flip rate. Each nulled direction removes noise in proportion to its `λ`.

**Distinct from** `ROUTER-SPAN-DIAG` (a diagonal), `JL-SENTINEL` (a certificate plus fallback), and `MARGIN-GAIN-LOCK`. This idea projects out a subspace with no runtime fallback.

**Gain and budget.**
- Cost per layer: rank `k ≤ 16`, `2·16·2048` FLOP, and 64 KB of storage.
- **`1x` stays at `80.75`**, with a cost under 0.2%.

**Kill test (<30 min).**
- Measure the top-8 set flip rate over 2K tokens. **KILL** if it falls by less than 40%.
- Then run Hard-20 on Spark.
- **PASS:** at least 19/20 with `1x ≥ 80.0`.
- **KILL:** 17/20 or worse.

---

## 4. Decode Speed Moonshots (`1x` First)

### W14-D01 · `SIMHASH-RECALL-DRAFT`: hidden states that echo the past propose what followed last time

**Hook.** Every verified row already produces a final hidden state. Hash it. When the present hidden state echoes a past one, propose the tokens that followed that past position as a second draft branch. This catches repeats that token n-grams miss, such as renamed variables and whitespace drift.

**Math / algorithm.**
- **Hash:** `s_t = sign(G h_t) ∈ {0,1}^64`, with `G` fixed Gaussian (`64×2048 bf16`).
- **Table:** a GPU multi-probe table with 4 bands × 16 bits.
- **Candidates:** for the last accepted row, positions within Hamming distance 6. Pick the one with the longest trailing-token agreement and propose `tokens[p+1 : p+17]`.
- **Verify tree:** the DFlash2 block (16 rows) plus the recall branch (16 rows), sharing a root. Accept the longest exact match.
- When there is no candidate, the branch is skipped, so prose cost is zero.

**Gain and budget.**
- Design point on code: the branch fires on 35% of passes and adds 4.6 accepted tokens when it fires.
- The extra verify rows raise union bytes by about 1.3× on those passes only.
- **`sm_120` `1x` on code: `331.63 → ~370` (+12%).** Spark FP8: `70.66 → ~79`.
- This contributes toward the `226`-code bar alongside the EXL3 path.
- Memory: 12 B per token, or 12 MB at 1M tokens.

**Kill test (<30 min).**
- Replay 30 code-editing sessions.
- **PASS:** branch hit rate at least 25%, at least +3 accepted tokens per hit, and net `1x` at least +6% on `sm_120`.
- **KILL:** net gain below 2%, or branch acceptance below 30%.

### W14-D02 · `DINKELBACH-TREE`: shape the draft tree by the exact tokens-per-byte ratio (Spark first)

**Hook.** On a 273 GB/s Spark, union bytes set the speed. Choose the draft tree that maximizes expected accepted tokens divided by the bytes its predicted expert union will actually pull, solved as a fractional program.

**Math / algorithm.**
- **Expected acceptance:** `A(T) = Σ_{v∈T} a_v`, with isotonic-calibrated path probabilities and `T` prefix-closed.
- **Cost:** `C(T) = t_0 + [B_dense + Σ_ℓ |∪_{v∈T} Ê_ℓ(v)| · b_exp] / BW`. Here `Ê` comes from a rank-64 router predictor on drafter hidden states.
- **Dinkelbach outer loop:** `λ_{k+1} = A(T_k) / C(T_k)`.
- **Inner step:** a greedy, prefix-closed maximization of `A − λC`, with a marginal-ratio rule over 64 or fewer candidate nodes. It converges in 3–4 iterations.

**Distinct from** `Y-Trident` (a fixed 12-branch budget) and `UNION-ELASTIC` (truncating a chain). This idea finds the ratio-optimal tree shape.

**Gain and budget.**
- Design point: an 18% smaller union at equal `A`.
- **Spark FP8 `1x`: `70.66 → ~84`.** The EXL3 path gains +15–20%, toward the `91`-prose bar.
- `sm_120`: `331.63 → ~360`.
- The solver takes under `30 µs` per pass.

**Kill test (<30 min).**
- Offline, on 500 logged passes with true routes: **PASS** if `A/C` improves by at least 12% over linear `K=16`.
- Live on Spark: **PASS** if `1x` improves by at least 7%.
- **KILL:** realized `C` exceeds predicted `C` by more than 15%, or the net gain is below 3%.

---

## 5. Prefill Speed Moonshots

### W14-P01 · `SPECTRAL-SPLIT-A4`: run W4A4 only on a small-norm residual, keep the dominant low-rank part at A8

**Hook.** Activation rounding error is harmless when it multiplies a small operator. Split each expert into a low-rank head on the FP8 path and a residual with `‖R‖ ≤ 0.25‖W‖` on the native FP4×FP4 path.

**Math / algorithm.**
- **Split:** `W = U_r V_r^T + R`. Pick `r` per expert so that `‖R‖_{2,H} ≤ 0.25‖W‖_{2,H}`.
- **Prefill output:** `Y = (X_8 U_r) V_r^T + X_4 R_4`. The first term uses FP8 `mma.sync`. The second uses `kind::mxf4nvf4` with NVFP4 block-16 scales. It does not use `mxf8f6f4`, which measured `1.000×`.
- **Error:** `(X − X_4) R + X_4 (R − R_4)`. Activation error is scaled by about 0.25 compared with full A4. That is the canceling mechanism behind the `0.232` `rel_err` failure.
- **Time:** `t ∝ r(d+n)/(dn) + 1/ρ_4`. With `r = 64`, `d = 2048`, `n = 768`: `0.115 + 1/ρ_4`.

**Gain and budget.**
- If `ρ_4 = 2.0`, MoE GEMM time scales to 0.615, a 1.63× speedup. At a 55% MoE share, prefill speeds up 1.27×.
- **`sm_120` PF16k: `13,437 → ~17,100`.** Spark: `4,445 → ~5,650`.
- This stacks with the pending end-to-end `C=64` WY integration. It does not close `30.8K` alone, and I am stating that plainly.
- Storage: rank-64 factors add about 0.6 GiB.

**Kill test (<30 min).**
- Minutes 1–5: microbench `kind::mxf4nvf4` against FP8 `m16n8k32` on `sm_120` at 300 W. **KILL** if the ratio is below 1.6×.
- Then one MoE layer.
- **PASS:** expert-output `rel_err ≤ 0.02` and PF16k at least +15%.
- **KILL** otherwise.

### W14-P02 · `TRANSFER-CACHE`: GDN is affine in its state, so a re-read document becomes one cached matrix

**Hook.** Over a fixed token block, the delta rule maps `S_start` to `S_end` affinely. Cache the transfer `(M, N)` and RoPE-re-rotate the block's KV. Re-ingesting a document then costs one matmul per head instead of a scan.

**Math / algorithm.**
- **Transfer:** `S_end = S_start M + N`, with `M = Π_t α_t (I − β_t k_t k_t^T)` and `N` accumulated alongside. Cache them per head and GDN layer, keyed by the token hash plus a boundary-hidden summary.
- **QSA keys:** `K' = R(Δpos) K`, which is exact for a position shift. Values are reused as-is.
- **Drift guard:** recompute the first 32 tokens of the block fully. If per-layer cosine falls below 0.995, recompute the highest-drift tokens selectively or run a full prefill.

**Gain and budget.**
- Cold PF16k is unchanged at `13,437` and `4,445`. This idea does not close the cold-raw gap.
- Re-ingesting a 64K-token block drops from 4.8 s to about 0.3 s on `sm_120`. That gives about 200K tok/s effective on reused spans, and about 3× more on Spark.
- Storage: 64 KB per head per layer, about 30 MB per block regardless of length.

**Kill test (<30 min).**
- Run 20 agent sessions that re-read files.
- **PASS:** greedy next-256-token exact match on at least 95% of turns, and turn latency down at least 30%.
- **KILL:** exact match below 85%.

---

## 6. Extreme Long-Context and Lossless-KV Moonshots

### W14-L01 · `GHOST-TOKEN`: one solved compensation token per sealed page (`W9-L01 mask=1 + sealkv3`, 18/20 → 19/20)

**Hook.** When a 64-token page is sealed, its exact K/V still exist. Solve for one FP8 ghost token whose key, bias, and value make attention to the quantized page reproduce the exact page's output for recent queries.

**Math / algorithm.**
- Let `Z(q) = Σ e^{q·k_i}` and `o(q) = Σ e^{q·k_i} v_i / Z`, with quantized counterparts `Ẑ_0` and `ô_0`.
- **Ghost key:** `k_g = k̄_P`, the page's mean exact key.
- **Ghost bias:** `b_g = log mean_q [(Z − Ẑ_0)^+ e^{−q·k̄_P}]`. The ghost is omitted when the deficit is negative.
- **Ghost value:** `v_g` solves the closed-form weighted least squares `min_v Σ_q ‖(Ẑ_0 ô_0 + w_g v)/(Ẑ_0 + w_g) − o(q)‖²`, with `w_g = e^{q·k_g + b_g}`.
- The queries are the last 64 queries of the head at seal time.

**Distinct from** `LOGNORMAL-DEBIAS` (per-token score bias) and `CARATHEODORY-KV` (a coreset that replaces tokens). This idea adds an error-absorbing pseudo-token and keeps every native token.

**Gain and budget.**
- Cost: about 4 B per token per head in FP8, about 0.10 GiB at `C4@262K`.
- That fits only from the `23.63` GiB configuration, reaching `23.73`. Attention entries grow 1.6%.
- **`1x` C1 stays at or above `288`.**

**Kill test (<30 min).**
- Run `C4@262K` with the 255K needle and Hard-20.
- **PASS:** 19/20, needle pass, at most 24.0 GiB, and `1x ≥ 288`.
- **KILL:** still 18/20, or memory above 24.0 GiB.

### W14-L02 · `CUSUM-BISECT`: ask the stored GDN snapshots whether they know the question, then bisect on the jump

**Hook.** A needle's write shows up as a step in the GDN read response at the first checkpoint after insertion, even if later decay fades it. Bisect on that step to find the 64K-token window, then re-prefill only that window exactly.

**Math / algorithm.**
- **Checkpoints:** host checkpoints every 64K tokens, rank-16 per head (`S ≈ AB^T`, 8 KB). That is 3.75 MB per checkpoint, or 480 MB of host memory at 8M tokens.
- **Probe:** build `q` by passing the question's hidden states through each GDN layer's own k-projection. Read `r_j = S^{(j)} q`.
- **Detection:** run CUSUM over `‖r_j − r_{j−1}‖` projected on the answer-value direction. Take the top-3 jump windows.
- **Exact recovery:** re-prefill those windows plus 4K tokens of preceding context. Answer with exact attention over that KV.

**Gain and budget.**
- 8M tokens of context fit with VRAM for the weights plus about 204K tokens of KV.
- One-time cost per question: about 16 s re-prefill on `sm_120` and about 48 s on Spark.
- **After that, `1x` runs at short-context speed (`~331 / ~70`).** The token tape uses 32 MB of host memory.

**Kill test (<30 min).**
- Plant 20 needles in an 8M haystack, including paraphrased question keys.
- **PASS:** the needle window is in the top-3 for at least 18/20, and at least 17/20 answers are exact.
- **KILL:** 12/20 or fewer localized, which would mean the state reads are too entangled.