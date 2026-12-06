# Wave 6: 14 new ideas (W6-U01 to W6-L02)

Every gain below is a projection that the lab has not measured yet. Each idea has a kill test with a numeric PASS/KILL bar, and those tests are what turn a projection into a result. I assumed two model facts from the lab's numbers: about 1.0 MiB per expert per layer at `2.633 bpw` (this follows from the `10.04 GiB` MoE disk size), and a block-level QSA indexer (this follows from the "512-block pick"). If either is wrong, rescale the byte budgets.

---

## 1. Universal Wildcard Moonshots (B=1, union-safe, any open LLM)

### W6-U01 · `AMS-SPLIT`: rare-event cloning for hard reasoning, run sequentially

**Hook.** Nuclear physics estimates rare events by copying only the trajectories that climbed highest and discarding the rest. This idea does the same for hard reasoning at `B=1`. It copies GDN state snapshots instead of particles, so a 1%-success problem stops costing 100 full rollouts.

**Mechanism (Adaptive Multilevel Splitting, Cérou-Guyader / Bréhier 2016).**
- Define an external score `S(prefix)`, with "levels" at checkable milestones:
  - code: count of completed functions that pass their own doctests;
  - math: count of consecutive steps that a sympy checker verifies;
  - agentic work: count of successful tool calls.
- Run `K=4` trajectories one after another. Snapshot each one every time it crosses a new level. A snapshot holds:
  - the GDN state (`BFP15`, 30 MiB);
  - copy-on-write refcounts on the QSA FP8 KV pages;
  - the DFlash2 2048-token ring.
- Loop:
  1. Kill the trajectory whose best level is lowest, `L_min`.
  2. Pick a surviving trajectory uniformly at random.
  3. Restore it from its first snapshot above `L_min` and continue with a fresh RNG.
  4. Repeat until every trajectory reaches the terminal level or the budget runs out.
- The success estimator `p_hat = (1 - 1/K)^{iters} * (successes/K)` is unbiased. This gives a calibrated confidence for free.
- Only one stream decodes at any moment, so the union stays at `|U|=8`. The snapshots are copies of state, not parallel compute.

**Budget.**

| | `sm_120` @ 300 W | `sm_121` GB10 |
|---|---|---|
| Snapshot copy | 30 MiB / 1.79 TB/s ≈ 17 µs | ≈ 110 µs |
| Snapshot store (4 traj × 6 levels) | 0.7 GiB VRAM | 0.7 GiB UMA |
| Expected gain | 3-6x fewer tokens to first success when p ≈ 1-5% | same ratio, so the gain matters more on the slower box |

Watts are unchanged: the method spends the same token budget, but on better trajectories.

**Distinct from:** FORK-AT-ENTROPY (branches by entropy, not by externally scored level), REPLICA-SWAP/PARISI (temperature ladders), CDCL backjumping (learns clauses). Here, kill/clone by level rank is the whole algorithm.

**30-min kill test.** Use 40 problems: 20 multi-function LiveCodeBench-hard and 20 MATH-L5 with a sympy step checker, at 24K tokens per problem (about 1M tokens on server1). Compare AMS-SPLIT (K=4) against sequential best-of-n at identical token budget.
- **PASS:** at least +6 problems solved, with wall clock within 10%.
- **KILL:** fewer than +2 problems, or Spearman(max level, final success) < 0.3. That second condition means the levels are being gamed.

---

### W6-U02 · `LLL-AIDED`: rounding in a lattice-reduced basis

**Hook.** MIMO receivers get near-maximum-likelihood detection by LLL-reducing the channel basis before they round. GPTQ/LDLQ is Babai nearest-plane rounding in the original basis. This idea reduces the Hessian lattice first. The codebook stays the same lattice; only the rounding gets closer to the true closest point.

**Mechanism.**
- For a weight row `w`, the quantization problem is a closest-vector problem: choose `k ∈ Z^n` to minimize `(w - Δk)^T H (w - Δk)`, with `H = E[xx^T]`.
- LDLQ error per row is about `(Δ²/12)·Σ D_ii`, where `H = LDL^T`.
- Apply a unimodular change of variables `k = U z` with `U ∈ Z^{n×n}`, `det U = ±1`:
  - LLL-reduce (δ=0.99) the basis `H^{1/2}` to get `U`;
  - `Π D'_ii = Π D_ii` stays invariant, because the determinant is preserved;
  - LLL balances the `D'_ii`, which lowers `Σ D'_ii` (AM-GM);
  - run LDLQ or the trellis on `z` with `H' = U^T H U`.
- Runtime: `ŵ^T x = Δ z^T (U^T x)`. Restrict `U` to at most 2 size-reduction operations per column, `x_i ← x_i - c·x_j` with `c ∈ {±1,±2}`. That makes `x' = U^T x` cost 2 FMAs per element, and it fuses into the existing Hadamard prologue.
- Clamping `z` to the trellis range turns the scalar grid into a skewed lattice. It gains effective range along correlated directions at zero bits.
- Apply it only where the input is shared: gate/up (one `x` per token per layer), GDN `in_proj` (non-Tier-0 parts), and QKV. Per-expert down_proj is excluded, so metadata stays at about 16 KiB per layer.

**Budget.**

| | `sm_120` | `sm_121` |
|---|---|---|
| Runtime | +4K FMA per token per linear, < 0.5% | < 0.5% |
| VRAM | about 1 MiB total | about 1 MiB |
| Projected quality | 0.2-0.6 dB proxy MSE, about 0.03-0.10 bpw-equivalent | same |

**Distinct from:** incoherence processing (orthogonal, not integer), Hermitian-A, and SHARED-LEFT (subspace sharing). This is an integer basis change of the rounding lattice.

**30-min kill test.** Take gate/up for layers 8-15 at the EXL3 2.0-bpw trellis, with and without `U`.
- **PASS:** at least 0.25 dB Hessian-weighted proxy gain, and whole-model KL at 2.633 bpw ≤ 0.0139 (down from 0.0151).
- **KILL:** less than 0.1 dB, or KL inside run-to-run noise.

---

### W6-U03 · `HOPFIELD-PROOF`: kinetic proofreading with the drafter as the second checker

**Hook.** Biology reaches error rates far below what one discrimination step allows by checking twice with independent mechanisms (Hopfield 1974). The DFlash2/MTP drafter was trained on BF16 behavior and already runs, so it works as a free independent second checker. The scheme pays for higher precision only where the quantized target and the drafter disagree on a thin margin.

**Mechanism.**
- At verify position `j`, take the quantized top-2 margin `m_j = z_q(1) - z_q(2)` and the drafter's top-1 candidate `d_j`, valid when every earlier position in the block was accepted.
- Flip risk: `r_j = 1[argmax z_q ≠ d_j] · Φ(-m_j / σ_q)`, where `σ_q` is the quantization logit-noise std calibrated per token class.
- **Drift-plus-penalty governor (Neely Lyapunov optimization):**
  - virtual queue `Q_{t+1} = max(Q_t + e_t - ρ, 0)`;
  - escalate (`e_t = 1`) when `V·r_t > Q_t`;
  - this guarantees a time-average escalation rate ≤ ρ, and captures risk within `O(1/V)` of the optimum.
- An escalation recomputes position `j` from its layer-`L_e` hidden state with a higher-precision tail:
  - Spark: FP8 copy of the last 8 layers plus FP8 `lm_head`;
  - 3090: FP8 `lm_head` plus BF16 final norm.
- If the token changes, that position is treated as a rejection.
- The decision depends only on per-row scalars, so the `rows=1 == rows>=16` invariance holds.
- Error math: an undetected flip needs the quantized target to be wrong AND either the drafter to agree with the wrong token (about 0.10-0.20 mass at thin margins) or a large margin. So the flip rate drops from ε to about 0.15-0.3 ε.
- It is universal: any LLM with an MTP or EAGLE head (DeepSeek, GLM, Qwen, MiniMax) supplies the second checker.

**Budget (ρ = 3%).**

| | `sm_120` @ 300 W | `sm_121` GB10 |
|---|---|---|
| Escalation cost | 8 layers × ~30 MB FP8 ≈ 0.13 ms | ≈ 0.9 ms |
| Average overhead | ≈ 1-2% tok/s | ≈ 2-4% tok/s |
| Extra memory | FP8 tail 6.4 GiB (fits) | 6.4 GiB UMA; 3090: +0.5 GiB `lm_head` only |

**30-min kill test.** Teacher-force 2,000 BF16 traces (GSM8K, MATH, HumanEval) and measure top-1 flips against BF16.
- **PASS:** Top-1 ≥ 99.4% (baseline 98.12%), KL ≤ 0.008, tok/s loss ≤ 4%.
- **KILL:** less than half of flips captured, or the drafter agrees with the wrong token more than 40% of the time.

---

### W6-U04 · `GITTINS-BLOCK`: union-priced draft length

**Hook.** On MoE models, verifying a longer draft is not free, because every extra position pulls in new experts. Treat each verify step as a bandit pull with a known cost curve, and stop the block where the next expected accepted token no longer pays for its extra expert bytes.

**Mechanism.**
- From DFlash2 selector confidences `c_j`, compute the accept-probability estimate `a_j = Π_{i≤j} π(c_i)`, where `π` is an isotonic calibration.
- Expected yield: `A(k) = 1 + Σ_{j<k} a_j`.
- Cost: `T(k) = T_draft + T_0 + β·u(k)`, where the union law `u(k) = 8·k^γ` is fitted online from the last 64 steps (expected γ ≈ 0.6-0.75).
- Choose `k* = argmax_k A(k)/T(k)` over k = 1..8.
- Multi-stream (Spark C4): greedy marginal allocation. Add the next position to the stream with the largest `ΔA/ΔT`, where `ΔT` uses the joint union over all streams' positions.
- Verifying fewer positions never changes the output distribution, so this is exact.
- On dense models β ≈ 0 and it reduces to normal adaptive length. The method is universal and gains only where union cost exists.

**Budget.**

| | `sm_120` (latency-bound) | `sm_121` (bandwidth-bound) |
|---|---|---|
| Projected | +3-7% tok/s | +8-15% solo, +10-20% C4 aggregate |
| Bytes cut on low-confidence steps | 15-30% | 15-30% |

Overhead is a CPU-side argmax over 8 values per step.

**30-min kill test.** Replay 500 logged DFlash2 steps (code and chat), sweeping k = 1..8 per step to get real step times on both rigs.
- **PASS:** Spark solo ≥ +8%, C4 ≥ +10%, bit-identical greedy output.
- **KILL:** gain under +3%, or ECE of `a_j` above 0.1.

---

## 2. Ultra-Small Quant Sizing

### W6-Q01 · `STAGGER-TRELLIS`: time-varying-rate bitshift trellis at 1.625-1.875 bpw

**Hook.** Integer-bit trellises force 1, 2, or 3 bits per weight everywhere. This trellis alternates 1-bit and 2-bit steps inside one bitshift register, and places the 2-bit steps where the LDL pivots `D_ii` are largest. It lands exactly at 1.75 bpw with a single kernel.

**Mechanism.**
- State update: `s_{t+1} = ((s_t << K_t) | b_t) mod 2^L`, with `K_t` taken from a period-8 pattern. Example: `[2,2,2,1,2,2,1,2]` gives 1.75 bpw.
- Two computed codebooks, `f_1(s)` and `f_2(s)` (3INST variants), are scaled so each step's conditional distribution matches its rate.
- Each 128-row tile picks one of 8 rate patterns (a 3-bit id). The encoder chooses the pattern by reverse water-filling on that tile's `D_ii` profile in LDLQ order. After Hadamard, `H_ii` is flat, but `D_ii` is not.
- The Viterbi search uses time-varying branches.
- Dequant reads a constant pattern table held in registers: +1 LOP per weight, with MXFP8 staging unchanged. That keeps it compatible with flashnext, and DFlash2 does not see the format.

**Budget.**

| | `sm_120` | `sm_121` |
|---|---|---|
| Expert bytes vs 2.633 bpw | −33% | −33% |
| Whole backbone at 1.75 | ≈ 8.3-8.7 GiB (experts 7.0 + Tier-0/attn/GDN 0.9 + FP8 `lm_head` 0.5) | same |
| Decode | +10-15% (latency-bound) | +25-35% expert-bound |
| Target quality | Top-1 ≥ 96.5%, KL ≤ 0.035 | same |

**30-min kill test.** Quantize layers 10-14 at 1.75 bpw two ways: (a) stagger, (b) per-tensor mixing of 1-bit and 2-bit at the same average. Keep all other layers at EXL3-3090-v1.
- **PASS:** (a) beats (b) by at least 0.3 dB proxy, and the projected whole-model KL is ≤ 0.035.
- **KILL:** less than 0.1 dB, or Top-1 below 95.3%.

---

### W6-Q02 · `GATE-SHADOW`: gate-conditioned row Hessians for SwiGLU experts

**Hook.** An up_proj row only matters on tokens where its gate is open, yet LDLQ gives every row the same Hessian. This idea gives each cluster of rows the Hessian of the inputs it actually serves.

**Mechanism.**
- Write the neuron as `h_i = silu(g_i)·u_i`. The exact second-order error terms are:
  - up row: `H_i^u = E[silu(g_i)² x x^T]`;
  - gate row: `H_i^g = E[(u_i·silu'(g_i))² x x^T]`;
  - down: `E[hh^T]`, which is already correct.
- Cluster the 512 rows of each expert by gate-open signature into K = 8 clusters, and compute one damped Hessian per cluster.
- Calibration: 4M tokens give about 125K per expert and about 16K per cluster. Stream the computation one expert at a time, so peak memory is 128 MiB.
- Closed-gate directions get near-zero weight, so the bits flow to open-gate directions.
- The change is encoder-only. Runtime cost and format are unchanged.

**Budget.**

| | `sm_120` | `sm_121` |
|---|---|---|
| Projected | 15-30% lower SwiGLU-output MSE at fixed bits, about −0.15 to −0.25 bpw | same |
| Target | 1.95 bpw whole backbone ≈ 8.9 GiB at EXL3-3090-v1 quality (Top-1 ≥ 97.5%, KL ≤ 0.020) | same |
| Decode | +8-12% from bytes | +20-25% from bytes |

**Distinct from:** MINIMAX-H (token weighting), Moe-Ledoit (shrinkage), and GATE-FIRST runtime skipping. This changes the quantization objective per row.

**30-min kill test.** Run 4 layers at 2.0 bpw, comparing shared-H LDLQ against GATE-SHADOW.
- **PASS:** at least 15% lower true SwiGLU-output MSE, held-out-domain gain at least half the calibration gain, and whole-model KL ≤ 0.020.
- **KILL:** under 5% MSE gain, or overfit.

---

## 3. Zero-Drift / Anti-Intelligence-Loss

### W6-Z01 · `TAP-ALIGN`: restore DFlash2 acceptance on quantized targets at zero cost

**Hook.** DFlash2 reads the target's hidden states at layers `[19,23,27,31,35]`. Quantization bends those taps, and the drafter was trained on BF16 taps. Fit a closed-form correction per tap in the drafter's own input metric, then fold it into the fusion projection.

**Mechanism.**
- Collect paired `(h_q, h_bf)` taps on teacher-forced BF16 prefixes.
- For each tap, fit `T_l = diag(s) + AB^T` (rank 32) plus bias `b`, minimizing `E||W_fuse(T_l h_q + b) - W_fuse h_bf||²`. The weighting makes only drafter-visible error count. The solution is a closed-form weighted ridge/GSVD.
- Fold: `W_fuse' = W_fuse·T_l`, `bias' = W_fuse·b`. The FLOP count is identical.
- Optionally refit a per-position draft temperature `τ_j` for sampling.
- Output distribution is untouched, because only the drafter changes.

**Budget.**

| | `sm_120` | `sm_121` |
|---|---|---|
| Runtime / VRAM | 0 / 0 | 0 / 0 |
| Projected | recover ≥ 70% of the quant-induced acceptance loss, +5-7% tok/s | +5-7% |

**30-min kill test.** On 1,000 code and chat prompts, measure mean accepted tokens per step for three setups: `τ_bf` (BF16 target), `τ_q` (EXL3), and `τ_a` (EXL3 + TAP-ALIGN).
- **PASS:** `τ_a - τ_q ≥ 0.6(τ_bf - τ_q)`, and at least +0.25 tokens per step.
- **KILL:** recovery under 25%. That result would show the loss comes from target distribution shift, not tap shift.

---

### W6-Z02 · `MARGINAL-LOCK`: restore BF16 expert-selection marginals with one bias per expert

**Hook.** Quantization error is partly systematic, so the router over-picks some experts and starves others. Solve for one selection bias per expert so that each expert's selection frequency and mean gate mass return to their BF16 values.

**Mechanism.**
- Per layer, run iterative proportional fitting on a selection-only bias: `b_e ← b_e + η·log(f_e^bf / f_e^q)` until `max_e |f_e^q(b) - f_e^bf| / f_e^bf < 2%`.
- The bias applies to top-k selection only. Gate weights still come from the unbiased logits (aux-loss-free style).
- Second pass: a per-expert gate temperature matches BF16 mean gate mass.
- Fit layer by layer, with lower layers already corrected.
- `mlp.gate` weights stay Tier-0. Only a 1 KiB bias per layer is added.
- No training, and no rerouting objective: this is pure marginal moment matching.

**Budget.**

| | `sm_120` | `sm_121` |
|---|---|---|
| Runtime | one 256-float add per layer, about 0 | about 0 |
| Projected | KL −10-25% (0.0151 → ≤ 0.013 at 2.633 bpw); larger at 1.75 bpw (pairs with W6-Q01) | same |

**30-min kill test.** On 4K held-out tokens, measure per-layer expert-set Jaccard against BF16, plus KL split by code, math, and CJK.
- **PASS:** KL down at least 10%, Jaccard up at least 1 point, and no domain gets worse.
- **KILL:** KL improves under 3%, or any domain worsens by more than 5%.

---

## 4. Decode Speed

### W6-D01 · `TAGE-L2`: branch-predicted verify-union prefetch into DRAM-idle bubbles

**Hook.** At about 600 tok/s, `sm_120` decode is a serial chain of small kernels with idle DRAM between them. Predict the next layer's verify-block expert union with a CPU-style TAGE predictor plus a pre-router, and stream those experts into the 128 MB L2 while GDN or QSA runs.

**Mechanism.**
- Pre-router: apply layer `l`'s router to the residual before layer `l`'s attention. This is a 2048×256 GEMV per row. Pre-gating literature suggests 85-90% recall.
- TAGE corrects the pre-router. It has 4 tables per layer with geometric history lengths, indexed by a hash of the verify-block token ids and the expert path at layers `l-1` and `l-2`. Each entry holds a 256-bit mask plus a 3-bit confidence.
- At the start of layer `l`, issue `cp.async.bulk.prefetch.L2` for the predicted union `Û_l`. A union is about 35 MiB, so L2 holds about two layers ahead.
- Prefetch is capped by measured DRAM idle time, so false positives use otherwise-idle bandwidth only.
- No math changes.

**Budget.**

| | `sm_120` @ 300 W | `sm_121` GB10 |
|---|---|---|
| Projected | per-step time −15-25%: a ~560 baseline becomes 650-700, past 606.8 | +5-8% (smaller L2, already bandwidth-bound) |
| Energy | hits reuse bytes already needed; false positives ≤ 10% extra | same |

**Distinct from:** PDL-HAZARD-FILL (routing-independent bytes only) and expert offload prediction (host-to-device). This idea predicts routing-dependent multi-position unions on-device.

**30-min kill test.**
- Precondition: an nsys trace at B=1, block 8 shows DRAM idle ≥ 35% during the GDN/QSA phases.
- Build the pre-router-only version first.
- **PASS:** recall ≥ 85% with ≤ 15% false-positive bytes, and step time −10% at 300 W A-B-B-A.
- **KILL:** idle under 20%, or gain under 4%.

---

### W6-D02 · `DRAFT-DIET`: a 2-bit, half-hidden drafter

**Hook.** The drafter's precision cannot change a single output token; it only affects acceptance. So treat DFlash2 as disposable: 2-bit weights, with context injection computed while the target is still running its last layers. Only the 8-row denoise pass stays on the critical path.

**Mechanism.**
1. Quantize the 0.40B drafter to EXL3 2.25 bpw. Keep the embeddings and the rank-256 top-16 selector in FP8. Size drops from 0.40 GB to about 0.13 GB.
2. Split the drafter's work:
   - Context path: `W_fuse·taps` produces the drafter K/V for all 8 verify rows. It launches as soon as layer 35 finishes, via PDL on a 16-SM green-context partition, concurrent with target layers 36-39 and `lm_head`.
   - After acceptance `a` is known, the first `a` rows commit to the 2048 ring by a pointer bump, and the rest are discarded.
3. Critical path: anchor plus 7 mask rows × 5 layers, attending over the ring.

**Budget.**

| | `sm_120` | `sm_121` |
|---|---|---|
| Drafter bytes saved per step | 0.27 GB ≈ 0.15 ms | 0.27 GB ≈ 1.0 ms |
| Latency hidden | 0.2-0.4 ms | 0.3-0.6 ms |
| Projected | +3-5% | +6-12% solo; C4 past 170 when stacked with W6-U04 |

**30-min kill test.** Measure mean accepted tokens per step (`τ`) with the FP8 drafter vs the 2.25 bpw drafter on 1,000 prompts.
- **PASS:** `Δτ ≥ -0.10`, and Spark solo +6% with identical outputs.
- **KILL:** `Δτ < -0.30`, or gain under 2%.

---

## 5. Prefill Speed

### W6-P01 · `NILPOTENT-WY`: log-depth tensor-core inverse for the GDN chunk solve

**Hook.** GDN chunked prefill spends its latency inverting a unit-lower-triangular C×C matrix by forward substitution. A strictly lower matrix is nilpotent, so its inverse is an exact finite product of `log2 C` tensor-core factors. That turns 64 serial steps into about 11 matmuls, and makes 128-token chunks affordable.

**Mechanism.**
- `T = (I + A)^{-1}`, where `A = tril(diag(β) K K^T ⊙ Γ, -1)`. Because `A^C = 0`:
  `(I+A)^{-1} = Π_{i=0}^{log2 C - 1} (I + P_i)`, with `P_0 = -A` and `P_{i+1} = P_i²`.
- Cost: C=64 needs 5 squarings and 6 products (11 MMA tile groups); C=128 needs 13.
- Precision: bf16x3 split accumulation in FP32, reaching about FP32 accuracy on tensor cores.
- No recursive blocking and no refinement pass. This is a closed-form product of dense powers.
- C=128 halves inter-chunk state handoffs.

**Budget.**

| | `sm_120` @ 300 W | `sm_121` GB10 |
|---|---|---|
| GDN layer time | −25-40% | −25-40% |
| Whole-model prefill (GDN ≈ 30% of time, 30 of 40 layers) | +8-14% | +8-14% |
| Watts | work moves from scalar ALU to tensor cores, better FLOP/W under the cap | same |

**30-min kill test.** Run one full GDN layer at 32K tokens with C ∈ {64, 128}, comparing forward substitution against NILPOTENT-WY.
- **PASS:** layer time −20%, max relative error of `T` against an FP64 reference ≤ the FP32 forward-substitution error, and 32K end-to-end KL against the F32 path ≤ 1e-5.
- **KILL:** error more than 2× baseline at C=128 (the known GDN_WY large-chunk drift would come back), or speedup under 8%.

---

### W6-P02 · `GATE-GRADED-FP4`: precision by gate weight for MoE prefill

**Hook.** In prefill, each token sends work to 8 experts, but ranks 4 through 8 carry little gate mass. Run the low-gate (token, expert) pairs on FP4 MMA and the high-gate pairs on MXFP8. The error then scales with gate × ε, while most pairs run at twice the rate.

**Mechanism.**
- Pair `(t, e)` goes to FP4 when `g_{t,e} < τ`, otherwise to FP8. Pick `τ` so that per token `Σ_{FP4} g ≤ 0.15`.
- Error bound: `||Δy_t|| ≤ ε_4 Σ_{FP4} g_e||E_e|| + ε_8 Σ_{FP8} g_e||E_e||`.
- Typical top-8 distribution: about 60% of pairs carry under 30% of the mass.
- The routing sort gets a secondary key on precision group, so each expert has two contiguous token lists.
- The FP4 operand comes from requantizing the canonical MXFP8 SMEM tile in place, which adds a small ALU cost. On Spark, both copies can stay resident.
- The shared expert and the Tier-0 tensors stay FP8 or higher.

**Budget.**

| | `sm_120` @ 300 W | `sm_121` GB10 |
|---|---|---|
| MoE GEMM time | × 0.70 | × 0.70 |
| Prefill (MoE ≈ 55% of time) | +20%: ~22K becomes ~26.5K tok/s, plus FP4 J/FLOP headroom under the cap | ~4.6K becomes ~5.5K; stacked with W6-P01, ~6K |

**30-min kill test.** Use 200 prompts at 32K tokens. Prefill each, then generate a 256-token greedy continuation, and compare against an all-FP8 prefill.
- **PASS:** prefill +15% at 300 W A-B-B-A, extra continuation KL ≤ 0.002, and identical RULER-8K results.
- **KILL:** KL above 0.005, or speedup under 8%.

---

## 6. Extreme Long Context (1M to 8M+)

### W6-L01 · `UNION-STREAM-KV`: verify-union FP8 QSA KV streaming for 8M tokens on 24 GiB

**Hook.** Keep only the block-level QSA indexer keys resident on the GPU. Stream the selected FP8 KV blocks from host or UMA memory, fetching each block once per verify step for all 8 DFlash2 positions, and prefetch from the previous step's selection.

**Mechanism.**
- Per QSA layer `l`, compute the union `U_l = ∪_{j=1..8} S_{l,j}` over the 512-block picks. Adjacent queries overlap, so the projection is `|U_l| ≈ 512(1+δ)` with δ ≈ 0.1-0.3.
- Fetch only blocks missing from a per-layer VRAM LRU of R blocks.
- QSA layers sit at `i%4==3`, so 3 GDN layers separate each QSA layer from the next. At step start, prefetch `S_l^{t-1}` ± 1 block during that slack.
- Selection is identical to a fully resident run, so outputs are bit-identical.
- GDN F32/BFP15 state and the DFlash2 2048 ring stay resident.

**Budget (8M tokens, assuming 512 B/token/layer FP8 KV).**

| | `sm_120` / 3090 | `sm_121` |
|---|---|---|
| Resident | weights 10 GB + indexer 0.3 GB + 2 GB cache + GDN/ring ≤ 16 GiB | everything resident in 128 GiB UMA |
| Host KV | 41 GB (3090 rig needs 64 GB RAM) | n/a |
| Miss traffic | ~16 MB per step: 0.65 ms on PCIe4 (3090), 0.3 ms on PCIe5 | 0 copies |
| Projected decode | ≥ 75% of resident tok/s | ≈ resident |

**30-min kill test.** Run RULER multi-key NIAH at 1M tokens (prefill about 45 s) on server1 with KV forced to host memory.
- **PASS:** tokens bit-identical to the resident run, decode ≥ 75% of resident tok/s, ≤ 30 MB per step.
- **KILL:** more than 1,024 blocks per step (δ > 1), or decode under 50%.

---

### W6-L02 · `KDS-INDEXER`: kinetic top-k with certified drift bounds

**Hook.** At 8M tokens, the per-step indexer scan over every block becomes the decode bottleneck. The query moves only a little between steps. Keep certified upper bounds that grow by `||Δq||·||k||`, and rescan only blocks whose bound can still enter the top-512. The selection is exactly the same, at 3-10% of the reads.

**Mechanism (kinetic data structure, Basch-Guibas).**
- Indexer score: `s_b(q) = Σ_h w_h ReLU(q_h^T k_{b,h})`. ReLU is 1-Lipschitz, so:
  `U_b(t) = s_b(q_{e(b)}) + Σ_h |w_h|·||q_{h,t} - q_{h,e(b)}||·ν_{b,h}`
  where `e(b)` is the block's last exact-evaluation epoch and `ν_{b,h} = ||k_{b,h}||`.
- Data structure: store 16 ν-quantile classes. Each class is a sorted array keyed by `s_b - D_{e}·ν_b`, so one global drift term updates a whole class.
- Each step:
  1. Find the threshold `θ_t` = the 512th exact score among candidates.
  2. Rescan only blocks with `U_b ≥ θ_t + ε_fp`, where `ε_fp` is floating-point slack.
  3. Run a full refresh every 256 steps.
- The 8 DFlash2 verify positions are processed sequentially through the same structure.

**Budget (8M tokens, 125K blocks × 10 layers).**

| | `sm_120` | `sm_121` |
|---|---|---|
| Full block-level scan | 320 MB per step = 0.18 ms | 1.17 ms |
| KDS | about 0.02 ms | about 0.1 ms |

If the indexer turns out to be token-level (10 GB per step), KDS becomes mandatory rather than optional.

**30-min kill test.** Record 2,000 decode steps on a 1M-token code and chat context, then replay full scan vs KDS.
- **PASS:** 100% identical selection sets, and median rescanned fraction ≤ 10%.
- **KILL:** median rescanned fraction above 35%, meaning query drift is too large for the bounds.

---

## Suggested run order (cheapest decisive tests first)

1. **W6-Z01** and **W6-Z02**: each kill test is a zero-runtime-cost fit plus one measurement.
2. **W6-L02**: a replay-only test on recorded steps.
3. **W6-D01**: the nsys precondition alone decides whether it is worth building.
4. **W6-U03**: needs the existing teacher-forced flip harness.

Then the quant pair (**W6-Q01** and **W6-Q02**), stacked with **W6-Z02**, to attack the 8.3-8.9 GiB targets.