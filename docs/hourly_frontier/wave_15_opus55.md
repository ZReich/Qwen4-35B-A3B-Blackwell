# Wave 15: 14 New Far-Out Proposals (Opus 5.5 Seat)

**What this contains.** This file has 14 untested proposals and no new silicon measurements. The `1x` numbers in it are the frozen `M4C` figures from the brief: `337.23 / 102.45 tok/s` (`sm_120` FP8 / `sm_121` EXL3) and `81.37 tok/s` (`sm_121` FP8). Every gain below is a design target that the matching kill test must earn.

**Novelty check.** I screened each idea by mechanism against all 1010 excluded titles, not only by name. Where an idea sits close to a prior one, its entry says what is different.

**Silicon constraint.** `sm_120` and `sm_121` do not have `tcgen05` or TMEM. Every kernel here uses `mma.sync`, TMA, clusters, and DSM only. `kind::mxf8f6f4` runs at the same rate as plain FP8 (`1.000x`). That fact was killed as a speed win, but **W15-P01** uses it as a feature.

**Run these first on the GPU.** **W15-Z02** is a lossless decode change and gives the clearest pass/kill answer. **W15-L01** is the cheapest test toward Hard-20 `19/20`. **W15-Q01** tells us whether a `1.75 bpw` size is feasible.

---

## 1 · Universal Wildcard Moonshots

### W15-U01 · SUMCHECK-AUDIT: check a huge sum one variable at a time

- **Hook.** The model's counting or summation answer gets checked by the sumcheck interactive proof. The model never re-enumerates anything. A wrong closed form survives with probability `≤ v·d/p`, and when the check fails it names the variable whose summation is wrong.
- **Math.**
  - The claim is `C = Σ_{x∈{0,1}^v} f(x)` over `F_p`, with `p = 2^61−1`. The model writes `f` as executable code.
  - The model also writes partial-sum programs `P_i(r_1..r_{i−1}, X)` as closed forms for `g_i(X) = Σ_{x_{i+1..v}} f(r_{<i}, X, x_{>i})`, with degree `≤ d` in `X`.
  - The CPU verifier checks `g_1(0)+g_1(1) = C` and `g_i(0)+g_i(1) = g_{i−1}(r_{i−1})`, drawing each `r_i` at random. It finishes with one evaluation `f(r_1..r_v)`.
  - By Schwartz–Zippel, soundness error is `≤ v·d/p`. The first failing round `i*` points to the one summation step to regenerate. That step is regenerated with a GDN snapshot taken at the step boundary.
  - **Distinct from** `W3-NEON-03` (generic commit-challenge): this is the sumcheck protocol itself, and it localizes a failure to a single variable. **Distinct from** `EHRHART-COUNT` and `TRANSFER-POW`: those compute counts, while this certifies symbolic structure without enumeration.
- **Gain and budget.** `1x` is unchanged (`337.23 / 102.45`). The protocol costs only CPU time (`< 5 ms` at `v ≤ 64, d ≤ 8`) and adds `v·(d+1)` integers of output tokens. It reads no GPU bytes and no MoE weights, so the watt cost is zero on both chips.
- **Kill test (under 30 min).** Use 30 AIME/HMMT counting and probability items on which FP8 is wrong on at least 8.
  - **PASS** if the audit flags at least 60% of wrong answers, false alarms on correct answers stay at or below 5%, and the localized regeneration recovers at least 2 net solves.
  - **KILL** if fewer than 50% of the model's partial-sum programs run.

### W15-U02 · LAMAN-FLEX: decide whether a geometry answer is even defined, then compute it numerically

- **Hook.** Build the rigidity matrix at a random realization of the figure. If the figure still has free motion (a flex), test whether the asked quantity stays constant along that flex. If it does, the answer is well-defined and a float128 solve gives it. If it does not, the model misread the problem.
- **Math.**
  - The model writes a small constraint language: distances, dot products, and incidences. These define a constraint map `Φ: R^{2n} → R^m`.
  - Levenberg–Marquardt from a random start finds a generic point `p*`.
  - The rigidity matrix is `R = ∂Φ/∂p`, and the remaining freedom is `dof = 2n − rank(R) − 3`.
  - If `dof = 0`, evaluate the target `T(p*)`.
  - If `dof > 0`, take a nullspace basis `V` (with trivial motions removed). Require `max |∇T·v| < 1e−12` at 3 realizations reached by projected-Newton moves along the flex.
  - If `T` is invariant, return the snapped value. If not, regenerate the constraint program.
  - **Distinct from** `CAYLEY-MENGER` (distance realizability) and `KIRSZBRAUN` (extension): this certifies that the answer itself is well-defined.
- **Gain and budget.** `1x` is unchanged. The check costs `< 50 ms` of CPU, with zero GPU bytes and zero watts.
- **Kill test (under 30 min).** Use 40 geometry items.
  - **PASS** if the numeric pipeline solves at least 6 items FP8 got wrong, for a net gain of at least +4.
  - **KILL** if extraction of the constraint program fails on more than 40% of items, or the net gain is at most +1.

### W15-U03 · FRANK-SPLIT: hand two-matroid choices to an exact solver that proves its own optimality

- **Hook.** Many "pick the best set" questions are the intersection of two matroids: capacitated assignment, color-limited spanning trees, unit-job scheduling. The model only names the ground set, the weights, and two independence oracles. Exact weighted matroid intersection returns the optimum, and Frank's weight splitting certifies it.
- **Math.**
  - The model writes the ground set `E`, weights `w`, and two oracles `indep1(S)` and `indep2(S)` in Python.
  - Before solving, check the matroid exchange axiom on 200 random pairs `(I, J)`. If it fails, fall back to plain decoding.
  - Solve with Lawler/Frank weighted augmenting paths on the exchange graph, at a cost of `O(r·|E|)` oracle calls per augmentation.
  - The certificate is `w = w1 + w2` such that the returned set `I` is maximum-weight in `M1` under `w1` and in `M2` under `w2`. Greedy checks each half in `O(|E| log |E|)`.
  - **Distinct from** `DANTZIG-WOLFE` and `DUAL-BID`: there is no LP. The method is integral and combinatorial, and it checks the axioms itself.
- **Gain and budget.** `1x` is unchanged. The solver costs CPU milliseconds and zero GPU bytes.
- **Kill test (under 30 min).** Use 50 matroid-structured problems with ground truth.
  - **PASS** if valid oracles come back on at least 70% of items, axiom-check accuracy is at least 95%, and the net gain over FP8 is at least +5.
  - **KILL** otherwise.

### W15-U04 · ATMS-LABEL: retract exactly the claims a contradiction poisons and keep the rest

- **Hook.** Every intermediate claim carries the minimal sets of assumptions it depends on. A failed check produces a "nogood" set. Only claims whose every assumption set contains a nogood are retracted. Everything else survives as an "established facts" block, so the model does not re-derive it.
- **Math.**
  - The model tags each claim as `<claim id=j uses=[...] assume=[A_k]>`.
  - Each claim gets a de Kleer ATMS label: a minimal antichain of `uint64` assumption bitsets.
  - Labels propagate by `L(c) = min{ ∪_i e_i : e_i ∈ L(premise_i) }`.
  - A numeric or tool contradiction yields the nogood `N`. Every environment `e ⊇ N` is pruned with one AND per environment. A claim with an empty label is dead.
  - Resume from the GDN snapshot taken just before the earliest dead claim, and inject the surviving claims as text.
  - **Distinct from** `CDCL-DECODE`: that method backjumps chronologically, while ATMS keeps several consistent contexts and retracts by subsumption. **Distinct from** `DEMPSTER` and `FARKAS`.
- **Gain and budget.** `1x` is unchanged. Each snapshot holds the GDN state, roughly 40 MB in fp32 by estimate (to be confirmed at minute 1). Cap at 8 snapshots, which is about 0.3 GiB. That fits easily on `sm_120` 96 GiB and on Spark 128 GiB. On the 24 GiB EXL3 profile, cap at 4 snapshots.
- **Kill test (under 30 min).** Use 60 hard math traces with tool checks.
  - **PASS** if the net gain is at least +4 solves at no more than 1.3× the tokens of regenerate-from-failure.
  - **KILL** if the model follows the claim-tagging format less than 70% of the time.

---

## 2 · Radical Quantization and Ultra-Small Sizing

### W15-Q01 · XOR-RANK-BUMP: a full-density correction mask for 0.25 bpw

- **Hook.** On top of a 1.50-bpw trellis base, the most valuable extra information is a per-weight decision to bump the weight up a half step, bump it down, or leave it. Store the up mask and the down mask as two GF(2)-rank-8 products. Decoding costs one AND and one popcount per weight.
- **Math.**
  - Work on 128×128 tiles in the Hadamard domain. The base is the EXL3 trellis code `q` at 1.50 bpw.
  - Up mask `U = A_u·B_u` and down mask `D = A_d·B_d` over GF(2), with `A ∈ GF(2)^{128×8}` and `B ∈ GF(2)^{8×128}`.
  - The decoded weight is `ŵ_ij = dec(q_ij) + (Δ/2)·(U_ij − D_ij)`, with `U ∧ D` mapped to 0.
  - Rate: `4·8·128` bits per 16,384 weights equals 0.25 bpw, for **1.75 bpw total**.
  - Fit by minimizing `tr((W−Ŵ) H (W−Ŵ)^T)` with alternating exhaustive search. Each row of `A` has 256 candidate vectors, scored on 128-wide error; the same applies to `B`. Run 10 sweeps per tile.
  - Each mask bit is `popc(a_i & b_j) & 1`. Each `b_j` fits in one `uint32` register.
  - **Distinct from** `PARITY-FABRIC` (fixed parity checks) and `W10-P02` (Boolean OR products for compute): this is a learned bilinear GF(2) rank factorization per tile.
- **Gain and budget.** At 1.75 bpw the body is `22.11 · 1.75/2.633 ≈ 14.7 GiB`, which fits a 16 GiB card.
  - **`1x` on Spark:** if routed experts are about 80% of streamed bytes, the speedup is `1/(0.2 + 0.8·0.665) = 1.37×`. That takes **102.45 to about 140 tok/s**, before an ALU tax of at most 15% for 2 extra integer operations per weight.
  - On `sm_120` (EXL3 profile), about 291.9 to about 400 tok/s by the same ratio.
  - Watts drop roughly in proportion to the DRAM bytes saved.
- **Kill test (under 30 min).** Use one middle layer and 64 experts.
  - Compute `ρ = ΔH-error(rank-8 XOR) / ΔH-error(free 1-bit mask)`.
  - **PASS** if `ρ ≥ 0.40` and block-output KL at 1.75 bpw is no higher than that of the plain 2.0-bpw trellis.
  - **KILL** if `ρ < 0.25`, which would mean the bump decisions have no GF(2) structure.

### W15-Q02 · MEDIATION-BITS: spend bits where activation patching says the answers live

- **Hook.** GPQA retention depends on facts stored in a few expert neurons, and AIME depends on a few circuits. Both can have small Hessians on generic calibration text. This method allocates bits by causal indirect effect on the answer logits, not by reconstruction error.
- **Math.**
  - Calibration uses contrast pairs `(x, x̃)`. For GPQA, swap the subject entities. For AIME, perturb the numbers so the answer changes.
  - Components are 16-neuron groups inside each expert, plus attention and GDN heads.
  - Attribution patching estimates `IE_c ≈ (a_c(x) − a_c(x̃)) · ∂ log p(y|·)/∂a_c` at `x̃`, using one forward and one backward pass per pair.
  - Allocate by reverse water-filling of `min Σ_c IE_c·σ_c²·2^{−2b_c}` under `Σ_c b_c n_c ≤ B`. This gives `b_c = max(0, ½ log2(λ·IE_c σ_c²))`, snapped to `{1.25, 1.5, 2, 3, 4}`.
  - The GSQ-RCO finding that `ffn_down_exps` deserves more bits enters as a prior on `σ_c²`.
  - **Distinct from** Hessian, flip-weighting, `TASK-SPAN`, and `FTLE-BITS`: the signal here is contrastive causal mediation.
- **Gain and budget.** At an average of 1.90 bpw the body is `22.11·1.9/2.633 ≈ 15.95 GiB`.
  - **`1x`:** Spark goes from 102.45 to about 128–133 tok/s (bus-bound). `sm_120` EXL3 goes from about 292 to about 365 tok/s.
  - Target quality: close at least half of the remaining 5.6% GPQA/AIME gap. KL must not exceed 0.0151.
- **Kill test (under 30 min).** Compute IE on 300 GPQA and 300 AIME pairs with FP8 attribution on `sm_120` (about 20 min). Re-quantize 6 layers at 1.9 bpw two ways at the same budget: IE allocation and Hessian-trace allocation. Score teacher-forced answer log-probability on 200 held-out GPQA items.
  - **PASS** if IE recovers at least 50% of the log-probability gap that Hessian allocation loses, and the Spearman correlation between IE and Hessian ranks is below 0.5.
  - **KILL** if the Spearman correlation is above 0.8 (it is just the Hessian again) or there is no gain.

---

## 3 · Failed-Run Zombie Synergy and Zero-Drift Rescues

### W15-Z01 · BOCPD-GITTINS: revive the Gittins draft length with Bayesian change-point detection

- **Hook.** `GITTINS_BUCKET=1..3` and `GITTINS_ALPHA=0.065` both died. The likely reason is that a single Gittins index assumes a stationary acceptance process, while agent sessions switch between prose, code, JSON, and copy. A run-length posterior over regimes chooses draft length and drafter mix per regime. It is lossless because it only changes drafting policy.
- **Math.**
  - Use Adams–MacKay BOCPD over the per-round accepted length `a_t`, with a Beta–Binomial observation model per regime `k ∈ {prose, code, json, copy}`.
  - The run-length posterior update is `P(r_t | a_{1:t})`, with a hazard of 1/64.
  - The regime posterior `π_k` is a softmax of the predictive likelihoods within the current run.
  - Precompute one Gittins table per regime: `G_k(K, α, β)`, with `K ≤ 48`, costing 64 KiB in total.
  - Draft length is `K* = argmax_K Σ_k π_k · (G_k(K)·E[a|K,k]) / cost(K)`. Here `cost(K)` is the measured verify time as a function of the predicted union size, refreshed every 256 rounds.
  - **Distinct from** `NEELY-VQ`, `DINKELBACH`, and `GITTINS-BLOCK`: the new piece is non-stationary regime inference.
- **Gain and budget.** CPU cost is under 2 µs per round, with zero GPU bytes and zero watts.
  - Prose `1x` should stay within ±1%.
  - On mixed agentic sessions, the target is +6–15% `1x` on both chips by cutting oversized drafts after regime switches.
- **Kill test (under 30 min).** First replay 2,000 recorded acceptance traces offline on CPU (5 min), then run a 15-minute live A/B on a code-edit trace set.
  - **PASS** if the offline replay improves expected tokens per verify-second by at least 6% over the best static `K`, and the live run shows at least 5% `1x` gain with 0 flips.
  - **KILL** if the gain is under 2%.

### W15-Z02 · UNION-EVICT: revive FREE_RIDE so spare MMA rows can never buy new expert bytes

- **Hook.** FREE_RIDE fills spare MMA rows with extra draft branches. Run alone, it was killed, plausibly because those extra rows enlarged the MoE expert union and cost real bytes. The fix: at every MoE layer, a spare-row branch whose top-8 experts are not already in the main chain's union is evicted for the rest of the forward pass. Spare rows therefore never add weight bytes. Branches that survive every layer produce exact logits and can be accepted.
- **Math.**
  - Spare rows hold sibling branches drawn from the suffix automaton.
  - At MoE layer `l`, the main union is `U_l = ∪_{main rows} top8`. A branch row `b` survives if `top8_b ⊆ U_l ∪ S_l`. The slack set `S_l` holds the `m ≤ 2` experts most requested by spare rows, to be priced in the kill test.
  - Evicting a row also evicts its descendants, which keeps tree attention prefix-closed.
  - Survival probability is `Π_l P(top8_b ⊆ U_l ∪ S_l)`.
  - Losslessness requires row-invariant numerics. The verify-row logits must be bit-identical to the 1x path, and the current `0`-flip `M4C` receipts must hold with spare rows filled.
  - **Distinct from** `PROBE-GUILLOTINE`: that cuts rows by predicted rejection, while this evicts by union membership, which is an exact byte guarantee.
- **Gain and budget.** Extra weight bytes are 0, or at most `2·S_e·L` with slack. Extra FLOPs land on already-paid MMA columns. The watt cost is at most 2%.
  - **`1x` target:** +8–20% on agentic code, since branches add accepted alternatives. That is about 364–405 on `sm_120` and about 111–123 on `sm_121`.
- **Kill test (under 30 min).** Instrument 500 verify rounds on a code-edit trace and log per-layer survival.
  - **PASS** if at least 15% of spare branches survive all layers with `m ≤ 2`, `dram__bytes` per round rises by at most 1%, the accepted-length gain is at least 8%, and there are 0 flips.
  - **KILL** if end-to-end survival is under 3%.

---

## 4 · Decode Speed Moonshots (`1x` first, then multi-stream)

### W15-D01 · RELAY-DRAFT: chain grammar, DFlash2, and suffix-automaton drafting (`sm_120`)

- **Hook.** Three drafters hand off in sequence. Grammar-forced tokens come first. DFlash2 drafts the uncertain middle. When DFlash2's last tokens match a span already in the context, a suffix automaton extends the draft by copying up to 32 more tokens. This brings the external 950–1,000 tok/s agentic result into TensorFold as a bit-exact feature.
- **Math.**
  - Stage 1: a JSON/diff pushdown automaton emits every position that has exactly one legal token.
  - Stage 2: DFlash2 proposes `K_d = 16` tokens with confidences `p̂_j`.
  - Stage 3: an online suffix automaton is built over the prompt plus tool outputs, with `O(1)` amortized update per token. If DFlash2's last `m ≥ 4` draft tokens reach a state with occurrence count `c ≥ 1`, copy `L ≤ 32` tokens from the most recent occurrence, with `p̂ = 1 − 1/(c+2)`.
  - A suffix-only branch is drafted from the verified position as well.
  - Truncate at the first `j` where `Π_{i≤j} p̂_i · t_tok < ∂cost/∂j`. The cost model is `cost(K) = c0 + c1·|U(K)|`, fit online.
  - Multi-stream: run one relay per stream with a shared union budget across C4.
- **Gain and budget.** Prose `1x` should stay at least 0.98× of 337.23. On agentic code edits, targeting accepted length from about 3 to about 8 at +30% verify cost gives **337 to 650–950 tok/s** at 300 W or less. Draft overhead is under 3% GPU, and the suffix automaton uses about 64 B per context token (about 17 MB at 262K tokens).
- **Kill test (under 30 min).** Replay 40 SWE-style edit traces with greedy decoding on `sm_120` at 300 W or less.
  - **PASS** if throughput is at least 600 tok/s, output is byte-identical to non-speculative greedy, and the prose control is at least 0.98×.
  - **KILL** if code throughput is under 450 tok/s.

### W15-D02 · GRACE-DRAFT: run the drafter farm on Grace's Arm cores with outcome-indexed precompute (`sm_121`)

- **Hook.** On Spark, the suffix, n-gram, and grammar drafters move to the CPU side of unified memory. While the GPU verifies block `n`, Grace precomputes the next relay extension for every possible accepted length `j = 0..K`. The next draft becomes a table lookup, so drafting leaves the GPU's critical path.
- **Math.**
  - Accepted tokens and the DFlash2 draft go into a UMA ring buffer.
  - Ten X925 cores each own one candidate outcome `j`, advance the suffix automaton to that hypothetical state, and write extension `E_j` to `ring[j]`.
  - After verify, the GPU reads `E_{j*}` with zero copies.
  - The automaton's working set is about 30–60 MB at 262K tokens, so it is mostly cache-resident, and the extra traffic on the shared LPDDR5X bus stays under 0.5 GB/s.
  - **Distinct from** `GRACE-WY-OFFLOAD` (prefill GDN solves) and `OUTCOME-TREE PIPELINE` (GPU-side speculation): here CPU precompute is indexed by verify outcome.
- **Gain and budget.** Prose `1x` should gain +3–8% (102.45 to about 106–110) by hiding drafter time. Agentic code combined with D01's relay targets accepted length from about 2.2 to about 6 at 1.6× verify union cost, which gives **102 to about 230–300 tok/s**. That passes the 226 bar. GPU watts are unchanged, and the CPU adds about 8–12 W inside the shared envelope.
- **Kill test (under 30 min).** Use the same 40 traces on Spark.
  - **PASS** if the time between verify end and next verify launch is under 15 µs, code throughput is at least 226 tok/s, and output is byte-identical.
  - **KILL** if LPDDR contention slows the GPU's own verify by more than 3%, or code throughput is under 170 tok/s.

---

## 5 · Prefill Speed Moonshots

### W15-P01 · NORM-FUSED MXFP8 A8: turn the "parity" kill into an enabler for W8A8 experts (`sm_120`)

- **Hook.** `W8A8` died at `0.701x`, plausibly because activation quantization cost a separate kernel pass and needed cross-tile reductions. MXFP8 runs at the FP8 rate (`1.000x`), so per-32 block scales are free. Compute those scales inside the RMSNorm write and inside the SwiGLU epilogue. The result is FP8×FP8 expert prefill at twice the BF16 MMA rate, with zero extra passes.
- **Math.**
  - The gate/up input is `x̂ = γ ⊙ x/rms`. RMSNorm already reduces over the row, so emit the E4M3 value with scale exponent `e_b = ceil(log2(max_{blk32}|x̂|/448))`, stored as UE8M0.
  - The down_proj input is `silu(g)⊙u`. A block of 32 contiguous N columns lies inside one warp fragment, so a warp shuffle gives the max with no cross-tile reduction.
  - Weights keep their native FP8 block scales, applied by promoting the FP32 partials at each K-128 group boundary in the epilogue (the DeepSeek pattern).
  - Scope is MoE experts only, prefill only. Decode stays bit-exact.
  - It ships as a TensorFold `#6699` default-off `TF_PREFILL_A8` arm with flag-off bit-exact regression receipts.
- **Gain and budget.** The expert MMA rate doubles. If experts take about 45% of prefill time, the speedup is `1/(0.55+0.225) = 1.29×`. FP8 MMA also uses less energy per FLOP, which buys roughly +5–8% clock under the 300 W cap. Together that takes **PF16k from 13,437 to about 17.3–18.6K** on `sm_120`. On Spark the same arm gives about 1.25×, from 4,445 to about 5.5K.
  - This is not 30.8K on its own. It stacks with sparsity and scheduling work.
  - VRAM rises by +0 B, since the FP8 buffers replace BF16 buffers.
- **Kill test (under 30 min).** Time PF16k at 300 W or less, then score full-vocabulary KL over a 512-token continuation after a 16K prompt, then run Hard-20.
  - **PASS** if PF16k is at least 16.5K, continuation KL is at most 0.002, and Hard-20 is 19/20.
  - **KILL** if expert GEMM speedup is under 1.5× in isolation or Hard-20 is at most 18/20.

### W15-P02 · GRACE-TAIL: offload low-occupancy cold experts to Arm BF16 matrix units over unified memory (`sm_121`)

- **Hook.** With 48 SMs, experts that receive fewer than about 32 tokens in a chunk waste whole tensor-core tiles and add wave-quantization tails. Grace's BFMMLA units compute those tail experts concurrently, reading the same unified-memory weights with zero copies. Their outputs join through the router-weighted combine.
- **Math.**
  - Each chunk's expert histogram `m_e` comes from the router step.
  - Tail set: `T = {e : m_e < τ}`, with `τ` set where the measured GPU time per token-FLOP exceeds the CPU's.
  - The CPU computes `y_e = W_down^e(silu(W_g^e X_e) ⊙ W_u^e X_e)` in FP32-accumulated BF16 MMLA.
  - The GPU runs the head experts as a grouped GEMM with a tail-free wave plan, joined at a DSM barrier before the combine.
  - The CPU result accumulates in the same order as the GPU's, so the change is bit-exact if the GPU tail path uses the matching reduction order. The kill test checks this.
  - **Distinct from** `GRACE-WY-OFFLOAD` (GDN solves on CPU) and `HETERO-CANONICAL` work-stealing (GPU-only).
- **Gain and budget.** Grace offers roughly 2–4 TFLOPS against an estimated effective GPU rate of about 31 TFLOPS at PF16k. Removing the tail waves gives an honest 1.10–1.25×, so **4,445 to about 4.9–5.6K**. Stacked with P01's A8 arm (×1.25), that is about 6.1–6.9K, at or near the 6,840 bar. The CPU adds about 15 W inside the 140 W shared GB10 envelope.
- **Kill test (under 30 min).** First, measure in minute 1 the fraction of MoE kernel time spent in waves where an expert has `m_e < 32`. KILL immediately if it is under 12%. Otherwise run PF16k A/B.
  - **PASS** if PF improves by at least 10%, the GPU expert-kernel DRAM throughput does not drop by more than 3%, and the output is bit-exact or has KL at most 1e−5.
  - **KILL** otherwise.

---

## 6 · Extreme Long Context and Lossless KV

### W15-L01 · TX-MODE-KV: choose the transform per page the way AV1 does (`W9-L01 mask=1 + sealkv3`, 18/20 to 19/20)

- **Hook.** FWHT-16 smears a needle key's single huge channel across all 16 coordinates. That raises the quantization error of exactly the keys retrieval needs. Video codecs solved this with per-block transform choice. Each page records its transform in 4 bits: Hadamard, DCT-II, ADST, identity (transform skip), or one of 12 learned per-head KLTs.
- **Math.**
  - Each page holds 64 tokens per head. The mode set is `{FWHT, DCT-II, ADST, IDENT, KLT_1..KLT_12}`, where the KLTs are k-means'd eigenbases fit offline per head.
  - The encoder picks `argmin_t Σ_{j∈page} max_q-proxy |q̄·(k_j − Q_t^{-1}(Q_t(k_j)))|`. Here `q̄` ranges over the 8 principal prefill-query directions of that head, so the choice minimizes score error rather than MSE.
  - Decode applies `T_t^{-1}` before the dot product. All candidate transforms are 16-point, so each fits a one-warp butterfly selected by switch.
  - **Distinct from** `DCNULL-PARSEVAL`, `ROPE-OCTAVE`, `WIENER-COMMUTANT`, and `HALF-STEP`: those all keep one fixed transform. This is per-page mode decision.
- **Gain and budget.** Per page per head this adds 4 bits, which is 0.0039 bits per element. That costs under 3 MiB at `C4@262K`, so the run stays within 24 GiB.
  - Decode `1x` cost is about +1–2% ALU, so roughly 291.9 becomes about 287, inside noise.
  - Target: Hard-20 18/20 to 19/20 with Hard Math at 12/12.
- **Kill test (under 30 min).** Re-encode the sealed KV of the two failing Hard-20 prompts and 8 needle prompts at 256K.
  - **PASS** if the identity or KLT modes are picked on at least 5% of the pages around each needle, needle-page score error drops by at least 30%, the two failing items flip to correct with Hard-20 at 19/20 or better, and there are 0 new failures.
  - **KILL** if FWHT wins on more than 98% of pages.

### W15-L02 · CENTERED-FAVOR-PAGE: an unbiased random-feature estimate of each page's softmax mass, then exact fetch for 8M tokens

- **Hook.** Each page stores a small positive-random-feature sketch of its keys, taken around the page centroid. Centering makes the variance tiny. The sketch estimates every page's softmax mass in one pass, a Bernstein bound decides which pages to fetch exactly from host memory, and the needle comes back exact.
- **Math.**
  - Factor `exp(q·k) = exp(q·c_p) · exp(q·(k − c_p))`. The first factor is exact from the centroid `c_p`.
  - Estimate the second factor with FAVOR+ features: `φ(u) = exp(ω·u − ‖u‖²/2)/√r`, using `r = 32` shared Gaussian `ω`.
  - The stored sketch is `s_p = Σ_{j∈p} φ(k_j − c_p)` in FP16, so the page mass estimate is `M̂_p = exp(q·c_p)·φ(q)·s_p`.
  - Residual keys have small norm, so `Var` grows as `exp(O(‖q‖²‖k−c_p‖²))`, which stays bounded. The kill test measures this directly.
  - Fetch policy: rank pages by `M̂_p + z·σ̂_p` and stream the top `F` pages of exact FP8 KV from host until the certified remaining mass is at most `ε = 1e−3`.
  - **Distinct from** `FKV-VOSE` (length-squared sampling), `CARATHÉODORY` coresets, and `HT-TAIL`: this is a centered positive-random-feature estimate of page mass with variance-certified exact fetch.
- **Gain and budget.** At 8M tokens with 64-token pages there are 131K pages. The sketch costs `131K × (32+128 B centroid) × 2 heads × 12 layers ≈ 0.48 GiB` resident.
  - Exact KV stays on the host. At 256 fetched pages per QSA layer, PCIe/C2C traffic is about 25 MB per token. That is about 1 ms at roughly 25 GB/s on `sm_120`, and lower over C2C on Spark.
  - **`1x` at 8M:** about 40–80 tok/s on `sm_120` and about 20–40 on `sm_121`, against short-context `1x` unchanged at 337.23 / 102.45.
  - Total VRAM is under 2 GiB beyond the weights.
- **Kill test (under 30 min).** Plant 8 needles at depths across a 2M synthetic haystack. A 2M haystack is enough to falsify the estimator; 8M is the follow-up.
  - **PASS** if the median relative error of `M̂_p` on the true top-16 pages is at most 25%, recall of the needle page in the fetch set is 100% at `F ≤ 256`, and the result is 8/8 exact.
  - **KILL** if centering leaves the coefficient of variation above 1.0 on more than 10% of needle pages.

---

## Composition Notes

- **Decode bundle.** **D01 + D02 + Z01 + Z02** form one lossless decode bundle. RELAY-DRAFT supplies drafts, BOCPD-GITTINS sizes them, UNION-EVICT fills spare rows for free, and GRACE-DRAFT takes drafting off Spark's GPU.
- **Quality and size bundle.** **Q01 and Q02** compose: MEDIATION-BITS decides where bits go, and XOR-RANK-BUMP is the cheapest way to add a fractional 0.25 bpw.
- **Prefill.** **P01 combined with P02** is the honest path to Spark's 6,840. Getting `sm_120` to 30.8K still needs a second, independent 1.7× on top of P01.
