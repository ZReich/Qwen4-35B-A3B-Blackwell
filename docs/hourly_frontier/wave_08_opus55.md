# Wave 8: 14 New Ideas (`W8-*`)

House rules for this set. Every projection reports `1x` single-stream first. Every gain is a projection until its kill test passes. Each idea names its nearest excluded neighbor and states the difference. Where I don't know a Qwen4 dimension, I give a formula and say what to measure. I did not invent a figure for it.

One finding shapes three of the ideas below. At a power cap, both leaderboards are energy problems:

| Metric | Ours | Basalt | Needed to beat Basalt at `<= 300 W` |
|---|---|---|---|
| Decode | ~1.0 J/token (`300 W / 300 tok/s`) | ~0.86 J/token (`520 W / 606.8`) | `<= 0.49 J/token` |
| Prefill | 22.9 mJ/token (`300 W / 13.1K`) | 23.5 mJ/token (`520 W / 22.1K`) | `<= 13.6 mJ/token` (-41%) |

On prefill energy per token we are already at parity. To win at half the power we need about half the joules per token. A tuning pass will not get there. The decode and prefill sections are built around this.

---

## 1. Universal Wildcard Moonshots

### W8-U01 · `MLMC-VOTE`: multilevel Monte Carlo self-consistency across precisions

**Hook.** Draw most of the self-consistency votes from the cheap EXL3 model. Then correct their bias exactly with a few FP8 samples. Each FP8 sample shares the EXL3 sample's random tape, so it costs mostly a verify pass.

**Math / algorithm.**
- Levels: `L0` = EXL3-3090-v1 (2.633 bpw), `L1` = FP8. Both stay resident.
- Shared Gumbel tape: `G[t][v] = -log(-log(Philox(seed, t, v)))`, keyed by absolute position. It is computed when needed, never stored. Sampling is `y_t = argmax_v(logit_t[v] + G[t][v])` at both levels.
- Coupled fine sample: FP8 verifies the coarse trajectory `y^c` in 64-token chunks under the same tape. The first position `d` where the FP8 argmax differs from `y^c_d` is the divergence. FP8 decodes onward from `d` (DFlash2 still applies), still using the same tape.
- Unbiased estimator of the FP8 answer distribution (Giles):
  `p̂(a) = (1/N0)·Σ 1[A(y^c_i)=a] + (1/N1)·Σ_j (1[A(y^f_j)=a] - 1[A(y^c_j)=a])`
- Allocation: `N_l ∝ sqrt(V_l / C_l)`. `V_1` is the variance of the paired difference. `C_1` is (verify tokens up to `d`) / 40 plus the decode tokens after `d`.
- Nearest excluded: `W7-Z02` (shared random tape for exact sampled verification). That idea is about exactness. This one is a variance-reduction estimator across precision levels.

**Expected gain and budget.**
- `1x` decode: unchanged. Time-to-answer at equal vote standard error:
  - Spark: 1.6x to 2.5x fewer FP8-equivalent tokens, because EXL3 decodes about 2x faster there.
  - `sm_120`: 1.1x to 1.4x, from verify-only reuse alone, because EXL3 and FP8 decode at about the same speed.
- VRAM: `sm_120` holds 35 GB FP8 + 11.5 GB EXL3 against 96 GB. Spark holds both against 128 GB.
- Extra bytes per decoded token: zero. Strictly `B=1` sequential.

**Kill test (<30 min).**
- Setup: 10 Hard-20 prompts, a 2K-token cap, 8 coarse traces plus 4 coupled pairs each.
- PASS: median `d` is at least 25% of trace length, and `V_1 <= 0.35 × Var(1[A(y^f)=a])`.
- KILL: median `d` is under 10% (the coupling collapses), or majority accuracy falls below 8 independent FP8 samples at equal FP8-token budget.

---

### W8-U02 · `PN-AGENT`: proof-number search over model-proposed AND/OR decompositions

**Hook.** Use the search rule that solved checkers. Always expand the subgoal that is cheapest to prove or to refute, using the model's own cost estimates.

**Math / algorithm.**
- The model emits constrained JSON decompositions: `AND{subgoals}` or `OR{approaches}`.
- Leaves start with `pn` = estimated tokens to prove and `dn` = estimated tokens to refute. The model supplies each as a single integer-token answer.
- Propagation:
  - OR node: `pn = min(child pn)`, `dn = Σ(child dn)`.
  - AND node: `pn = Σ(child pn)`, `dn = min(child dn)`.
- Selection: descend through the min-`pn` child at OR nodes and the min-`dn` child at AND nodes.
- Leaf resolution: an executable verifier (tests, numeric check) or a self-check. Resolution sets the leaf to `pn = 0` or `dn = 0`.
- Branching uses an O(1) GDN snapshot (30 layers × ~2 MB FP32 state = ~60 MB copy) plus copy-on-write paged KV for the full-attention layers.
- Nearest excluded: `W3-U01 Losing Territory`, `W3-U3 TROPIC-TRANSPOSE`, and the MCTS family. Proof-number selection over AND/OR structure is not in the list.

**Expected gain and budget.**
- `1x` decode: unchanged.
- Hard-20: +1 (19 → 20) at no more than 1.3x tokens. On decomposable tasks, the same score at 0.6x tokens.
- Each fork costs a 60 MB copy: about 0.03 ms on `sm_120` and about 0.22 ms on Spark. Strictly `B=1`.

**Kill test (<30 min).**
- Setup: 5 Hard-20 near-failures and 5 passes, an 8K-token budget.
- PASS: at least 1 extra solve with no regressions.
- KILL: invalid decomposition JSON in more than 20% of cases, or score at or below baseline at 1.0x tokens.

---

### W8-U03 · `CHARNOV-PATCH`: marginal-value-theorem stopping for agent reading

**Hook.** Behavioral ecology says a forager should leave a food patch once its gain rate drops below the habitat average. Apply that rule to agents reading files, logs, and grep results.

**Math / algorithm.**
- Each tool result (file, log, search output) is a patch. It streams in 512-token chunks.
- After each chunk, run a one-token probe on a forked KV: "relevant to the current goal? Y/N". That gives `p_rel`. Patch gain is `g_i(t) = Σ p_rel × chunk_tokens`.
- Habitat rate: `R* = Σ gains / Σ (read tokens + τ_travel)`, where `τ_travel` = tool latency plus re-prefill cost, measured in token-equivalents.
- Leave rule: stop paging the patch when `Δg_i/Δt < R*`. Truncate the rest of the tool output and append an elision marker.
- Nearest excluded: `W4-U3 EIG-ORACLE` and `W2-M01` disagreement probes. Those choose which question to ask. This decides when to stop reading.

**Expected gain and budget.**
- `1x` decode: unchanged.
- Agentic: 25-45% fewer prefill tokens per task at equal success, so wall-clock per task drops 15-30% on both GPUs. The saving is larger on Spark because prefill is slower there.
- Cost: one decoded token per 512-token chunk.

**Kill test (<30 min).**
- Setup: 15 repo tasks from the `GEO_ALL` mix.
- PASS: zero success loss and at least 20% fewer prefill tokens.
- KILL: more than 1 task lost, or a saving under 10%.

---

### W8-U04 · `METAMORPHIC-SELECT`: pick code candidates by executable metamorphic relations

**Hook.** Without an oracle, a sort function must still satisfy `f(perm(x)) == f(x)`. The model writes such relations once. The harness then checks every candidate thousands of times at zero model cost.

**Math / algorithm.**
- The model writes `k = 6` metamorphic relations (MRs) as executable predicates. Examples: permutation invariance, `f(x ++ []) == f(x)`, scaling `f(c·x) == c·f(x)`, idempotence.
- The harness runs each of `N = 4` candidates on `M = 200` random inputs per MR.
- `score(f) = MR pass rate + λ × (size of f's behavioral cluster)`. Clusters come from outputs on shared random inputs.
- MR sanity filter: drop an MR that no candidate cluster satisfies, because it is probably a wrong MR.
- Nearest excluded: `W2-U3 GAUGE-ORBIT` and `W4-U01 Orbit Witness`. Those apply symmetry on the prompt side and run the model again. These checks are program-side and need no model passes.

**Expected gain and budget.**
- `1x` decode: unchanged.
- LCB-style pass@1 from `N = 4` samples: +2 to +5 points.
- Cost: about 300 tokens of MR writing. Harness CPU time is negligible.

**Kill test (<30 min).**
- Setup: 40 LCB v6 problems, `N = 4` (about 240K tokens, about 13 min at 300 tok/s).
- PASS: at least 3 points over a random pick, and at least 1 point over CodeT-style generated-test selection.
- KILL: otherwise.

---

## 2. Aggressive Quantization & Ultra-Small Sizing

### W8-Q01 · `TOKEN-BIAS-PLE`: a token-conditioned quantization-error table that rides the PLE lookup

**Hook.** Part of every layer's quantization error is predictable from the current token ID alone. Store that part in a 7.6 MiB lookup table and subtract it, exactly the way PLE already adds per-token vectors.

**Math / data structure.**
- Measure the block-local error under BF16 inputs: `e_l = h_l^quant - h_l^bf16` for each layer `l`.
- Conditional mean: `μ_l(v) = E[e_l | token = v]`.
- Shared low-rank factorization: `[μ_1(v); ...; μ_L(v)] ≈ [U_1; ...; U_L] z_v`, with rank `r = 32`. Fit it by count-weighted SVD.
- James-Stein shrinkage for rare tokens: `z_v ← n_v / (n_v + κ) · z_v`.
- Runtime: `h_l ← h_l - U_l z_v` at each layer output. Optionally add a 2^18-bucket hash of the previous token as a second table.
- Diagnostic: `ρ_l = Σ_v n_v ||μ_l(v)||² / Σ ||e_l||²`, the share of error energy that the token predicts.
- Nearest excluded: `W3-Z1 MEAN-FIELD-BIAS` (per-expert first-order correction) and `D20` (PLE-gated residual). Neither conditions on token identity.

**Expected gain and budget.**
- `1x` decode: unchanged or +1% (0.5% more bytes).
- Quality: 15-30% lower KL at the same bpw. Equivalently, 2.633 → about 2.30 bpw at the current KL and 98.15% top-1.
- Storage: `z` table 248K × 32 × FP8 = 7.6 MiB, plus `U` = 40 × 2048 × 32 × BF16 = 5 MiB. That is 12.6 MiB total, or zero VRAM if host-mapped like the `lm_head` rerank.
- Same cost on `sm_120` and `sm_121`.

**Kill test (<30 min).**
- Gate 1 (offline, 2M calibration tokens): mean `ρ_l >= 0.15`.
- Gate 2 (applied to EXL3-3090-v1, 200K held-out tokens): KL down by at least 12%, top-1 at least 98.35%, Hard-20 at least 18/20.
- KILL: `ρ < 0.08`, or KL down by less than 5%.
- The full AIME25 / GPQA-D / LCB v6 comparison against GSQ-RCO's 99.6% runs only after both gates pass.

---

### W8-Q02 · `GATE-BILINEAR REPAIR`: one shared low-rank lens fixes all 256 experts' errors

**Hook.** Model the MoE block's quantization error as one rank-64 bilinear function of the input and the router gates. Each expert then gets its own error correction for 64 parameters instead of a full LoRA.

**Math / kernel.**
- Error: `ε(x) = MoE_quant(x) - MoE_bf16(x)`, measured block-local with BF16 inputs.
- Model: `ε(x) ≈ U_l [ (M_l g(x)) ⊙ (V_lᵀ x) ]`.
  - `g(x)` is the sparse top-8 renormalized gate vector in `R^256`.
  - `U_l, V_l ∈ R^{2048×64}` and `M_l ∈ R^{64×256}`.
- Equivalent statement: expert `e`'s error is `U diag(m_e) Vᵀ`, a shared basis with an expert-specific diagonal.
- Fit by alternating least squares, about 10 iterations on 1M tokens per layer:
  - `U` given `M, V`: closed form.
  - `M` given `U, V`: linear least squares.
  - `V` given `U, M`: vectorized least squares.
- Runtime: per layer, one 64×2048 GEMV, an 8×64 gate combine, an elementwise multiply, and one 2048×64 GEMV, all fused into the MoE combine epilogue.
- Why the errors should share a subspace: Hessian-weighted quantization pushes error into low-curvature input directions, and every expert sees the same input distribution.
- Nearest excluded: `E21` (per-matrix LoRA residual), `OPUS-W1-01 HOLLOW` and `W4-Q2 SHARED-ROWSPACE` (shared weight bases). This is a shared error compensator layered on unchanged EXL3 codes. No re-quantization.

**Expected gain and budget.**
- `1x` decode: -2% to -3% time cost at the same bpw. The win is in sizing: 2.0 bpw base + Q01 + Q02 targets top-1 at least 98.2% and KL at most 0.0165.
  - Weights about 8.75 GB, total at most 14 GiB at 64K context.
  - Stretch: 1.75 bpw at no more than 12 GiB.
- Fewer bytes speed up `1x` on Spark: 2.633 → 2.0 bpw is about -24% weight bytes, so about +25-30% `1x` on the bandwidth-bound GB10.
- Storage: 22 MiB VRAM. Per-token reads: about 21.8 MiB, or 2.2% of EXL3 active bytes.

**Kill test (<30 min).**
- Offline: fit layers 10, 20, and 30 on 512K tokens.
  - PASS: held-out error energy explained at least 25%.
  - KILL: under 12%.
- Live (on existing EXL3-3090-v1, no re-quantization needed): KL down by at least 15% → proceed to the 2.0 bpw build. Otherwise KILL.

---

## 3. Failed-Run Zombie-Synergy & Zero-Drift

### W8-Z01 · `PINGPONG-GDN-FP4`: GDN_FP4 (killed, 17/20) plus anti-phase twin codings in token time

**Hook.** GDN_FP4 failed because recurrent state integrates the projection error. Store two FP4 codings whose errors point in opposite directions, and alternate them every 64 tokens. The long-memory heads then integrate the average, which is far closer to exact.

**Math / kernel.**
- Applies to the GDN in-projections (`q, k, v, z`) and the out-projection. `β` and gate projections stay BF16 because they are tiny and they compound multiplicatively.
- Twin codings:
  - `Ŵ_A = Q4(W)`, so `E_A = Ŵ_A - W`.
  - `Ŵ_B = Q4(W - E_A)`, so `E_B = -E_A + r_B`.
  - The pair-mean error is `r_B / 2`: -6 dB on slowly varying input components.
- Exact DC cancellation: per-copy bias `b_A = -E_A μ_x` and `b_B = -E_B μ_x`, where `μ_x` is the calibration mean input. Massive-activation channels sit mostly in this DC term.
- Parity `π(t) = floor(t / 64) mod 2` uses absolute token position. That makes `Plain == DFlash2` bit-identical by construction, so 0 restart flips.
- A verify block that crosses a 64-token boundary splits into two GEMMs. Expected extra reads are about 10% at an 8-row average span.
- What cancels: heads with `γ̄ >= 0.99` (memory of 100 tokens or more) integrate across at least 2 buckets, so their state error falls. Per-token high-frequency error is not cancelled, and those heads do not integrate it.
- Kills paired: `GDN_FP4` solo. The FP32 state stays FP32, so the `GDN INT8/BF16` state kill is respected.

**Expected gain and budget.**
- Let `s` = GDN-projection share of per-step bytes. Measure it.
- `1x` gain ≈ `0.45s / (1 - 0.45s)`: +7% at `s = 0.15`, +13% at `s = 0.25`.
  - Spark: the full effect, because it is bandwidth-bound.
  - `sm_120`: partial, because it is latency-bound. Reduced memory traffic also frees power-cap headroom.
- VRAM: two FP4 copies equal one FP8 copy. Zero change on the FP8 build.

**Kill test (<30 min).**
- Ablations: single FP4 copy + DC bias only, and the full twin scheme.
- PASS: Hard-20 at least 19/20, relative GDN state error at 4K tokens at most 1.5x the FP8 baseline, 0 Plain/DFlash2 flips, Spark `1x` at least +5%.
- KILL: Hard-20 at most 18/20, or state error above 3x FP8.

---

### W8-Z02 · `ORBIT-LOCK`: GAUGE-ORBIT (killed at 79 experts/layer) plus token-isometric renaming

**Hook.** Orbit streams blew up the MoE union because renamed variables tokenize to different lengths, which desynchronizes the streams. Rename only to identifiers with identical token boundaries. The four streams then stay position-aligned and route almost identically.

**Math / algorithm.**
- Gauge transform `φ`: a bijection over the prompt's identifiers.
  - Constraint: `tokenize(φ(name))` has the same token count and boundaries as `tokenize(name)`.
  - Replacements come from a precomputed pool bucketed by token-length profile and frequency band.
- With `B = 4` aligned streams, token IDs differ only at identifier positions (5-15% of code tokens).
- Hidden states at the other positions differ only through context, so routing overlap is high.
- Lockstep check: if all streams' next tokens are `φ`-equivalent, they stay aligned. On divergence the union grows. Measure the aligned fraction.
- Exactness: each stream is the exact model on its own prompt, so drift is zero per stream. The final answer is the majority of the `φ⁻¹`-mapped answers. Gauge disagreement doubles as GAUGE-ORBIT's self-audit flag.
- Kill paired: `GAUGE-ORBIT` uncoupled `B = 4`.

**Expected gain and budget.**
- Cost: 1.2x to 1.5x of one stream. Dense weights are read once for 4 rows, the union grows 1.1-1.4x, and KV is 4x (small at short context). The uncoupled version cost about 5-8x.
- Quality target: Hard-20 19 → 20 by fixing identifier-sensitive slips.
- Use it on final-answer regions or after a low-confidence flag, not on every token. Unchanged `1x` otherwise.

**Kill test (<30 min).**
- Setup: 6 Hard-20 code prompts at `B = 4`.
- PASS: median union at most 14 experts/layer, aligned fraction at least 70% of output tokens, per-stream tokens bit-identical to solo runs of the renamed prompts, orbit-majority at or above baseline.
- KILL: union above 24, or aligned fraction under 40%.

---

## 4. Decode Speed

### W8-D01 · `OUTCOME-TREE PIPELINE`: launch the next verify on idle SMs before the current verify finishes

**Hook.** At `B = 1` most of the 188 SMs sit idle while verify step `j` walks 40 layers. Guess the top-2 acceptance outcomes of step `j` and start verify `j+1` as a two-branch tree on a second SM partition, one layer behind.

**Math / kernel.**
- Diagnostic first: compare `T_bw = step bytes / 1.79 TB/s` against the measured `T_step`.
  - Rough estimate: an FP8 union of about 50 experts/layer is about 6-7 GB/step, so about 4 ms against an implied 11-21 ms.
  - If `T_step / T_bw >= 2`, the step is latency-bound and there is room.
- Hypotheses `H_i = (m̂_i, b_i)`:
  - `m̂` = acceptance length, from the product of the drafter's per-position acceptance estimates.
  - `b` = bonus-token guess: the drafter's second choice at the rejected slot, or its `k+1` prediction under full acceptance.
- The draft for `j+1` comes from the existing L35-ASYNC tap. It is built under both hypotheses as one tree verify (at most `2k` rows) on a green-context partition (for example 64 SMs).
- Dependencies at layer `l`: KV and GDN state of `j`'s accepted prefix. `j` has already passed layer `l`. Use the per-position GDN replay log.
- On commit: if the outcome matches `H1` or `H2`, keep that branch and prune the other. Otherwise discard and launch normally.
- Requires the already-certified row-count-invariant kernels, so branch numerics equal non-tree numerics and flips stay at 0.

**Expected gain and budget.**
- Speedup `= 1 / (1 - P_hit × f_overlap)`:
  - `P_hit = 0.6`, `f_overlap = 0.35` → 1.27x (`sm_120` `1x` about 300 → 380).
  - `f_overlap = 0.5` → 1.43x (about 430).
- Spark: +5-10%, because it is bandwidth-bound.
- Multi-stream: C3/C8 already fill the SMs, so it auto-disables at C ≥ 3. Secondary numbers stay unchanged.
- Extra bytes only on misses. Watch tok/J at 300 W, because overlap raises SM activity.

**Kill test (<30 min).**
- Offline, no kernels: replay 2K logged steps. KILL if top-2 `P_hit < 0.45`.
- Then a layer-granular prototype. PASS: `1x` at least +12% at `<= 300 W` with 0 flips.

---

### W8-D02 · `SWITCH-GRAPH`: DECODE_GRAPH (killed by the 122-graph cliff) plus device-side conditional nodes

**Hook.** Capture one graph that loops draft → verify → accept → commit on the device for 32 steps. Choose the shape with a SWITCH node instead of capturing 122 variants.

**Math / kernel.**
- Canonical verify shapes `k ∈ {4, 8, 16}`, padded with masked pad rows. Row-invariant numerics keep tokens bit-identical.
- Structure:
  - A CUDA 12.8 `SWITCH` conditional node selects among 3 subgraphs.
  - A `WHILE` node wraps the speculative loop for up to `N = 32` steps, or until EOS, a stop sequence, or a tool-call token.
  - Committed tokens go to a mapped pinned-host ring buffer, which the host polls for streaming.
  - KV pages are pre-reserved for 32 × 17 tokens.
- Graph count: 3 shapes × {C1, C3, C8} = 9 subgraphs inside 1 to 3 executable graphs, versus 122.
- Kill paired: `DECODE_GRAPH=1`.

**Expected gain and budget.**
- Let `h` = host and launch idle time per step. Measure it with nsys.
- `1x` gain ≈ `h / (T_step - h)`. On `sm_120`, `h = 1.5 ms` of a 12 ms step gives +14%, and the faster EXL3 steps gain more.
- Spark: +4-8% on FP8 (long, bandwidth-bound steps) and +8-15% on EXL3 (M4C).
- Spark path to beat 119.8 `1x`: EXL3 M4C + SWITCH-GRAPH + Q01/Q02 at 2.0 bpw. Projected 125-160 `1x` (projection).
- Multi-stream: the `SWITCH` keys on active stream count, so C3/C8 gain the same.
- Graph memory target: at most 1 GiB.

**Kill test (<30 min).**
- nsys, 200 steps. KILL if GPU-idle gaps are under 4% of step time.
- Prototype the `WHILE` loop on plain decode first. PASS: at least +8% `1x`, bit-identical tokens, capture under 5 s.

---

## 5. Prefill Speed

### W8-P01 · `MEMCLOCK-ARBITRAGE`: move watts from GDDR7 to the SMs during prefill

**Hook.** Prefill is compute-bound. The GDDR7 interface still burns tens of watts at full clock while the MoE GEMMs need only a fraction of the bandwidth. Lock memory clocks down for prefill, give those watts to the SMs under the 300 W cap, and restore the clocks for decode.

**Math / mechanism.**
- Bandwidth demand: FP8 weights are read about once per 16K chunk. That is about 35 GB per 1.2 s, or about 29 GB/s, plus activations at tens of GB/s.
- Even the largest memory-clock step-down (to about 25-35% of 1.79 TB/s) leaves several times that headroom.
- Implementation: a phase-aware governor around the prefill loop.
  - `nvmlDeviceSetMemoryLockedClocks` (needs root or admin; supported on recent professional cards) to a low step for prefill.
  - Reset before decode.
  - The SM clock then floats up under the same power limit.
- Energy check: the target is at most 13.6 mJ/token, from 22.9 today.
- Nearest excluded: `W3-NEON-09 DARK-SILICON` and `W4-NEON-10 THERMO-DVFS` (SM-side power shaping). This reallocates memory-domain power.

**Expected gain and budget.**
- `1x` decode: unchanged. Clocks restore at phase change, with switch latency to be measured.
- `sm_120` PF16k: about +8-20% (13.1K → 14.2-15.7K), assuming GDDR7 frees 25-45 W.
- Beating 22.1K at 300 W still needs FP4 MMA from the existing FP4 proposals. This stacks with them multiplicatively.
- Spark: LPDDR5X clocks are probably fixed. The analog is CPU-cluster power gating during prefill, since GB10 shares one SoC power budget. Smaller gain, maybe +3-8%.
- No kernel changes.

**Kill test (<30 min).**
- Run PF16k and PF32k at the 300 W cap at 3 memory-clock locks. Read the total-energy counter (`nvmlDeviceGetTotalEnergyConsumption`).
- PASS: at least +8% prefill tok/s and at least 8% lower mJ/token, with decode unchanged after reset.
- KILL: under 4%, or the lock API is unsupported.

---

### W8-P02 · `HALF-ACC PROMOTE`: FP16-accumulate FP8 MMA with FP32 promotion every 64 K elements

**Hook.** Some Blackwell SKUs run FP8 MMA with FP16 accumulation at twice the FP32-accumulate rate. FP8 input rounding (about 6% relative per element) dwarfs FP16 accumulation error over 64 adds (about 0.2%). Accumulate short K-runs in FP16 and promote to FP32 registers.

**Math / kernel.**
- PTX: `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (valid since `sm_89`).
- Overflow guard: E4M3 products reach 448² ≈ 2e5, above the FP16 maximum of 65504. Rescale each 32-block so `|a|, |b| <= 16`. Products are then at most 256, and 64-term sums are at most 16384.
  - That keeps a 13-binade range, enough for typical block-scaled data.
- After every 64 K elements: FP32 register += FP16 partial. Block scales are applied in FP32.
- Error: `sqrt(64) × 2^-11 ≈ 0.4%` worst-case relative, about 0.2% typical. That is under FP8 activation noise. Verify the bound with Hard-20.
- Nearest excluded: `W3-NEON-11 RESIDUAL-NVFP4-2X` and `W5-P01 Dyadic Passport`. Those change operand formats. This changes only accumulator width.

**Expected gain and budget.**
- `1x` decode: unchanged.
- Spark PF16k: if MoE GEMM is at least 60% of prefill time and the rate is truly 2x, about 4.5K → 6.5-8K. That beats LowKey88's 6,839 at FP8 quality, versus their NVFP4.
- `sm_120`: likely no gain, because workstation parts usually run full-rate FP32 accumulate. The kill test settles it in minutes.
- Lower energy per MMA also helps the 300 W prefill budget.

**Kill test (<30 min).**
- Microbenchmark `f16` versus `f32` accumulate throughput on `sm_121` and `sm_120`. KILL instantly on equal rates.
- If the rate is 2x, swap in the MoE grouped GEMM. PASS: PF16k at least +25% on Spark, Hard-20 at least 19/20, BF16 diff no worse than the FP32-accumulate build.

---

## 6. Extreme Long-Context & KV

### W8-L01 · `SUFFIX-ORACLE COPY LANE`: an exact suffix-array index drives copy drafting and exact-tier recall

**Hook.** When the model starts quoting the context, an exact suffix array already knows the next tokens. Feed them as drafts and fetch those blocks from exact KV. Needles come out verbatim, and copy spans decode 2-3x faster.

**Math / data structure.**
- Data structure: a GPU-built suffix array (radix sort) plus LCP over context token IDs.
  - 8M tokens × 4 B = 32 MiB, or 64 MiB with LCP. Rebuilt incrementally per prefill chunk.
- Copy-mode trigger: the last `m >= 8` emitted tokens match the context. The longest match is found by binary search in `O(m log N)`.
- In copy mode:
  - (a) Drafting: the context continuation becomes a tree branch beside DFlash2. Verification stays lossless.
  - (b) Exact recall: force-include the 512-token QSA blocks holding the continuation in every full-attention layer, and read them from the exact FP8 tier instead of the quantized resident tier.
  - (c) Verbatim check: if the emitted span mismatches the matched context at a high-copy-attention step, re-run that step with exact-tier attention.
- Nearest excluded: `OPUS-W1-10 INDUCTION-PIN` (a bigram index that only pins pages). This adds longest-match drafting, exact-tier escalation, and verbatim self-checks.

**Expected gain and budget.**
- `1x` in copy spans (agentic edits, needle answers): acceptance about 0.9, so `τ` of about 10-14.
  - `sm_120`: about 300 → 650-900 tok/s inside copy spans.
  - Spark: about 2x inside copy spans.
- Global gain = copy fraction × span speedup. Measure the copy fraction.
- Needles: exact at 8M even with a 2.6-bit resident KV (see L02).
- Exact tier on host (`sm_120`) or in UMA (Spark), sized at about B_kv/2 per token for FP8. Spark at 128 GB fits about 4M exact-tier tokens with EXL3 weights.

**Kill test (<30 min).**
- Offline: 50 agentic traces. PASS gate: copy mode covers at least 15% of output tokens, with copy-draft acceptance at least 0.8.
- Live: 5 needles at 1M with a quantized resident KV plus exact-tier escalation. PASS: 5/5.
- KILL: 4/5 or fewer, or copy fraction under 5%.

---

### W8-L02 · `QUERY-SHADOW KV`: ANCHOR2 (killed, 11/20) re-aimed at the query-visible subspace

**Hook.** ANCHOR2 spent 2.25 bits uniformly on key directions that queries never look along. Rotate keys into the eigenbasis of the query covariance, and values into the eigenbasis of the output projection. Spend the same 2.25 bits where the logit and the output can actually see the error.

**Math / data structure.**
- Logit error: `E[(qᵀδk)²] = δkᵀ Σ_q δk`, where `Σ_q = E[qqᵀ]` per head in the non-rotary dims.
- Rotary dims: use rotation-invariant per-2D-pair energy, so the RoPE block structure stays intact.
- Value error: visible as `||W_{o,h} Σ a_i δv_i||`, so its metric is `W_{o,h}ᵀ W_{o,h}`.
- Bit allocation: reverse water-filling on `λ_i × Var(coordinate_i)` in each eigenbasis. Low-query-energy directions get 0 or 1 bit.
- Absorption: the rotations are absorbed offline into `W_q, W_k, W_v, W_o` (`q·k` is invariant under `k → Ak`, `q → A^{-T}q`). Zero runtime cost.
- Kill paired: `ANCHOR2` 2.25b KV. The `Q4_KV` 4.25b run in flight is the control.

**Expected gain and budget.**
- Average bits: K 2.25b and V 3.0b, so about 2.6 bits/element. That is about 0.16 × B_kv of the BF16 bytes per token.
  - If B_kv = 20 KiB/token across the 10 attention layers (measure), 8M tokens = about 26 GB.
  - `sm_120`: fits with FP8 weights (35 + 26 = 61 GB of 96) or EXL3 weights (37 GB).
  - Spark: fits in 128 GB.
- `1x` at 1M or more: the resident tier reads 6x fewer bytes than BF16 per QSA-selected block, so long-context decode rises from 71.1 toward the bandwidth bound. The exact rise depends on the block-selection share; measure it.
- Hard-20 target: no loss versus FP8 KV.

**Kill test (<30 min).**
- Offline: the top 25% of eigendirections hold at least 85% of `trace(Σ_q)`, and simulated logit RMSE at 2.25b is at or below uniform 4.25b (`Q4_KV`).
- Live: Hard-20 at least 19/20 and 5/5 needles at 1M.
- KILL: Hard-20 at most 17/20, or energy concentration under 60%.

---

## Summary and test order

| ID | Pillar | `1x` impact (projection) | Kill gate (first measurement) |
|---|---|---|---|
| W8-D02 SWITCH-GRAPH | Decode | `sm_120` +8-20%, Spark +4-15% | GPU-idle gaps ≥ 4% of step |
| W8-P02 HALF-ACC PROMOTE | Prefill | Spark PF up to 6.5-8K | 2x `f16`-accumulate rate on `sm_121` |
| W8-P01 MEMCLOCK-ARBITRAGE | Prefill | `sm_120` PF +8-20% | ≥ 8% at the 300 W cap |
| W8-D01 OUTCOME-TREE | Decode | `sm_120` 1.27-1.43x | top-2 `P_hit` ≥ 0.45 |
| W8-Z01 PINGPONG-GDN-FP4 | Zombie | +7-13% | Hard-20 ≥ 19/20 |
| W8-Q01 TOKEN-BIAS-PLE | Quant | enables ~2.3 bpw | `ρ` ≥ 0.15 |
| W8-Q02 GATE-BILINEAR | Quant | Spark +25-30% at 2.0 bpw | ≥ 25% error energy explained |
| W8-L02 QUERY-SHADOW KV | KV | 8M resident | concentration ≥ 85% |
| W8-L01 SUFFIX-ORACLE | Long-ctx | 2-3x in copy spans | copy fraction ≥ 15% |
| W8-Z02 ORBIT-LOCK | Zombie | 1.2-1.5x cost, +1 Hard-20 | union ≤ 14 |
| W8-U01 MLMC-VOTE | Universal | Spark 1.6-2.5x per answer | median divergence ≥ 25% |
| W8-U02 PN-AGENT | Universal | +1 Hard-20 | ≥ 1 extra solve |
| W8-U03 CHARNOV-PATCH | Universal | -25-45% prefill tokens | ≥ 20% saved, zero task loss |
| W8-U04 METAMORPHIC-SELECT | Universal | +2-5 pass@1 | ≥ +3 over random pick |

Recommended order is cheapest falsification first:
1. P02 and D02. Each is a microbenchmark or an nsys trace that kills or confirms in minutes.
2. P01. It needs no kernel work.
3. The offline gates for Q01, Q02, L02, and D01 (log replay).
4. The heavier live tests: Z01, Z02, L01, then the universals.

Nothing above ran. All 14 are proposals with projected numbers, and none has touched silicon.