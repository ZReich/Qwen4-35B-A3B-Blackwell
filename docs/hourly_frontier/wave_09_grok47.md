Fourteen untested hypotheses. No silicon numbers below were measured in this wave. Saturated-bus arithmetic uses the certified ceilings `1,792 GB/s` and `273 GB/s` only as premises. Minute 1 of every speed kill measures real DRAM bytes and kills the idea if the premise is false.

Saturated-bus identities used as design constraints:

- `sm_120` EXL3 plain `137.7 tok/s` implies `13.01 GB` per token if the bus is full. DFlash2 `310 tok/s` is then `2.252` tokens per full read, `5.78 GB` per output token. Beating `606.84` requires `≤ 2.95 GB` per output token, a factor of `1.96`, at `≤ 300 W`.
- `sm_120` `PF32k = 13,681` is `2.395 s`. A full bus moves `4,292 GB`. `22,100 tok/s` allows `≤ 2,657 GB`, so `38.1%` of that traffic has to disappear.
- Spark `1x C1 = 65.85` implies `4.15 GB/token` if full. `119.8 tok/s` allows `≤ 2.28 GB`, a factor of `1.82`.
- Spark `PF16k = 4,426` is `3.70 s` and `1,011 GB` if full. `6,839 tok/s` allows `≤ 654 GB`, so `35.3%` of that traffic has to disappear.

`CB_MCG` is not antipodal. None of the quantizers below use a sign-paired table.

---

## 1. Far-out universal wildcards

### W9-U01 · REIDEMEISTER-TRACE

**Plain-English Hook.** A tool-using trace is a braid: calls are strands and data edges are crossings. Reidemeister moves are the rewrites that cannot change the answer. A trace that is not isotopic to a small verified trace is a real knot, and only that crossing is regenerated.

**Exact Math.** A finished `B=1` trace is a braid word `β` on `s ≤ 8` strands (tool names) with `c ≤ 12` crossings. Reidemeister I deletes a nugatory self-loop (a tool result no later strand reads). Reidemeister II cancels a pair of inverse crossings on the same two strands. Reidemeister III slides a strand past a disjoint crossing. The invariant is the Kauffman bracket at `A = exp(iπ/4)`, evaluated in the Burau representation of `B_s` at that root of unity:

`⟨β⟩ = Σ_{states σ} A^{a(σ) − b(σ)} (−A^2 − A^{−2})^{loops(σ)}`

Two traces are accepted as the same plan when their bracket, writhe, and strand count agree. A failed live run is repaired by regenerating the single crossing whose deletion changes `⟨β⟩`. The GPU still does one decode stream. The bracket is a host DP of `≤ 4^12` states, under `2·10^7` arithmetic ops, run once per completed trace.

**Exact Expected Gain and Budget.** Plain `1x` is unchanged: `sm_120` EXL3 `137.7` plain and `300.8–310.4` DFlash2 code, Spark `65.85`. Extra HBM is `0`. Extra VRAM is the braid word, `< 1 KiB`. Extra watts are a host CPU blip, `0` GPU watts. MoE bytes per token are unchanged. The gain is repaired traces per accepted token: a wrong plan re-decodes one crossing (design point `≤ 64` tokens) instead of the whole trace (design point `512–2,048` tokens).

**Kill Test (`<30m`).** Generate `30` agentic traces on the certified harness. Hand-apply one Reidemeister move and one genuine crossing change to each. **PASS:** bracket agrees on `≥ 27/30` Reidemeister edits and disagrees on `≥ 27/30` crossing changes, and regenerating only the flagged crossing raises solved traces by `≥ 4` without dropping Hard-20 below `19/20`. **KILL:** agreement and disagreement are not separated at `27/30`, or `1x C1` moves by `> 2%`. Negative control: replace the bracket with trace length. Length must fail the same `27/30` split or the invariant is not doing the work.

### W9-U02 · ELDAN-LOCALIZE

**Plain-English Hook.** Temperature is an unprincipled flatten of the simplex. Eldan localization is a short Brownian motion whose barycenter is the sampled token, with a stopping rule tied to the remaining covariance.

**Exact Math.** Let `μ_0` be the model’s softmax on `R^V`. Draw a fixed Johnson–Lindenstrauss map `Φ ∈ R^{8×V}` with `±1/√8` entries, seeded once per checkpoint. Localize in `R^8`:

`da_t = Σ_t^{1/2} dB_t`, `dμ_t(x) = ⟨Φx − a_t, da_t⟩ μ_t(x)`

with `a_t = E_{μ_t}[Φx]` and `Σ_t = Cov_{μ_t}(Φx)`. Discrete step `η = 1/8`, at most `8` steps. Stop at the first `t` with `tr(Σ_t) ≤ 10^{−3}` and emit `argmax μ_t`. Greedy decode is the `t → ∞` limit and bypasses the SDE. The map uses the logits already in registers. No second model, no extra expert load. `B=1`.

**Exact Expected Gain and Budget.** Plain greedy `1x` unchanged (`137.7` / `65.85`). Sampled path adds `8 · (8·8)` FMAs `≈ 500` FLOPs per token, `0` HBM, `< 1 KiB` RNG state, `≪ 0.1 W`. Design point: at a matched token budget, sampled AIME-slice accuracy rises `≥ 3` absolute points over the best fixed temperature in `{0.2, 0.6, 1.0}` because the stop time is a data-dependent temperature `τ(t) = exp(−∫ ds / λ_min(Σ_s))`.

**Kill Test (`<30m`).** `24` AIME-style problems, three temperatures plus localization, `64` samples total budget each, one GPU. **PASS:** localization solves `≥ 3` more than the best temperature, Hard-20 greedy stays `≥ 19/20`, and greedy `1x` drops `< 1%`. **KILL:** localization does not beat the best temperature by `3`, or any greedy drift appears. Negative control: replace the covariance stop with a fixed `8` steps and no `Σ_t`. That variant must lose to the adaptive stop by `≥ 2` solves if the stopping rule is real.

### W9-U03 · KIRSZBRAUN-EXTEND

**Plain-English Hook.** Verified input–output pairs of a coding problem are a `1`-Lipschitz map on a subset of a Hilbert space. Kirszbraun says an extension with the same Lipschitz constant exists exactly when a ball intersection is nonempty. The model may only emit values inside that intersection.

**Exact Math.** Embed examples with the model’s own frozen embedding `E`. Given verified pairs `(x_i, y_i)` and constant

`L = max_{i≠j} ||E(y_i) − E(y_j)|| / ||E(x_i) − E(x_j)||`

a candidate `y` at a new `x` is feasible iff

`||E(y) − E(y_i)|| ≤ L ||E(x) − E(x_i)||` for every `i`.

Feasibility is a second-order cone program in `≤ 16` balls, solved on the host. The GPU decodes one stream. On an empty intersection the candidate is rejected and the decoder is restarted with the violated ball index appended as a constraint token. Retries are capped at `2`. `B=1`. No expert is loaded twice for the check.

**Exact Expected Gain and Budget.** A feasible candidate costs `0` extra GPU bytes. A reject costs one extra decode of the failing function only (design point `128` tokens, not the whole file). Host SOCP is `< 2 ms`. VRAM `0`. Watts: `0` added GPU. Design point on a `40`-item metamorphic coding slice: pass rate `+8` absolute at agentic `1x ≥ 0.9×` the certified JSON rate (`600.5` on `sm_120`, `143.1` on Spark), because retries hit `≤ 15%` of items.

**Kill Test (`<30m`).** `40` functions with `4` verified pairs and `4` held-out pairs. **PASS:** `≥ 90%` of known-correct held-out values are feasible, `≥ 80%` of injected Lipschitz violations are infeasible, solved rate beats unconstrained decode by `≥ 5` items, Hard-20 `≥ 19/20`. **KILL:** the cone accepts `> 30%` of injected violations, or agentic `1x` falls below `0.9×`. Negative control: replace `L` by `10L`. The loose cone must accept the injected violations or the test is not checking the constant.

### W9-U04 · LMN-FREEZE

**Plain-English Hook.** Schema and tool-name bits are low-degree Boolean functions of the residual. Linial–Mansour–Nisan says their Fourier mass sits on a small set of coordinates. Freeze the rest and the last projection cannot flip a brace because of a noise channel.

**Exact Math.** At the layer that feeds the tool head, treat a coordinate subset `S ⊂ [d]`, `|S| = 256`, as Boolean variables via `b_i = 1_{z_i > 0}`. For each schema predicate `f` (valid JSON object, legal tool name), estimate influences with `64` random restrictions `ρ`:

`Inf_i(f) = Pr_ρ[ f|_{ρ} depends on i ]`

Freeze every `i` with `Inf_i(f) < d^{−1}` for all schema predicates by multiplying `z_i` by `0` through a `d`-bit mask. The mask is `d/8 = 256` bytes per layer, `12 KiB` for `48` layers, resident. Online cost is one bitwise AND fused into the existing residual scale. `B=1`. MoE routing still sees the unfrozen channels. The frozen set is chosen offline. It is not recomputed per token.

**Exact Expected Gain and Budget.** Plain `1x` design point: `≥ 99%` of certified `1x` on both chips (the AND is hidden in the scale kernel). HBM `+ 0` per token if the mask stays in constant memory. If the frozen fraction on `lm_head` columns is `φ`, host-pinned `lm_head` traffic scales by `1 − φ`. Design point `φ = 0.30` on the schema head only. Quality design point: schema-invalid agentic completions drop by `30%` relative on `100` tool calls, Hard-20 stays `≥ 19/20`.

**Kill Test (`<30m`).** Fit the mask on `200` tool prompts. Test `100` held-out tool prompts and Hard-20. **PASS:** invalid JSON or illegal tool name drops by `≥ 30%` relative, Hard-20 `≥ 19/20`, `1x C1` `≥ 99%` of baseline on both chips. **KILL:** held-out invalid rate drops `< 10%`, or Hard-20 `≤ 17/20`. Negative control: freeze the `30%` highest-influence coordinates instead. That mask must increase the invalid rate. If it does not, influence is not predictive and the idea is dead.

---

## 2. Radical quantization and ultra-small sizing

QTIP-class trellises sit about `0.1–0.2 dB` from the Gaussian MSE bound after a Hadamard rotation. A lower-rate code will not win MSE against EXL3 at `2.633 bpw`. Both ideas below optimize a different distortion: argmax flips, not squared error. No antipodal codebook, no `CB_MCG` table.

Same weight set as the certified `22.11 GiB` at `2.633 bpw`. VRAM scales as `22.11 · (bpw / 2.633)`.

### W9-Q01 · GAMMA2-FLIP

**Plain-English Hook.** The object being covered is the set of weight errors that flip the top-2 logit, not the Euclidean ball of weights. That flip process has a much smaller Talagrand `γ_2` than the weight vector, so a short chaining code keeps the argmax.

**Exact Math.** For calibration tokens `t = 1…T`, let `m_t > 0` be the BF16 top-1 margin and `g_t` the gradient of that margin with respect to one weight block `w ∈ R^{16}`. A perturbation `e` flips token `t` when `g_t · e ≥ m_t`. The index set of a chaining tree is built so the `γ_2` functional of this empirical process is minimized:

`γ_2 = inf_{nets} sup_e Σ_{k≥0} 2^{k/2} dist_k(e)`

where `dist_k` is distance to a `2^{2^k}`-net in the seminorm `||e||_F = sup_t (g_t · e)_+ / m_t`. Practical tree: depth `6`, branching `4`, `12` index bits per `16` weights, plus a `3`-bit block scale: `15/16 = 0.9375` raw index bits and `3/16` scale bits, stored packed as **`1.875 bpw`**. Centroids are free points in `R^{16}` (Lloyd inside each net). They are not `±` pairs. Decode is `6` dependent SMEM gathers and one scale. There is no Viterbi path and no bitshift chain. Shared tree per layer: `Σ_{k=0}^{5} 4^k` nodes times `16·2` bytes `≈ 1.3 MiB` worst case if fully materialized. Store only the path actually used by that layer’s blocks. Design cap `256 KiB` per layer, spilled to the existing weight stream.

**Exact Expected Gain and Budget.** VRAM `22.11 · (1.875 / 2.633) = 15.75 GiB`, inside `16 GiB`. Plain `1x` is bus-scaled only if dequant ALU is cheaper than the EXL3 trellis, which this gather is. Design point, saturated weights: plain `137.7 · (2.633 / 1.875) = 193 tok/s` on `sm_120`, DFlash2 `310 · (2.633 / 1.875) = 435 tok/s`, both at `≤ 300 W`. Spark plain, if the `65.85` FP8 point is weight-bus bound, `65.85 · (8 / 1.875) = 281 tok/s` before ALU tax. Budget a `0.55` ALU efficiency for the gather on `48` SMs: **Spark plain `1x ≈ 155 tok/s`**, still above `119.8`. Energy at the `sm_120` design point: `300 / 193 = 1.55 J/token` plain versus `300 / 137.7 = 2.18 J/token` now. Dequant FLOPs: `6` gathers per `16` weights, versus a serial trellis step per weight.

**Kill Test (`<30m`).** One mid MoE block, `T = 2,048` calibration tokens, `512` held-out tokens, then Hard-20. **PASS:** held-out top-1 `≥ 98.15%`, KL `≤ 0.0188` (the certified EXL3 band), packed bpw `≤ 1.875`, Hard-20 `≥ 18/20`, and a `1,024`-token plain microbench shows `≥ 1.25×` the EXL3 dequant kernel’s tok/s at `≤ 300 W`. **KILL:** held-out top-1 `< 97.5%`, or `γ_2` of the flip process exceeds `γ_2` of plain MSE chaining by `< 10%` (then the flip metric is not smaller, and the rate claim is false). Negative control: build the nets in Euclidean norm at the same `1.875 bpw`. That MSE net must land below `97%` top-1. If it matches the flip net, chaining-on-flips is not the cause.

### W9-Q02 · HALFSPACE-HITTING

**Plain-English Hook.** After a deliberately coarse quantizer, each calibration token is a linear inequality on the error: do not cross this logit margin. A sparse set of bin flips hits those inequalities. Average rate stays under `1.90 bpw` because most coordinates never appear in a tight inequality.

**Exact Math.** Base code: per-coordinate `3`-level scalar quantizer, `1.50 bpw`, levels fit by minimizing `||e||_2^2 + λ ||e||_4^4` on each row (`λ` set so the row’s fourth moment matches the leptokurtic activation model `E[y^4] = m_4 Σ e_i^4 + 3v^2((Σ e_i^2)^2 − Σ e_i^4)`). This base is allowed to lose MSE. For each calibration token, one halfspace on the layer error:

`g_t · e < m_t`

Collect violated rows. Solve the hitting set greedily: flip the bin of coordinate `j` that covers the most residual violations per flip, with a flip budget of `0.25 bpw` (`+1` bit on `25%` of coordinates). Total **`≤ 1.75 bpw`**. The greedy set is the standard `ln |T|` approximation to set cover. No antipodal symmetry is used. The `3`-level alphabet is `{−c, 0, +c}` only as a base. Flips may land on a fourth stored level, so the final alphabet is not a sign code.

**Exact Expected Gain and Budget.** VRAM `22.11 · (1.75 / 2.633) = 14.70 GiB`. An `8 GiB` envelope on this same weight set would need `≤ 0.95 bpw`. That point is outside this design. The kill is the `16 GiB` point. Plain `1x` design, saturated bus: `137.7 · (2.633 / 1.75) = 207 tok/s` on `sm_120`, DFlash2 `466 tok/s`, `≤ 300 W`, `300/207 = 1.45 J/token`. Spark at `0.55` efficiency on an FP8-bus baseline: `65.85 · (8 / 1.75) · 0.55 = 166 tok/s` plain. LUT dequant is one byte-index and one FMA per weight. Quality design point: calibration argmaxes are restored by construction. Held-out top-1 is the hypothesis that beats `98.15%` and, on an `8+8` AIME/GPQA slice, matches BF16 wherever GSQ-RCO’s `99.6%` claim says the answer is stable.

**Kill Test (`<30m`).** One block, `256` fit tokens, `256` held-out tokens, then `8` AIME and `8` GPQA problems plus Hard-20, three ways: BF16, EXL3-3090-v1, this code. **PASS:** total bpw `≤ 1.90`, VRAM of the weight set `≤ 16.0 GiB`, held-out top-1 `≥ 98.15%`, Hard-20 `≥ 18/20`, and the new code matches BF16 on at least as many of the `16` hard items as EXL3 does. **KILL:** flip budget exceeds `0.40 bpw`, or held-out top-1 `< 97%`, or Hard-20 `≤ 16/20`. Negative control: apply the same number of flips to random coordinates. Held-out top-1 must fall by `≥ 1.5` points. If random flips match the hitting set, the halfspaces are not informative.

---

## 3. Failed-run rescues

### W9-Z01 · GAIN-SKETCH

Rescues **`out_fp4`**, certified at Hard-20 `14/20` with Spark **`1x = 62.5`** and **`PF16k = 4,582`**.

**Plain-English Hook.** The FP4 MMA path stays. FP4 exponent error is a multiplicative tilt of the output, and that tilt is a low-dimensional function of the input. A four-dimensional sketch applies a per-channel gain in the epilogue and cancels the tilt.

**Exact Math.** For an output channel `i` of a projection quantized to FP4,

`y_i^{corr} = y_i^{fp4} · (α_i + β_i^T S x)`

`S` is `4 × d_in`, shared by the matrix. `α_i ∈ R`, `β_i ∈ R^4`. Fit by ridge least squares on `4,096` calibration tokens:

`min_{α,β} Σ_t ( y_i^{bf16}(x_t) − y_i^{fp4}(x_t) · (α_i + β_i^T S x_t) )^2 + 10^{−3}||β_i||^2`

`S`’s rows are the top `4` right singular vectors of the calibration activations, computed from a single Gram pass (`X^T X` in `d_in`, power iteration `8` steps). This is a multiplicative corrector. It is not an additive low-rank residual on `W`. The MMA operands, the FP4 packing, and the Spark kernel launch stay as in the killed run. Epilogue FLOPs per token: `4 d_in + 4 d_out`. For `d = 2,048` that is `1.6·10^4` FLOPs against a projection GEMV of `2 d^2 ≈ 8·10^6` FLOPs, a `0.2%` arithmetic add.

**Exact Expected Gain and Budget.** Storage per projection: `α` is `d_out · 2` bytes, `β` is `d_out · 4 · 2` bytes, `S` is `4 · d_in · 2` bytes. At `d_in = d_out = 2,048`: `4 + 16 + 16 = 36 KiB`. Across the out-projections that `out_fp4` actually touched, budget `< 4 MiB`. HBM per token: one extra read of `36 KiB` if it misses L2, `< 0.1%` of a multi-gigabyte expert read. Watts: epilogue hidden under the same `300 W` cap. Spark `48` SMs see the same FP4 main loop. Design point: **Spark plain `1x ≥ 61.9`** (the `62.5` path minus `1%`), **`PF16k ≥ 4,530`**, Hard-20 **`≥ 19/20`**, needle behavior unchanged. `sm_120` has no certified `out_fp4` `1x` in the brief. The same `0.2%` epilogue bound applies there if that kernel is run.

**Kill Test (`<30m`).** Refit on the Spark checkpoint that scored `14/20`. **PASS:** Hard-20 `≥ 19/20`, `1x ≥ 60.0`, `PF16k ≥ 4,400`, and the `255K`-class needle path still passes. **KILL:** Hard-20 `≤ 16/20`, or `1x < 58`, or `PF16k < 4,200`. Negative control: permute `β_i` across channels. Hard-20 must drop by `≥ 2` points. A constant-`α` ablation is reported beside the full fit. If `α` alone scores `≥ 19/20`, ship the constant and drop `S`. That is a smaller win, and the kill should say so.

### W9-Z02 · EDGEWORTH-E2M1

Rescues **`FP4_E2M1` KV**, Hard-20 `15/20`, with the `255K` needle already passing and the footprint `19.60 GiB` at `C4@262K`.

**Plain-English Hook.** Independent E2M1 rounding biases a close attention race even when the mean residual is small, because the float grid is logarithmic and the cells are skewed. An Edgeworth correction subtracts that skew in the score epilogue. No extra KV bytes are stored.

**Exact Math.** For a key whose E2M1 code is `c`, the relative reconstruction error `δ_c` has moments `μ_2(c)`, `μ_3(c)` measured offline by integrating the cell residual against the empirical histogram of that code (`16` codes, one histogram, not a per-token table). The score noise is multiplicative, `η ≈ z · δ_c` with `z = q · k_hat`. Cumulants `κ_2 = z^2 μ_2(c)`, `κ_3 = z^3 μ_3(c)`. The order-3 cumulant correction subtracted from the logit before softmax is

`Δ(z, c) = κ_2 / 2 + κ_3 / 6 = z^2 μ_2(c) / 2 + z^3 μ_3(c) / 6`

One Newton update uses `z = q · dequant(k)`. The softmax shift `Σ_j p_j Δ_j` is constant across keys and is omitted. Storage is `16 · 2` fp16 moments per head, `< 4 KiB` for a full layer, SMEM resident. KV layout, indexer, and the `19.60 GiB` footprint stay. Q4 and SEALKV3 can use the same epilogue with their own `16` or `16`-bin histograms. The kill is on E2M1 first.

**Exact Expected Gain and Budget.** Extra HBM per token: `0`. Extra FLOPs: two FMAs per scored key. At `512` indexed keys this is `~10^3` FLOPs, invisible next to `qmmf`. Plain `1x` and DFlash2 `1x` design point: `≥ 98%` of the FP4-KV kernel’s own `1x` (record that baseline in minute 1; the brief does not publish it). Watts unchanged, `≤ 300 W` on `sm_120`. Quality design point: Hard-20 `15 → ≥ 19`, needle still passes, `0` greedy flips on the `20` prompts’ committed tokens relative to a twice-run of this same corrected kernel.

**Kill Test (`<30m`).** Measure `μ_3` first. **KILL immediately** if every code has `|μ_3| < 0.15`. The third-order term is then decorative. If some code has `|μ_3| ≥ 0.4`, run Hard-20 and one needle. **PASS:** Hard-20 `≥ 19/20`, needle passes, `1x ≥ 98%` of the uncorrected FP4-KV `1x`, and ablating `μ_3` (keeping `μ_2`) costs `≥ 2` Hard-20 points. **KILL:** corrected Hard-20 `≤ 16/20`, or the `μ_3` ablation does not move Hard-20 (then skewness is not the `15/20` mechanism). Negative control: swap the moment table across codes. Hard-20 must fall back toward `15/20`.

---

## 4. Decode speed

Both ideas target the saturated identity: DFlash2 bytes per output token from `5.78 GB` down to `≤ 2.95 GB` on `sm_120`, and Spark C1 bytes from `4.15 GB` down to `≤ 2.28 GB`. Minute 1 measures DRAM bytes. If `sm_120` DFlash2 DRAM is already under `3.5 GB/token`, the bus premise is false and that idea’s speed claim is a **KILL** even if the kernel is pretty.

### W9-D01 · FIBER-ACCEPT

**Plain-English Hook.** The drafter predicts the fiber of the next token: the set of vocabulary items that share one expert set and one embedding ball. The fiber is a coarser random variable than the token, so more speculative steps fit in one weight read. The committed token is still the target model’s token.

**Exact Math.** Precompute fibers by union-find on the vocabulary. Token `a ~ b` when they share the layer-0 top-8 expert set on their embeddings and `||E_a − E_b|| ≤ δ`. Choose the largest `δ` such that a `1`-Lipschitz bound on the residual map (estimated by one Jacobian power iteration, constant `L`) satisfies `L · δ · n_layers ≤ ε_state` with `ε_state = 10^{−2}` in RMS. Each fiber has a centroid embedding. The draft head outputs a fiber id. Design size `F = 8,192` (`13` bits), head `d × F` instead of `d × V`. A burst of fiber-steps advances the state on centroids. A step is accepted while the true hidden state’s fiber equals the drafted fiber. The committed prefix is then exact-verified once, and `lm_head` is evaluated on the true hidden state restricted to the accepted fiber (`|fiber|` design point `≤ 64`).

Geometric model, large draft cap: current `E[A]_0 = 310 / 137.7 = 2.252` implies per-step accept `p_0 = 1 − 1/2.252 = 0.556` if launches are already one weight read. Target `606.84 / 310 = 1.957` requires `E[A] ≥ 4.41`, so `p ≥ 0.773`.

**Exact Expected Gain and Budget.** Plain `1x` with speculation off stays `137.7` (`sm_120`) and `65.85` (Spark). Design point `p = 0.80`, `E[A] = 5.0`:

- `sm_120` DFlash-fiber **`1x = 310 · (5.0 / 2.252) = 689 tok/s`** at the same `≤ 300 W`, because the union of experts in a fiber is exactly `8`, not the union across unrelated tokens. DRAM per output token `= 5.78 · (2.252 / 5.0) = 2.60 GB ≤ 2.95 GB`. Energy `300 / 689 = 0.44 J/token` versus `300 / 310 = 0.97 J/token`.
- Spark, applying the same fiber draft on top of the `65.85` C1 kernel: need `E[A] ≥ 119.8 / 65.85 = 1.82`. Design point `E[A] = 2.0` gives **Spark `1x = 132 tok/s`**. Draft head bytes are `F/V ≈ 3.3%` of `lm_head`, host side, not on the MoE bus.

**Kill Test (`<30m`).** Minute 1: DRAM bytes per output token, and fiber statistics (`F`, median fiber size, fraction of consecutive tokens that stay in one fiber). **KILL** if median fiber size is `1` (the relation never glues), or if `L·δ·n_layers` cannot be brought under `10^{−2}` with `F ≤ 16,384`. **PASS:** a `512`-token fiber-spec run records `E[A] ≥ 4.41` on `sm_120` and `≥ 1.82` on Spark, Hard-20 `≥ 19/20`, `0` mismatches between committed tokens and a non-spec reference on `20` greedy prompts, `sm_120` DFlash-fiber `1x ≥ 607` at `≤ 300 W`, Spark `1x ≥ 120`. Negative control: shuffle fiber ids. `E[A]` must collapse to the token-level baseline. If it does not, the draft head is ignoring the fiber.

### W9-D02 · PERSIST-ZIPF

**Plain-English Hook.** If the bus is full, the only quality-neutral way to double `1x` is to stop fetching expert bytes that L2 already proved hot. The bytes to pin are a fractional knapsack on measured reuse, which is optimal for a uniform matroid of cache lines.

**Exact Math.** Let expert stripe `i` (a contiguous `64 KiB` TMA box, GDDR7-friendly) have size `s_i` and per-token hit count `h_i` measured over `2,048` decode tokens. Value density is `h_i`. The persisting window of size `W_L2` (read from the device attribute, not assumed) is filled by greedy density order. Greedy is optimal for this fractional knapsack. Predicted DRAM per output token:

`B' = B − Σ_{i pinned} s_i h_i`

with `B` the measured baseline. The saturated target is `B' ≤ 2.95 GB` on `sm_120` DFlash2 and `B' ≤ 2.28 GB` on Spark C1. Numerics are identical to the certified kernel. There is no second quantizer and no drift term.

**Exact Expected Gain and Budget.** Quality: Hard-20, KL, and SHA stay on the certified point by construction. Watts: `≤ 300 W`, and DRAM power should fall as misses fall. Design point, only if minute-1 measurement shows `B ≈ 5.78 GB` and the knapsack removes `≥ 2.83 GB`:

- `sm_120` DFlash2 **`1x = 1,792 / B' ≥ 607 tok/s`**, plain `1x` scales by the same DRAM ratio from `137.7` (design `≥ 270 tok/s` if plain is equally bus-bound).
- Spark: need `B'` cut by `≥ 1.82×` from the measured C1 bytes. Design point **`1x ≥ 120 tok/s`** when the knapsack captures `≥ 45%` of expert DRAM (`b·h ≥ 0.451` in the identity).

VRAM: the window is cache, not an allocation. Extra state is the pin list, `< 64 KiB`.

**Kill Test (`<30m`).** `ncu` or CUPTI DRAM bytes on `256` DFlash2 tokens and `256` plain tokens, both chips. Build the knapsack. **KILL** if `sm_120` DFlash2 `B ≤ 3.5 GB` already (bus premise false), or if the optimal window removes `< 40%` of expert DRAM, or if the device exposes a persisting window `< 16 MiB`. **PASS:** after pinning, measured `B' ≤ 2.95 GB` on `sm_120` and the harness shows DFlash2 `1x ≥ 607` at `≤ 300 W`, Spark `1x ≥ 120`, Hard-20 `≥ 19/20`, greedy SHA unchanged versus the unpinned run. Negative control: pin the coldest stripes of the same total size. DRAM bytes must not fall. If they fall, the counter is wrong and the idea is unscored.

---

## 5. Prefill speed

### W9-P01 · TAYLOR-CLUSTER

**Plain-English Hook.** During prefill, many residuals sit in a small ball around a prototype token (repeated code, templates, headers). The layer map on that ball is a Taylor model: one exact evaluation at the center, a certified linear term for the neighbors, and an exact fallback when the remainder bound fails.

**Exact Math.** Write a layer as `f(x) = x + g(x)`. For a prototype `p` and `x` in a ball of radius `ρ`,

`g(x) = g(p) + Dg(p)[x − p] + R`, `|R| ≤ (Λ/2) ||x − p||^2`

`Λ` is a local Lipschitz constant of `Dg`, estimated per layer by finite differences along `4` random directions on `32` calibration tokens (`8` extra forwards per layer, offline). `Dg(p)` is stored as those `4` directional derivatives (JVP products), not as a `d × d` matrix: applying it is `4` saxpys. Certificate: if `(Λ/2)||x − p||^2 > 10^{−3} ||g(p)||` on any channel block, `x` becomes its own prototype and takes the exact expert path. Clustering is a single pass, greedy, in `R^d` at layer entry, radius `ρ` chosen as the largest value whose certificate accepts. Weight reads occur once per prototype, not once per token. GDN state is updated exactly for every token from the corrected residual. This does not coarsen the GDN scan and does not touch `α`.

Let `φ` be the fraction of tokens that are non-prototypes, and `b` the fraction of prefill time in the skipped expert GEMMs. Time factor `= 1 − b φ`. Need `b φ ≥ 0.381` on `sm_120` and `≥ 0.353` on Spark.

**Exact Expected Gain and Budget.** Design point `φ = 0.60`, `b = 0.65`: time factor `0.61`, speedup `1.64`.

- `sm_120` **`PF32k = 13,681 · 1.64 = 22,400 tok/s`** at `≤ 300 W`. Bytes removed from the `4,292 GB` premise: `0.39 · 4,292 ≈ 1,670 GB`.
- Spark **`PF16k = 4,426 · 1.64 = 7,260 tok/s`**, above `6,839`, if the same `φ, b` hold at `16k`.

Extra VRAM: prototype residuals, design `≤ 1/5` of the token slab, freed at layer end. Extra FLOPs on a non-prototype: `4 d` rather than a full expert GEMM. `1x` decode is untouched (`137.7` / `65.85`) because decode has no cluster of future tokens. `B=1` decode bandwidth is unchanged.

**Kill Test (`<30m`).** Profile `b` on one `32k` prefill. Cluster layer `24`. **KILL** if `b φ < 0.381`, or if `ρ` collapses so `φ < 0.2`. If the inequality holds, run that one layer exact versus Taylor on `1,024` tokens including a planted needle. **PASS:** max relative residual error `≤ 10^{−3}`, needle token’s layer output matches exact within `10^{−3}`, and the extrapolated `PF32k ≥ 22,100`, Spark `PF16k ≥ 6,839`. **KILL** the extrapolation if the one-layer error exceeds `10^{−3}`. Negative control: set `Λ = 0` (always accept the linear term). The needle layer must then exceed `10^{−3}` error. If it does not, the certificate is not binding and the speedup is an unguarded approximation.

### W9-P02 · LOG-FACTOR

**Plain-English Hook.** Parareal died because a coarse time propagator on a recurrence with `p90(α) ≥ 0.9991` walked away from the true state (`S` relative error `2–10×`). Dividing out the exact product of `α` leaves a Householder chain that is algebraically the same recurrence, scaled so one chunk can be the whole prompt. Every token is still applied once.

**Exact Math.** Scalar-or-diagonal decay pulled outside the gated update:

`S_t = α_t S_{t−1} (I − β_t k_t k_t^T) + β_t v_t k_t^T`

`P_t = Π_{i≤t} α_i`, `U_t = S_t ⊘ P_t` (per channel if `α` is diagonal). Then

`U_t = U_{t−1} (I − β_t k_t k_t^T) + (β_t / P_t) v_t k_t^T`

`log P_t = Σ log α_i`, and `log α = −ε − ε^2/2 − ε^3/3 − …` with `ε = 1 − α ≤ 9·10^{−4}` on the p90 mass, so the series to `3` terms is enough for FP32 (`ε^4/4 < 2·10^{−13}`). At `32,768` steps of `ε = 9·10^{−4}`, `Σ ε ≈ 29.5`, and `P_t = exp(−29.5)` is a normal FP32 number. The `U` recurrence is applied by the existing chunk GEMM, one chunk of length `32,768` (or the whole `16k` on Spark), exact, no coarse grid, no parareal correction. If the shipped recurrence is a dense non-diagonal transition that cannot be factored this way, the idea does not apply.

Speed comes from deleting chunk-boundary weight reloads and GDN state spills. If those are a fraction `r` of prefill time, speedup `= 1 / (1 − r)`.

**Exact Expected Gain and Budget.** Design point `r = 0.40` on `sm_120`: speedup `1.667`, **`PF32k = 13,681 · 1.667 = 22,800 tok/s`**, time `1.44 s`, bus bytes `≤ 2,580 GB` if the remaining work stays bus-bound, `≤ 300 W`. Design point `r = 0.36` on Spark: speedup `1.56`, **`PF16k = 4,426 · 1.56 = 6,910 tok/s`**. State buffer for one `U` chunk replaces `N_chunks` spill buffers. Decode `1x` is unchanged. The log-sum is `O(T)` FP32 adds per channel, `< 0.1%` of prefill FLOPs.

**Kill Test (`<30m`).** Minute 1: dump the recurrence from the fused kernel and the measured `r` (chunk-boundary DRAM that a single chunk would not reissue). **KILL** if `α` is not scalar or diagonal, or if `r < 0.35` on `sm_120`, or if `log P_t` underflows on a real `32k` trace. Otherwise run one layer, `32k`, FP32 sequential `S` versus one-chunk `U`, and compare final state. **PASS:** `||S_final − S_U|| / ||S_final|| ≤ 10^{−4}` (the parareal failures were `2–10`), Hard-20 `≥ 19/20` on a short decode that consumes this prefill, extrapolated `PF32k ≥ 22,100` and Spark `PF16k ≥ 6,839`. **KILL:** relative state error `> 10^{−3}`. Negative control: replace `P_t` by `1` (drop the factor). On a trace with `p90(α) ≥ 0.9991` this must move the final state by `> 10^{−3}` or the factor is not load-bearing and the speedup has to be explained some other way.

---

## 6. Extreme long context and lossless KV

### W9-C01 · MEDOID-RANK

**Plain-English Hook.** Needles survived FP4 and Q4 KV because they are one-token outliers. Hard-20 fell to `11–15/20` on QSA layers because the block indexer reordered whole blocks. Score blocks by an exact medoid key computed before quantization, and keep the FP4 body only for the mix.

**Exact Math.** For block `B` in a QSA layer, the medoid token is

`i* = argmax_{i ∈ B} Σ_{j ∈ B} exp(k_i · k_j)`

computed in BF16 at prefill. Store `k_{i*}` exactly as fp8 (`128` bytes per head per block at `d = 128`) and store the body as the existing E2M1 or Q4 payload. The indexer score of the block is `q · k_{i*}`, not a dot against dequantized FP4 keys. Inside a selected block, values stay on the quantized path. The medoid is an indexer key. It does not replace the block’s KV in the mix. Selection of `i*` is `O(|B|^2 d)` per block at prefill with `|B| = 128`, done once.

**Exact Expected Gain and Budget.** Extra store: `128` bytes · heads · blocks · QSA layers. At `8` heads, `12` QSA layers, block `128`, `1M` tokens: `10^6/128 · 8 · 12 · 128 = 96 MiB`. At `8M` tokens: `768 MiB`. The FP4 body is whatever the killed run already stored (`19.60 GiB` class at `262K`). Decode `1x`: the indexer reads `128` exact bytes instead of a FP4 key tile, so indexer HBM falls. Design point `≥ 99%` of the FP4-KV `1x`. Watts `≤ 300 W`. Quality design point: Hard-20 `≥ 19/20` while a `255K` needle still passes.

**Kill Test (`<30m`).** Autopsy first, on one QSA layer, `20` hard prompts, BF16 indexer versus FP4 indexer. Record Kendall `τ` of block rank and whether each Hard-20 miss coincides with a rank change in the top `32` blocks. **KILL the mechanism** if misses and hits have the same `τ` (quantization is not reordering blocks; the damage is inside the mix, and this rescue does not apply). **PASS:** `τ ≤ 0.85` on miss prompts and `τ ≥ 0.95` on hit prompts, then medoid indexing restores Hard-20 to `≥ 19/20`, the needle passes, and `1x ≥ 98%` of the FP4-KV baseline. Negative control: replace the medoid with a random token from the block, stored at the same fp8 width. Hard-20 must stay near `15/20`. If a random exact key also scores `19/20`, “exactness” is doing the work and the medoid definition is irrelevant. Report that honestly.

### W9-C02 · ENCLOSURE-BISECT

**Plain-English Hook.** Do not store quantized keys. Store the mean and radius of each block. The query’s score against every key in the block is an interval. If the intervals already separate the winning block, the needle is certified. If they do not, split only the ambiguous blocks and recompute those keys from the token tape.

**Exact Math.** Online, per block `B` of `256` tokens, per QSA head:

`m_B = mean_{k ∈ B} k`, `r_B = max_{k ∈ B} ||k − m_B||_2`

Discard the raw keys. For query `q`, every key score lies in

`[q·m_B − ||q|| r_B, q·m_B + ||q|| r_B]`

Block log-sum-exp is enclosed by

`[max lo, max hi + log|B|]`

The winning block is certified when its lower LSE exceeds every other block’s upper LSE by `> 0`. Otherwise bisect the tied blocks, recompute `m, r` from token ids through that layer’s `k` projection only, and repeat until the gap appears or `|B| = 1` (exact). Token tape is `uint32`, `4` bytes per token, shared across layers. Peak VRAM is weights plus one live block plus the enclosure table, because raw KV is never resident.

Enclosure store per block per head: `m_B` as `16` fp8 (a fixed random projection, `16 × d` matrix shared per head, `16·128·2 = 4 KiB` per head) plus `r_B` as fp16. `18` bytes per block per head. At `8` heads, `12` QSA layers, `8·10^6 / 256` blocks:

`32,768 · 8 · 12 · 18 = 56.6 MiB`

plus the token tape `8·10^6 · 4 = 32 MiB`. Total **`< 100 MiB`** beside weights, on both chips.

**Exact Expected Gain and Budget.** Decode `1x` on short prompts is the exact path (Hard-20 stays on the certified `19/20` kernel, `137.7` plain / `310` DFlash2 / Spark `65.85`). Long-context decode reads `18` bytes per block per head instead of a KV tile. A certified needle does one indexed recompute of `≤ 1%` of tokens. Design point: `5/5` needles at `1M` and a projected `8M`, with recomputed tokens `≤ 1%` of `N`. Recompute cost at `sm_120` prefill rates: `1% · 8·10^6 / 13,681 ≈ 6 s` once per query layer-group, not per layer, if the projection kernel is the only work. Prefill builds enclosures in the same pass as today’s prefill and does not add a second weight read. Watts `≤ 300 W`. Spark holds the same `< 100 MiB` table in UMA.

**Kill Test (`<30m`).** `sm_120`, online enclosures, planted needles at `256K` and at `1M` (the `1M` path already fits a `71 GiB` run). **PASS:** `5/5` needles certified, the certified block contains the needle span, recomputed tokens `≤ 1%` of `N`, Hard-20 on a short prompt stays `≥ 19/20`, enclosure table at `1M` measures within `20%` of `56.6 · (1/8) = 7.1 MiB` for `12` layers and `8` heads. Extrapolate linearly to `8M` and **KILL** the `8M` claim if the `1M` recompute fraction exceeds `1%` (an `8M` run that refines everything will not finish as a decode product). **KILL** if `> 5%` of blocks refine on the needle queries. Negative control: replace `r_B` by `0`. Certifications must appear and must be wrong on at least one needle. If `r_B = 0` still returns the right span, the enclosure is not what is selecting the block.

---

## Adversarial review

**Request:** Fourteen novel Wave-9 moonshots, four universal, two quant, two zombie rescues, two decode, two prefill, two long-context, each with math, budgets, and a `<30m` kill bar, deduped against the supplied `571`.

**Verdict:** COMMENT

### Spec coverage

- [x] Exactly `14` ideas, prefixes `W9-U01..U04`, `W9-Q01..Q02`, `W9-Z01..Z02`, `W9-D01..D02`, `W9-P01..P02`, `W9-C01..C02`.
- [x] Each has hook, math, `1x`-first budget, and a numeric PASS/KILL bar.
- [x] Killed solos are rescue-only: `out_fp4` via `W9-Z01`, `FP4_E2M1` KV via `W9-Z02`. Parareal is not rerun. `W9-P02` is the exact integrating factor.
- [x] No antipodal `CB_MCG` table. `p90(α) ≥ 0.9991` is an input to `W9-P02`, not something the idea assumes away.
- [ ] Full AIME25 / GPQA / LCB v6 at GSQ-RCO’s `99.6%` is a hypothesis. The `30`-minute bars are proxies (`8+8` and Hard-20). A `30`-minute window does not honestly contain the full suites.
- [ ] `8M` prefill is not claimed inside `30` minutes. `W9-C02` certifies at `1M` and extrapolates.

### Findings

- `W9-D01` and `W9-D02` can both pass their minute-1 DRAM measurement and still miss `607` if expert bytes are a minority of the `5.78 GB`. The kill bars already encode that. Do not implement past a failed inequality.
- `W9-Q01` / `W9-Q02` at `< 1.90 bpw` are aimed at argmax distortion because MSE is rate-limited by the stated `0.1–0.2 dB` QTIP gap. If the lab wants an MSE win at `1.8 bpw`, these two ideas will not provide it.
- `W9-P01` speed is an extrapolation from one layer’s `φ`. It is not a measured `PF32k`.

### Edge cases checked

- Bus not saturated: speed kills die in minute 1. Specified.
- GDN decay not scalar or diagonal: `W9-P02` dies in minute 1. Specified.
- Fiber size `1`, persisting window tiny, medoid rank uncorrelated with misses, `|μ_3|` tiny: each has an early KILL. Specified.
- Greedy `0`-drift versus sampled localization: `W9-U02` bypasses greedy. Specified.

### Verification run

- No GPU command was run. This wave is a proposal, not a kernel change. Exit code: none. All tok/s figures above are design-point arithmetic from the certified baselines in the brief.

### Residual risk

- WATCH: dedup against the `571` is by mechanism as read in the prompt. A ledger entry that describes the same math under a title the prompt truncated could still collide.
- WATCH: `W9-D02` depends on a persisting-L2 window the brief does not size. The kill reads the device attribute rather than assuming one.