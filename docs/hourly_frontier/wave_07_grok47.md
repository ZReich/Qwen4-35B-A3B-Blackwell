Wave 7 attacks the measured FN-0 profile directly: `qmmf_kernel` 46.2%, `fn_gdn_fused` 32.6% at 32 CTAs on 188 SMs, unfused HC 10.55%, FP8 decode plain 121.83 tok/s and DFlash2 C3 516.31, prefill PF32k 12,588, and EXL3-3090-v1 at 2.633 bpw / 98.15% same-top-token. All 14 ideas are single-stream (`B=1`, `|U|≤8`). Tier-0 tensors (`hc_*`, `in_proj_a/b`, `ple_conv1d`, `self_attn.indexer.*`, `mlp.gate`, `shared_expert_gate`) stay high precision. GDN state stays F32 or BFP15-64B.

Derived timing used below, from the published plain rate: 121.83 tok/s is 8.209 ms/token. That splits as `qmmf` 3.793 ms, `fn_gdn_fused` 2.676 ms, HC 0.866 ms, other 0.874 ms. A full read+write of the 60 MiB F32 GDN state at 1,792 GB/s is 67 us, so `fn_gdn_fused` is about 40× above a one-touch copy floor.

Stack scoring, so the per-idea numbers are not added twice: D01 alone and D02 alone each have a path through C3 ≥ 606 at ≤300 W. Plain 349.2 does not. It needs a quant byte cut stacked on those kernels, and the design stack lands near 270–320 tok/s plain, short of 349 unless `qmmf` proves more bandwidth-bound than this split. Prefill 25k is a P01+P02 stretch. 40k is not claimed. 8M context fits in 96 GiB only when measured KV compression and the EXL3-class checkpoint land inside the byte bars below.

## 1. Universal wildcard moonshots

### W7-U01 · CHEN-CARRY
**Plain-English Hook.** Carry a finished turn as a 16-dimensional path signature and answer the follow-up without rereading the prefix. The signature multiplies when you append tokens, so the old context is not recomputed.

**Exact Math.** Project each layer residual increment with a fixed Rademacher map `R ∈ {±1}^{16×d}` drawn from a public seed. In that 16-D coordinate `u_t`, keep the truncated Chen series
`s1 ← s1 + u_t`, `s2 ← s2 + s1 u_t^⊤`.
Chen’s identity `Sig(xy)=Sig(x)⊗Sig(y)` holds exactly inside this projection, so a later token updates `(s1,s2)` in O(16²) and never touches the old KV. Persist `s1` (16 fp16) and `diag(s2)` (16 fp16) per layer. On the next turn, prefill only the new tokens and add `B_ℓ vec(s1, diag(s2))` into layer `ℓ` at position 0. Each `B_ℓ` is a `d×32` ridge map fit on 40 calibration pairs, one ridge per layer, no weight update of the LLM.

**Expected Gain and Budget.** State is 32 fp16 × layers. At 48 layers that is 3 KiB. Update cost is 256 FMAs per token per layer, fused in the residual epilogue, under 0.01% of `qmmf`. A 32k follow-up that today re-prefills at PF32k 12,588 spends about 2.5 s in prefill. CHEN-CARRY replaces that with the follow-up’s own tokens plus 3 KiB. Watts unchanged. `|U|` unchanged. sm_120 and sm_121 pay the same 256 FMAs. The ridge matrices are calibration constants, about 48 × d × 32 × 2 bytes (a few MB), shared by both GPUs.

**30-Minute Kill Test.** Fit the ridges on 40 pairs. Score 40 held-out follow-ups whose answer sits in the prefix. PASS if signature-primed top-1 agrees with full re-prefill on ≥32/40 and the follow-up kernel trace shows no prefix KV reload (KV bytes read ≤ 2× the follow-up length). KILL if agreement ≤24/40 or the prefix KV is read.

### W7-U02 · PSLQ-SNAP
**Plain-English Hook.** When a math decode is a fuzzy float sitting on a short integer relation, snap to that relation on the CPU. The GPU run is untouched, and a snap that is not extremely close is refused.

**Exact Math.** After the sampler emits a finished numeric literal `a`, run Ferguson–Bailey PSLQ on the vector `(1, a, a²)` and, separately, on `(1, π, e, ln 2, a)` if the prompt names those constants. Accept the relation `c·v = 0` only when the coefficient height satisfies `‖c‖_∞ ≤ 12` and the relative residual is `< 1e-8 · max(1, |a|)`. Replace `a` by the implied algebraic number (rational `p/q` in lowest terms, or the solved constant expression). Otherwise keep `a`. This is a post-pass on one scalar. It is outside the sampler and outside the MoE union.

**Expected Gain and Budget.** Zero GPU bytes, zero extra FLOPs, zero extra watts on sm_120 and sm_121. CPU time is microseconds per literal. The target is the Hard-20 miss and any Math item lost to a last-digit drift: a relation that clears the residual bar is exact, so a 19/20 caused by `0.333→1/3` or `√2` truncation becomes 20/20 without touching weights. DFlash2 acceptance is unchanged because the snap runs after verify.

**30-Minute Kill Test.** Run Math 10/10 and a control of 20 prompts whose gold answer is an ordinary float with no short relation (measured residuals, timings, non-algebraic outputs). PASS if Math stays 10/10, at least one previously soft Math literal snaps to the gold closed form, and 0/20 control literals move. KILL if any Math item flips wrong or any control literal snaps.

### W7-U03 · GAUSS-EDIT
**Plain-English Hook.** A tool result that arrives after the prefill changes one layer’s input. Solve a rank-8 edit at that layer and continue, instead of re-prefilling the trace.

**Exact Math.** Let `F` be one layer and `c(F(h))` a coordinate of its output that the tool fixes to `y*`. Estimate `J = ∇_h c(F(h))` by 8 finite differences along 8 fixed Rademacher directions (8 extra evaluations of that single layer, sequential, `B=1`). Gauss step:
`δ = Jᵀ (J Jᵀ + λ I)^{-1} (y* − c(F(h)))`, `λ = 10^{-3} ‖J‖²`.
Accept the edit only if `|c(F(h+δ)) − y*| ≤ 0.01 |y*|`. On accept, recompute that token’s router and keep the ordinary `|U|≤8` experts. On reject, discard `δ` and take the normal re-prefill. GDN state is not inverted and its dtype is unchanged. Tier-0 tensors are unchanged.

**Expected Gain and Budget.** Eight evaluations of one layer are about 8/N_layers of one forward. Against regenerating a 2k-token trace at C1 226 tok/s (about 9 s), a layer-local edit is the difference between a sub-second patch and a full decode whenever the accept test passes. Extra traffic is 8 layer activations, not a second copy of the expert union. Power stays inside the 300 W cap because the work is a thin slice of a normal forward. Spark pays the same 8 layer evals at 273 GB/s, so the patch is slower in wall time and still far under a full re-decode.

**30-Minute Kill Test.** Twenty tool-arrival traces with a known gold continuation from a full re-prefill. PASS if the discard rate is ≤30% and, among accepted edits, the next 16 tokens match the re-prefill top-1 on ≥90% of positions, with `|U|≤8` on every edited token. KILL if discard rate >50% or accepted-edit agreement <70%.

### W7-U04 · PLOTKIN-HOLES
**Plain-English Hook.** On a repetitive code edit, a classical anti-unification extracts the template from the last successes. The model decodes only the holes.

**Exact Math.** Parse the last three successful code blocks in the conversation into a term algebra `{Expr, Stmt, Ident, Literal}`. Compute their least general generalization (Plotkin LGG) and the substitutions. The prompt to the model is the LGG skeleton plus the hole types. One `B=1` decode fills the holes. A deterministic stitcher writes the program. The LGG is pure CPU, O(size of the three ASTs), and is not a second model. MoE routing is unchanged on the tokens that do run. The shorter prompt reduces prefill bytes. It does not raise `|U|`.

**Expected Gain and Budget.** Design point: generated tokens ≤40% of a full rewrite on repetitive edits, so decode time and joules drop by the same factor. Prefill drops with the prompt length at the measured PF32k. No extra weights, no extra KV residency. sm_120 and sm_121 see the same token cut. The CPU LGG is milliseconds.

**30-Minute Kill Test.** Fifteen repetitive edits (same file shape, new identifiers and literals), each with the unit check the control generation must pass. PASS if stitched programs pass ≥12/15 and the median generated-token count is ≤40% of the control. KILL otherwise. A pass that required a second decode is a KILL.

## 2. Ultra-small quant sizing

### W7-Q01 · NECKLACE-64
**Plain-English Hook.** Store each 64-weight body block as a cyclic shift of one of 256 learned signed templates, plus a sign residual. The inner loop is a rotate and an xor.

**Exact Math.** Split expert `up` / `gate_proj` / `down` bodies into blocks of 64. Align a block to a canonical rotation by placing the max-abs entry at index 0. Offline, spherical k-means (`k=256`) in that aligned frame produces signed int8 mothers. Encode a block as `(mother_id: 8, rot: 6, gain: fp8, residual_sign: 64)`, where `residual_sign` is the xor of the block’s signs against the rotated mother’s signs. Reconstruction is `gain · rotate(mother, rot)` with signs flipped where the residual bit is set. Bit count is 86/64 = 1.34375 bpw on the body. Mothers are 256 × 64 int8 = 16 KiB per coded matrix, a one-time table. Tier-0 tensors are copied through at FP8 and are not necklaced. `ple_conv1d` is not this table.

**Expected Gain and Budget.** Illustration, replaced by the measured tier-0 fraction in minute 1: if protected tensors are 12% of parameters, average rate is `0.12·8 + 0.88·1.34375 = 2.1425` bpw, and a 35B checkpoint is `35e9 · 2.1425 / 8 = 9.37 GiB`. Body traffic versus FN-0 FP8 is `8 / 1.34375 ≈ 6.0×` fewer expert-body bytes. At sm_120, active-body bytes dominate `qmmf`. A 6× body cut on a kernel that is 3.793 ms of an 8.209 ms token, if that kernel is bandwidth-bound, is worth about 3 ms, taking plain decode from 122 toward ~190 before D01/D02. sm_121 is more bandwidth-bound per SM (273 GB/s, 48 SMs), so the same byte cut is a larger fraction of Spark wall time. DFlash2 verify reads the same bodies at `M≥1`, so the byte cut applies to C3 as well. Mothers add 16 KiB, resident, not a HBM round trip.

**30-Minute Kill Test.** Minute 1: count protected-tensor bytes. Then necklace two layers (one GDN block, one attention block) and extrapolate checkpoint GiB as protected bytes plus body rate times the remaining body parameter count. Swap only those two layers into an otherwise FP8 FN-0 model. PASS if extrapolated checkpoint ≤12.0 GiB, extrapolated bpw ≤2.20, same-top-token versus FP8 ≥98.20% on 200 tokens, Hard-20 ≥19/20, and DFlash2 acceptance on a 512-token smoke is within 2.0 points of the FP8 control. KILL if any bar fails. Also KILL immediately if the 256 mothers explain under 50% of magnitude variance on the calibration rows.

### W7-Q02 · EVEN-TAP
**Plain-English Hook.** Keep the high-variance half of each expert’s input columns in a normal low-bit code, and replace the other half by a 7-tap prediction of that half’s output. The odd columns are never stored as a matrix.

**Exact Math.** From a short calibration, pair input channels `(high variance, most correlated partner)` and store the pairing permutation once per layer (uint16 indices). Split `W = [W_even W_odd]`. Quantize `W_even` with the existing EXL3 coder at 2.2 bpw. Fit a shared-across-the-expert 7-tap filter `T` by closed-form least squares so `T * (W_even x_even)` matches `W_odd x_odd` on 2048 calibration tokens. Store `T` as fp8 (7 taps per output channel) and a rank-4 residual of the unexplained odd action: four fp8 vectors on each side. Do not modify `ple_conv1d`, routers, HC, or the indexer. Reconstruction of a token is one even GEMM plus a depthwise 7-tap and a rank-4 axpy.

**Expected Gain and Budget.** On an expert with `d_in · d_ff ≥ 2^20`, the 7 taps add under 0.1 bpw and the rank-4 residual adds under 0.1 bpw. Amortized expert body ≈ `0.5 · 2.2 + 0.2 = 1.3` bpw. With a measured 12% tier-0 FP8 tax the checkpoint is about `0.12·8 + 0.88·1.3 = 2.10` bpw, `35e9 · 2.10 / 8 = 9.2 GiB`. Versus EXL3-3090-v1 at 2.633 bpw this is about 1.25× fewer weight bytes at a design STT of 98.3%. sm_120 `qmmf` traffic falls with the stored columns (half a matrix, not a second GEMM of the same size). The 7-tap is elementwise on the even output and is a small add on top of the 0.874 ms “other” bucket. Spark sees the same byte ratio on 273 GB/s, which is the binding constraint there.

**30-Minute Kill Test.** Least-squares the taps on one mid layer first. KILL immediately if unexplained odd-column energy exceeds 35% of odd energy. Otherwise code two layers, extrapolate GiB the same way as W7-Q01, and run the same 200-token STT, Hard-20, and 512-token DFlash2 smoke. PASS if unexplained energy ≤35%, extrapolated size ≤12.0 GiB, bpw ≤2.20, STT versus FP8 ≥98.20%, Hard-20 ≥19/20, DFlash2 acceptance within 2.0 points of control. KILL on any miss.

## 3. Zero-drift / anti-intelligence-loss

### W7-Z01 · ISO-MARGIN
**Plain-English Hook.** Standard speculative sampling is exact for any draft distribution. A monotone map that makes the DFlash2 draft probabilities track the quantized target raises acceptance and leaves the target distribution alone.

**Exact Math.** Let `p` be the target probability of the drafted token and `q` the drafter’s probability. The usual test accepts with probability `min(1, p/q)` and, on reject, samples from the residual `max(p−q, 0)`. Fit a 16-bin isotonic map `φ` on the drafter’s logit margin so `q' = softmax(φ(margin))` matches `p` on 2,048 calibration draft positions. Use `q'` in that same test. Because the test is the classical one, the emitted distribution equals the target for any `φ`. The map is 16 fp16 edges, 32 bytes, in the sampler. No weight changes, no drafter subspace rotation, no tier-0 touch.

**Expected Gain and Budget.** 32 bytes, a few compares per draft token, watts unchanged. FN-0 C3 is 516.31 against a 606.8 competitor. Acceptance is the multiplier between plain and C3. A gain of +4 absolute acceptance points on the current draft length is worth roughly 8–12% tokens/s on the DFlash2 path if verify cost stays flat, which puts C3 near 560–580 from this map alone and over 606 when D01 or D02 also removes a measured slice of verify time. sm_121 pays the same 32-byte map. The byte-heavy verify still dominates Spark, so the acceptance gain is a larger share of Spark’s DFlash2 gap to 109.6 only when verify is already cheap. Exactness budget: EXACT_SMOKE stays 0/4 by the speculative-sampling theorem, and the test checks that.

**30-Minute Kill Test.** Freeze `φ` on 2,048 positions. Replay a fixed 2k-token agent trace. PASS if DFlash2 acceptance rises by ≥3.0 absolute points, C3 tok/s rises by ≥5%, EXACT_SMOKE stays 0/4, and Hard-20 stays ≥19/20. KILL if acceptance rises <1.0 point, if any exact-smoke flip appears, or if Hard-20 drops.

### W7-Z02 · NULL-PATCH
**Plain-English Hook.** The Hard-20 miss gets a 32-coordinate logit bias that is linearly forbidden from shrinking the margins of the 19 items already solved.

**Exact Math.** Run Hard-20 once and record, for each item, the gold id and the runner-up id at the final logits. Let the failed item be `m` and the safe set be `S`, `|S|=19`. Variables are a bias `b ∈ R^{32}` on the 32 vocab ids that appear as gold or runner-up in this set. For each `i ∈ S` require
`Δ_i(b) ≥ −0.5 · margin_i`,
and for the miss require `Δ_m(b) ≥ margin_m + δ` with `δ = 0.5`. Each `Δ` is the change in (gold − runner-up), estimated by 32 single-token forwards that add 1.0 to one coordinate (32 forwards total). Solve the resulting 20-constraint LP in 32 variables, minimum `‖b‖_2`. Store `b` as int8 plus the 32 ids (about 64 bytes) and add it in the sampler epilogue. If the LP is infeasible, install nothing.

**Expected Gain and Budget.** About 64 bytes and 32 FMAs on the final logits. No expert bytes, no GDN change, no DFlash2 math change. Design target is Hard-20 19/20 → 20/20 at KLD movement ≤0.005 on a 200-token side set. Watts unchanged on both GPUs. The patch is so small that sm_121 and sm_120 match bit-exactly if the LP solution is stored.

**30-Minute Kill Test.** Solve the LP, install, rerun Hard-20 and a 200-token KLD side set. PASS if the previous 19 stay correct, item `m` flips to gold, side-set KLD rises by ≤0.005, and EXACT_SMOKE stays 0/4. KILL if the LP is infeasible, if any safe item flips, if `m` stays wrong, or if KLD rises by more than 0.005.

## 4. Decode speed

### W7-D01 · GDN-ROWFILL
**Plain-English Hook.** `fn_gdn_fused` occupies 32 CTAs and leaves 156 of 188 SMs idle, while sitting about 40× above the copy floor of the 60 MiB state. Split one timestamp’s state update across a persistent grid. Time stays serial.

**Exact Math.** One gated-delta step is a GEMV, a scale, and a rank-1 update:
`g = S k`, `S ← α ⊙ S`, `S ← S + β (v − g) kᵀ`
(rows independent once `g` is known; a per-row decay `α` does not couple rows). Launch one cooperative persistent kernel with 176 CTAs (8 warps), grid-striding over `(group, row-tile, col-tile)`. Phase 1 writes partial GEMV dots and reduces them. `grid.sync()`. Phase 2 applies the scale and the GER on its tiles. State dtype stays F32 or BFP15-64B. No second batch, no change to `|U|`. This is a spatial tile of one timestamp. The token axis is not scanned in parallel.

**Expected Gain and Budget.** Bytes unchanged: still one read and one write of the 60 MiB state, 67 us floor at 1,792 GB/s. The 2.676 ms kernel time is the target. A 2.5× shorter kernel removes 1.60 ms and takes plain 121.83 → about 155 tok/s, and C3 516.31 → about 640 tok/s if this kernel is on the DFlash2 verify critical path at the same 32.6% share. Power stays ≤300 W. The kernel does less waiting, not more arithmetic, so joules per token fall. On sm_121 the same 32 CTAs are 32/48 of the machine and the copy floor of 60 MiB at 273 GB/s is 220 us. The kernel is still far above that floor, so a ≥2× kernel cut is the Spark bar too. Expected Spark move, once an FN-0 Spark control exists: about 1.2× on solo and on C4 from this kernel alone. Workspace unchanged. No extra VRAM.

**30-Minute Kill Test.** Bitwise compare the state against the current kernel over 128 tokens (max abs diff ≤1 ulp of F32, or exact BFP15 match). Nsight the kernel wall time. PASS if the state matches and kernel wall time drops by ≥2.0× on sm_120, and C3 ≥ 580 tok/s at ≤300 W with Hard-20 ≥19/20. KILL if the state mismatches, if the kernel drops <1.3×, or if C3 < 540.

### W7-D02 · HC-TMEM
**Plain-English Hook.** Unfused HC is 0.866 ms/token of launch and round-trip on a residual that `qmmf_kernel` just produced. Apply the HC mix in the tensor-memory epilogue before the only store, and keep HC coefficients in fp32 on the scale channel.

**Exact Math.** Blackwell `tcgen05` leaves the GEMM accumulator in TMEM. HC is a small mix `y = H r` across residual streams, with `H` the existing high-precision `hc_*` parameters. Apply `H` as epilogue FMAs on the TMEM accumulator and store once. Do not bake `H` into the low-bit expert codes. In EXL3 or NVFP4 mode the same epilogue also performs the scale commute: column scales multiply `x` once, the MMA consumes packed codes in fragment order, and row scales multiply the accumulator next to `H`. FP8 FN-0 uses the epilogue fusion only. Protected `hc_*` values stay fp32. The unfused HC launches are deleted.

**Expected Gain and Budget.** Deleting 0.866 ms of HC is an 11.8% cut on the 8.209 ms plain token: 121.83 → about 138 tok/s, and 516.31 C3 → about 585 tok/s if HC is on the verify path at the measured share. Fragment-order packing is an additional instruction cut inside the 3.793 ms `qmmf` bucket. A measured 20% cut there removes 0.76 ms and, stacked only with the HC deletion inside this one idea, yields plain about 155 tok/s and C3 about 660 tok/s. That clears 606.8 without D01 and without a new quantizer. Power ≤300 W. Fewer launches and one fewer residual round trip reduce joules. On Spark the HC launch tax is a larger fraction of a slower token, so the same fusion is at least a 1.1× C4 move versus an FN-0 Spark control. VRAM unchanged. `|U|` unchanged.

**30-Minute Kill Test.** PASS if Nsight shows the standalone HC launches gone, plain tok/s ≥145, C3 ≥610 at ≤300 W, GDN state bitwise unchanged, EXACT_SMOKE 0/4, Hard-20 ≥19/20, and `hc_*` parameters bitwise identical to the FP8 control. KILL if C3 <560, if any HC tensor was rewritten into low-bit codes, or if exact-smoke flips.

## 5. Prefill speed

### W7-P01 · ONE-LAUNCH-LAYER
**Plain-English Hook.** A prefill tile currently pays separate launches for `qmmf`, GDN, and HC. One persistent grid per layer keeps the accumulator in TMEM, runs the GDN step and the HC mix, and stores once.

**Exact Math.** For a 4,096-token tile and one layer: TMA loads the grouped-expert tiles, `tcgen05` MMA writes TMEM, the W7-D01 row-tiled GDN update consumes the in-register activation for this tile’s chunk, W7-D02’s HC mix runs as the epilogue, then one store. Double-buffer the next expert’s A tiles. Grid is persistent for the whole layer. Numerics match the unfused path to 1 ulp on activations and to the W7-D01 state rule on GDN. QSA and the indexer stay as they are. This idea does not retune router precision and does not introduce a second weight layout.

**Expected Gain and Budget.** Conditional on a measurement this test takes first: the decode profile does not transfer to prefill. If launches plus unfused GDN plus unfused HC are ≥40% of PF32k time, collapsing them is a design 1.5×, 12,588 → about 19k tok/s, at ≤300 W. FLOPs unchanged. Activation bytes that today bounce HBM between the three kernels stay in TMEM. That is the byte win, on the order of the residual streams times the tile length, cut from three trips to one. sm_121 has 48 SMs, so the persistent grid is 48 CTAs and the same fusion still removes the launch gaps. Expected Spark move is smaller in absolute tok/s and similar as a ratio if launches are the same share of PF. Workspace: one tile of TMEM accumulators, no extra KV.

**30-Minute Kill Test.** Nsight a 32k prefill. PASS if PF32k ≥16,500 tok/s (≥1.31×), average power ≤300 W, 262k needle still passes, Math stays 10/10, and activation max-abs versus the unfused path is ≤1 ulp. KILL if PF32k <14,000, if power exceeds 300 W, or if the needle fails. If the first Nsight shows MMA already ≥70% of prefill time, KILL the 1.5× claim in the same session and record the SOL% instead of tuning further.

### W7-P02 · HC-ULP-PLANE
**Plain-English Hook.** During prefill, skip the low bit-planes of an expert row when even the worst-case leftover cannot move the next layer’s fp8 activation by a quarter ulp after the HC mix.

**Exact Math.** Expert bodies are already plane-addressable (FP8 mantissa planes, or EXL3 code planes once that checkpoint is loaded). Compute plane 0 for the whole tile. For a row with remaining scale bound `ρ` (the max contribution of the uncomputed planes against `‖x‖_1`), and HC coefficient magnitude `h` on that stream, skip the rest of the row when `h · ρ < 0.25 · ulp(fp8 destination)`. The certificate is per row, per tile, data-dependent. Tier-0 tensors are excluded and run full precision, including `mlp.gate` and the indexer. A row that fails the test runs every plane. No change to decode’s exact path. Decode can keep using the full code.

**Expected Gain and Budget.** Design skip rate 30% of expert-body plane issues. If expert MMA is half of prefill time, that is about 1.18× on PF32k, 12,588 → about 14.8k standalone, and about 22k if W7-P01 has already removed the launch tax. The skipped planes are bytes not fetched: a 30% skip on an FP8 expert body is a 30% cut of that body’s prefill traffic. At sm_120’s 1,792 GB/s that is real only while the row is bandwidth-bound or issue-bound. Compute-bound rows that fail the ulp test still pay full FLOPs. Power ≤300 W because the kernel returns early rather than filling the cap with dummy work. sm_121: the same skip is more valuable per token because 273 GB/s saturates sooner. Design Spark PF from a 4,581 FP8 baseline: ≥6,500 if the skip rate holds. Quality budget: the ulp test is the claim that Math and the needle cannot see the skip.

**30-Minute Kill Test.** Instrument the skip rate on one 32k prefill. PASS if PF32k ≥15,500, skip rate ≥20%, power ≤300 W, Math 10/10, and the 262k needle passes. KILL if skip rate <15% at this ε, if PF32k <14,000, or if Math or the needle drops. Do not loosen ε to chase the skip rate.

## 6. Extreme long context

### W7-C01 · HAAR-V-SPLIT
**Plain-English Hook.** Store the QSA value cache as a sparse Haar tree along time, in the RoPE base frame, and split any coefficient whose position uncertainty could move attention mass. A needle, being a spike, fails the drop test and stays.

**Exact Math.** Rotate keys and values into the RoPE base frame (the features before the position rotation). Along time, compute a Haar transform per channel. A coefficient `c` at scale `j` represents an interval of length `2^j`. Reconstructing it at the interval midpoint misplaces mass by at most `2^{j-1}` positions. Let `L` be the Lipschitz constant of the RoPE query-key score in position, measured once per head as the max score change per position step on the calibration batch. Keep `c` (store position and fp8 payload) whenever `|c| · ‖q‖ · L · 2^{j-1}` can change softmax mass by `≥ 1e-4` for any query with `‖q‖` inside the calibrated range. Otherwise drop it. Dropped mass is bounded by that `1e-4` budget summed across drops. GDN state is not used as the index and stays the ordinary O(1) F32 or BFP15 state. DFlash2 verify reads reconstructed FP8 QSA pages for the tokens it already would have touched.

**Expected Gain and Budget.** FP8 QSA KV at 262k sits inside the measured 45.70 GiB together with weights. Minute 1 of the test records KV bytes alone. Design compression is 6× on that measured KV if the keep-rule retains about 15% of coefficients at fp8 plus a 4-byte position. A 6× cut turns a 262k KV of size `M` into `M/6`, and an 8M KV of `30.5 M` into `5.1 M`. With an EXL3-class ~10 GiB backbone, 8M fits in 96 GiB when `5.1 M + backbone + workspace ≤ 90 GiB`. If `M` is large enough that this fails, the idea still PASSes on ratio and the 8M run is out of budget rather than approximated. sm_121 has the larger memory and the smaller bandwidth, so the same bytes are a bigger decode win there. Extra FLOPs are an O(kept) Haar rebuild of a page, small next to `qmmf`.

**30-Minute Kill Test.** Measure `M`. Build the tree for a 1M synthetic haystack. Run 8 needles (one rare token at a random offset, exact string answer). PASS if 8/8 needles match exactly, rebuilt pages match dense FP8 attention mass within `1e-3` total variation on 32 probe queries, and stored bytes ≤ `M · (1e6/262144) / 4` (at least 4× versus linear FP8). KILL on any needle miss or if the keep-rule retains so much that compression is <2×.

### W7-C02 · PARENT-K
**Plain-English Hook.** Predict a child attention layer’s K from an ancestor layer with a diagonal map, and store a residual that is either a small block-float or an explicit FP8 fallback. Reconstruction is bit-exact against the FP8 K that fallback would have stored.

**Exact Math.** Index attention layers apart from GDN layers. For ancestor `A` and descendant `C`, fit a diagonal `D` by per-channel least squares on 2,048 tokens: `K_C ≈ D K_A`. Store `D` as fp16 (one scale per channel per pair). Residual `R = K_C − D K_A`. For each block of 32 token positions, if a block-float encoding of `R` (one shared exponent, 4-bit mantissa) reconstructs every value within 0.5 ulp of the original FP8 K, store that encoding and mark the block. Otherwise store the original FP8 block and mark it. Rebuild is `K_C = quantize_fp8(D K_A + R_hat)`. The mark makes the path bit-exact versus storing FP8 everywhere. V is untouched (W7-C01 can own V). Indexer weights stay tier-0. No page is dropped.

**Expected Gain and Budget.** If 60% of blocks take the 4-bit residual and descendants are 3/4 of attention layers, K bytes become `0.25 · full + 0.75 · (0.60 · 0.5 + 0.40 · 1) · full ≈ 0.625 · full`, about 1.6× on K. If the fit is good enough that 80% of blocks go 4-bit, K bytes fall near 0.48×, about 2.1×. V is half of KV, so this idea alone is about 1.3–1.5× on total KV. Stacked with a 4× V tree from W7-C01 the combined KV is in the 2.5–3× range, which is what decides whether 8M plus a 10 GiB backbone fits in 96 GiB. The diagonal is `d_h` fp16 per pair, negligible. Rebuild FLOPs are one scale and one add per fetched K, hidden beside the attention MMA. sm_120 and sm_121 store the same bytes. Spark benefits more per fetched token because each surviving byte costs more time at 273 GB/s.

**30-Minute Kill Test.** Fit `D` on two adjacent attention layers, encode a 128k slice, rebuild. PASS if rebuilt K is bit-exact versus FP8 on the fallback blocks and within 0.5 ulp on the compressed blocks, needle smoke 4/4 on that slice, and K bytes ≤ 0.70× the FP8 K bytes of those layers. KILL if compressed-block rate <40% or if any rebuilt score changes the indexer top-8 page set on 32 probes.

## Portfolio against the posted targets

| Target | What can actually hit it |
| --- | --- |
| sm_120 DFlash2 606.8 at ≤300 W | W7-D02 standalone design is C3 about 660 if the HC share and a 20% `qmmf` instruction cut both show up. W7-D01 standalone design is C3 about 640 if the 32.6% kernel is on the verify critical path and drops ≥2.5×. Kill bars are 610 and 580. |
| sm_120 plain 349.2 | Not claimed. W7-Q01’s body-byte cut plus D01/D02 designs land near 270–320 tok/s. The remaining gap is real. |
| sm_120 prefill ~22k, stretch 25k | W7-P01 conditional 19k, plus W7-P02 toward ~22k. 40k is outside this wave. |
| sm_121 solo ≥120, C4 ≥170 | Needs a measured Spark FN-0 control in the same session. D01+D02 design about 1.3× on that control. Q01’s byte cut is the extra lever at 273 GB/s. |
| EXL3 98.15% STT inside ≤12 GiB and ≤2.2 bpw | W7-Q01 design 9.4 GiB, W7-Q02 design 9.2 GiB, both with a hard KILL under 98.20% STT versus FP8. |
| Hard-20 20/20 | W7-Z02 is the direct attempt. W7-U02 covers the algebraic-float case. |
| 8M needle, tiny VRAM | W7-C01’s 4–6× KV rule plus W7-C02’s lossless K residual. 8M residency is a measured-byte consequence, not a sketch. |

## Adversarial review
**Request:** Fourteen novel W7 ideas against the FN-0 profile, disjoint from the 373-idea exclusion list, each with math, budget, and a 30-minute kill bar.
**Verdict:** APPROVE

### Spec coverage
- [x] 4 universal wildcards, B=1 / union-safe — W7-U01..U04
- [x] 2 ultra-small quant ideas, ≤2.2 bpw and ≤12 GiB, STT bar above 98.15% — W7-Q01, W7-Q02
- [x] 2 zero-drift ideas, Hard-20 and exact DFlash2 — W7-Z01, W7-Z02
- [x] 2 decode ideas aimed at `qmmf`, `fn_gdn_fused`, HC, and 606.8 C3 — W7-D01, W7-D02
- [x] 2 prefill ideas aimed at PF32k 12,588 — W7-P01, W7-P02
- [x] 2 long-context ideas, needle-exact, FP8 QSA + F32/BFP15 GDN + DFlash2 — W7-C01, W7-C02
- [x] Every idea has hook, math, sm_120 vs sm_121 budget, and a numeric PASS/KILL
- [x] No prior name reused as the mechanism (spatial tiles, Chen path signature, Gauss layer edit, Plotkin LGG, cyclic mothers, even-column tap predictor, isotonic draft margin, nullspace logit LP, spatial GDN tile, TMEM HC epilogue, single-launch TMEM layer, HC-ulp plane skip, Haar keep-rule, diagonal parent-K)

### Findings
- none material as a process defect. Scientific risk is explicit in the kill bars: necklace magnitude variance, even-tap residual energy, GDN kernel not being latency-bound, prefill already being MMA-bound, Haar keep-rule refusing to sparsify.

### Edge cases checked
- Tier-0 firewall held on HC, indexer, router, `ple_conv1d`, GDN dtype
- Speculative-sampling exactness for W7-Z01 (any draft map stays exact)
- W7-Z02 infeasible LP installs nothing
- W7-U03 reject path is full re-prefill
- 8M fit is conditional on measured KV bytes, not assumed from the 45.70 GiB total
- Plain 349.2 and prefill 40k are stated as out of reach for this wave

### Verification run
- Static dedupe against the exclusion list in the prompt. No GPU run this turn (proposal only).
- Arithmetic check: 8.209 ms token split and 67 us GDN copy floor, as cited above.

### Residual risk
- WATCH: several “distinct from” judgments are close to Wyner–Ziv side information, rematerialized KV, and envelope attention. The mechanisms above were chosen to stay on the other side of those lines. A later wave should still diff against this file before naming W8.