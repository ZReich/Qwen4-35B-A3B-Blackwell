# Hourly Frontier Research Wave 3 (Moonshot Focus)

Planning shape for every byte count: public Qwen3-30B-A3B skeleton as the stand-in for `Qwen4-35B-A3B` (swap constants if Qwen4 differs). `L=48`, `E=128`, `k=8` routed, one shared expert, `d=2048`, expert intermediate `m=768`, `h_q=32`, `h_kv=4`, `d_h=128`.

Derived once:

- Params per expert `3·768·2048 = 4,718,592`. At 4-bit: `2.359 MB`.
- Routed weight traffic per decode token: `48·8·2.359 = 905.9 MB`.
- Attention projections per layer: `14,680,064` params, `7.34 MB` at 4-bit, `352.3 MB` per token. Shared expert: `113.2 MB`. Every-token mass: `465.5 MB`.
- Total 4-bit weight traffic: `1,371 MB/token`. Bandwidth roofs: Spark `273/1.371 = 199 tok/s`, `sm_120` `1792/1.371 = 1,307 tok/s`.
- KV fp16: `48·2·4·128·2 = 98,304 B/token ≈ 96.0 KiB`. At 4M tokens: `393 GB`.

Each kill test runs alone. Parent math is old on purpose. The untried object is the GPU-side construction under these roofs.

---

## 1. Universal wildcard moonshots

### W3-U01 · TROPIC-CANCEL

**Hook.** Keep a max-plus shadow of the residual stream and spend exact bits only on channels whose running sum is smaller than their largest single layer write. Cancellation, not magnitude, is the quantizer's blind spot: two large layer writes that subtract look "hot" to a Hessian and "done" to the residual, and FP8 rounds the difference through zero. Universal: any pre-norm residual MoE. Qwen4 fit: `d=2048` witness state lives in the residual-add kernel. Untried object: an online tropical witness `(m_i, w_i)` updated inside the existing residual add, with a reconstruction that uses the winning layer in fp16 and the rest in FP8.

**Math.** Layer write `Δ_ℓ ∈ R^d`. Running sum `s` starts at the embedding. Per channel, the max-plus state is

`m_i ← max(m_i, |Δ_{ℓ,i}|)`, and if `|Δ_{ℓ,i}|` sets the new max, store the witness `w_i ← Δ_{ℓ,i}` in fp16.

Cancellation index after the stack:

`c_i = (m_i - |s_i|) / (m_i + ε) ∈ [0,1]`.

Reconstruction, applied only where `c_i > 1/2`:

`s*_i = w_i + Q8(s_i - w_i)`, else `s*_i = Q8(s_i)`.

`Q8` is the FP8 value already in the residual. The identity `s = w + (s-w)` is exact in real arithmetic. The only extra storage is `w_i` for channels that ever won the max while `c_i` was going to exceed `1/2`. Worst case at a 10% hot fraction: `0.1·2048·2 = 410 B` per token, plus a 2048-bit mask.

**Gain and cost.** Zero extra weight bytes. Extra ALU is a compare and a predicated store inside the residual add (one kernel, already memory-bound on the write of `s`). `sm_120`: the witness fits in registers per warp (`2048/32 = 64` channels, one fp16 witness). `sm_121`: same kernel, the win is accuracy per byte rather than bandwidth. Expected effect: FP8 residual KLD moves toward FP16 on the canceled coordinates only. If the hot fraction is `~2%`, you exactify `~40` channels of `2048`.

**30-minute kill test.** One short prefill plus 32 decode steps, dump per-channel `c_i` at the last layer, then rescore logits three ways: all-FP16, all-FP8 residual, tropical reconstruction. **Pass:** fraction with `c_i>1/2` is `≥ 0.5%`, and `KL(fp16 || tropic) ≤ 0.6 · KL(fp16 || fp8)`. **Kill:** hot fraction `< 0.5%`, or KL ratio `> 0.9`. **Negative control:** apply the fp16 witness to the `c_i`-lowest channels of equal count. That KL ratio must be `≥ 0.95` of plain FP8. If the cold channels help as much as the hot ones, the index is not causal.

---

### W3-U02 · LEAPFROG-RES

**Hook.** The residual update is forward Euler in token-time. Euler is not symplectic: FP8 force noise does a random walk in `h` and the walk shows up as `n_10` drift on long generations. Replace the add with a one-evaluation velocity Verlet whose force is deadzoned at the measured quant floor. Universal for any residual stack. Untried object: fp8 momentum `p∈R^d` per layer, updated from the block force you already computed, with a deadzone so a perfect zero-noise force still matches Euler after `p` decays.

**Math.** Let `f_t` be the block output that Euler would add. Offline, one scalar per layer `τ_ℓ = α · RMS((W-W_q)x)` on 256 calibration tokens, `α=1`. Deadzone componentwise:

`f~_i = f_i` if `|f_i| ≥ τ_ℓ`, else `0`.

Half-step state `p` (fp8, per layer):

`p ← p + f~`, `h ← h + p`.

Algebra: `h_{t+1} = h_t + p_t + f~_t`, `p_{t+1} = p_t + f~_t`. Euler is the special case `p_t=0` and `τ=0`. Stored energy `H_t = ½||p||² + ½||h||²`. State size: `48·2048 = 96 KiB` at fp8. Init `p=0` at the start of the completion, not at prefill (prefill stays Euler so the prompt distribution is unchanged).

**Gain and cost.** `96 KiB` state. Extra bandwidth per token: read+write `p` is `48·2048·1 B · 2 = 192 KiB`, which is `0.014%` of the `1,371 MB` weight traffic. No second matmul. `sm_120` and `sm_121` pay the same. The target gain is on the drift metrics, not tok/s: lower `n_10` and `KLD_net` versus FP8 Euler at equal weight bits, with `H_t` bounded instead of diffusing.

**30-minute kill test.** 64 hard math prompts, 256 generated tokens, three runners: FP16 Euler (reference), FP8 Euler, FP8 leapfrog. **Pass:** `KLD(fp16 || leapfrog) ≤ 0.8 · KLD(fp16 || fp8-euler)` and `n_10(leapfrog) ≤ 0.7 · n_10(fp8-euler)`, and mean `|H_t - H_0|` over the last 64 tokens is `≤` the FP8-Euler energy drift. **Kill:** either ratio exceeds `0.95`, or FP16-referenced pass@1 on the 64 drops by more than 1 item versus FP8 Euler. **Negative control:** shuffle `p` across channels each step (kills the symplectic coupling, keeps the same byte traffic). Shuffled KLD must be worse than leapfrog by `≥ 5%` relative. If shuffle ties leapfrog, the momentum is a bias term.

---

### W3-U03 · FREE-REFUTER

**Hook.** A second voice that says "this span is wrong" is bandwidth-free when it is a second row through the same expert weights. Decode GEMM bytes are the weights. A batch-2 GEMM with a shared router decision loads each active expert once and applies it to both the solution row and the refuter row. A 12-state DFA in GPU constant memory turns the pair into a logit edit before the sampler. Universal for MoE decode under a weight-byte roof. Untried object: forced-shared expert sets (the refuter does not get its own router), plus an on-device DFA subtraction, disabled when KV bytes exceed expert bytes.

**Math.** Router runs once on the solution hidden `x`. Both rows use that expert set. One GEMM: `Y = X W` with `X∈R^{2×d}`. Refuter hidden is the solution hidden with the span embedding subtracted: `x_ref = x - e_span`, where `e_span` is the input embedding of the token class currently being emitted (digit run, identifier, or quote), already in HBM for the embedding table. Logits `p, r ∈ R^{|V|}`. DFA state `σ∈{0..11}` advances on a 5-way class map `(digit, ident, op, quote, other)`. Transition table: `12·5` bytes.

Dispute predicate: solution class `c*` and refuter mass on `V\c*` above half after a log-sum-exp over the class mask (class masks are 5 bitsets over the vocab, built offline, AND-ed in the sampler kernel). Update, in place, disputed ids only:

`p_i ← p_i - λ (r_i - log Z_r)`, `λ = 1/2`.

Fail closed: if context `≥ 4096`, skip the refuter. KV read at 4K is `4096·96 KiB = 384 MB`, still under the `906 MB` routed expert load. At 10K, KV passes expert bytes and the free-ride is false.

**Gain and cost.** Weight bytes `×1` versus a single decode, inside the regime gate. Activation and KV reads `×2` on a tiny base (`96 KiB·T` for KV, `2·d` for `X`). Sampler adds one masked log-sum-exp over the disputed class, not a second launch. `sm_120`: the extra row raises tensor-core utilization on a GEMV-shaped expert (the real 300 W lever is bytes stayed flat while ALU that was idle does the refuter). `sm_121`: same byte claim, more sensitive to the 4096 cutoff because `273 GB/s` makes the KV term visible sooner. Expected quality gain: recover a slice of wrong numeric and identifier spans without a second model.

**30-minute kill test.** 40 short math or code items, context under 2048, batch-2 fused versus single. Measure DRAM weight-sector bytes with a profiler counter, not wall time. **Pass:** weight bytes `≤ 1.15×` single, and `≥ 15%` of items the single sample got wrong are corrected, with no more than 1 previously-correct item flipped. **Kill:** bytes `> 1.5×`, or correction rate `< 5%`. **Negative control:** same batch-2 GEMM with `λ=0` (refuter computed, logits unused). Correction rate must collapse to the single-sample rate. If `λ=0` still "corrects," the gain is temperature noise.

---

### W3-U04 · SKETCH-PATCH

**Hook.** A quantized expert GEMV gets a 4-direction certificate and, on failure, a minimum-norm output patch that does not reload `W`. The certificate is the part of the output error that lives in a fixed 4-D left subspace fit to that expert's real quant error. Universal for any GEMV expert. Qwen4 fit: apply only to the down projection (`2048×768`), which is the write into the residual. Untried object: the same thin factors both detect and repair, so a failed check is a saxpy, not a second load of the expert.

**Math.** Down weight `W∈R^{2048×768}`, quantized action `y = W_q x`. Offline, from calibration residuals `e = (W-W_q)x`, take the top-4 left singular vectors `P∈R^{2048×4}`, orthonormal. Store `S = P^T W` in fp8, shape `4×768`, and store `P` in fp8.

Online:

`ρ = S x - P^T y ∈ R^4`, `e* = P ρ`, `y ← y + e*`.

Then `P^T (y+e*) = S x`, so the repaired output matches the reference on `span(P)`. Cost of the patch: one `4×768` dot for `Sx` (the rows of `S` stream with the expert or sit in the `37.8 MB`-class staging window: `S` is `4·768 = 3 KiB` per expert) and one `2048×4` saxpy. No reload of the `2.36 MB` expert.

Sidecar: `(S+P) ≈ 3 KiB + 8 KiB = 11 KiB` per expert at fp8. All experts, all layers: `6144·11 KiB ≈ 66 MB`.

**Gain and cost.** `66 MB` sidecar. Per token, 8 experts · 48 layers · `3 KiB` of `S` reads `≈ 1.15 MB`, under `0.1%` of weight traffic. Repair ALU is noise next to the GEMV. `sm_120`: `P` stays resident per SM for the active expert. `sm_121`: the `66 MB` sidecar is free in a `128 GiB` pool. Quality target: remove the anisotropic part of QTIP or EXL3 error from the residual write. Isotropic error is invisible to `k=4` and the kill test is built to detect that.

**30-minute kill test.** One layer, 32 experts, 512 real tokens. Compare output MSE of `W_q x` versus repaired `y+e*` against a fp16 `Wx`. **Pass:** MSE drops `≥ 20%` relative at `k=4`. **Kill:** drop `< 5%`. **Negative control:** replace `P` with a random orthonormal frame of the same size, refit `S = P_rand^T W`, repair the same way. Random-frame MSE drop must be `< 8%`. If a random frame matches the principal frame, the error is isotropic and the sidecar is wasted.

---

## 2. Ultra-small quant (`≤ 10–14 GiB`, sub-2 bpw)

### W3-Q01 · PRONY-PENCIL

**Hook.** A length-64 weight tile is stored as three complex poles of a real exponential, the way a radar pulse is stored. No permutation, no codebook, no second pass over the tile. Reconstruction is a 64-point evaluation of a 3-pole pencil. Untried object: Hankel pencil fit per tile, coefficients packed to `1.5 bpw`, as the stored form inside EXL3 rather than a residual on top of a lattice.

**Math.** Tile `t∈R^{64}`, model order `r=3`, pencil window `L=8`.

Hankel matrices `Y0, Y1 ∈ R^{(64-L)×L}` with `(Y0)_{ij} = t_{i+j}`, `(Y1)_{ij} = t_{i+j+1}`.

SVD `Y0`, keep `r` components, form the reduced pencil, solve for poles `z_p∈C`. Residues `a_p` from the Vandermonde system on the first `2r` samples. Reconstruct

`t_j = Re Σ_{p=1}^{3} a_p z_p^j`.

Pack per pole: `angle` uint8, `log|z|` int8, `Re a` int8, `Im a` int8. Three poles: `12 B = 96 bit` per 64 weights `= 1.5 bpw`.

Storage if every expert tile uses it: 4-bit expert mass `48·128·2.359 MB = 14.50 GB` scales by `1.5/4` to `5.44 GB`. Embeddings stay fp16 (`151,936·2048·2 ≈ 622 MB`). Attention projections at 4-bit stay `352 MB`. Model weights land near `6.5–7.5 GB` before KV. A 16 GiB card holds the model plus an 8K fp16 KV (`8·1024·96 KiB ≈ 750 MB`).

**Gain and cost.** About `2.7×` smaller experts than 4-bit, `1.5 bpw` exact by the packing above. Decode traffic on experts scales by `1.5/4`: routed `905.9·0.375 = 340 MB`, plus untouched attn+shared `465 MB`, total `≈ 805 MB/token`. Spark roof `273/0.805 ≈ 339 tok/s`. `sm_120` roof `≈ 2,230 tok/s`. Extra ALU at decode: 3 complex powers per output row, fused after the gather of coefficients. The load is the coefficients, not a dense `W`. `sm_121` benefits more because the working set drops under the LPDDR roof. `sm_120` benefits on capacity (room for KV) and on the same byte cut inside 300 W.

**30-minute kill test.** 200 random tiles from one dumped expert, before any incoherence rotation. Fit order 3. **Pass:** median relative `L2 ≤ 0.12` and Hankel singular ratio `σ_4/σ_1 ≤ 0.15` on `≥ 70%` of tiles. **Kill:** median relative `L2 ≥ 0.25`, or `σ_4/σ_1 > 0.30` on a majority (the tile is not a 3-pole signal). **Negative control:** same bit budget as 12 independent int8 values placed on the 12 largest-magnitude positions, rest zero. Prony must beat that sparse pack on median `L2` by `≥ 10%` relative. If the sparse pack wins, the tile energy is spikes, not poles, and Prony is the wrong model.

---

### W3-Q02 · SHARED-LEFT

**Hook.** Experts in one layer share a left dictionary and store only an 8-row coefficient tile. The dictionary is fit by alternating least squares on the already-trained weights. This is a storage form, not a router change: all 128 experts stay selectable. Untried object: one `L_a∈R^{64×8}` per 64-row band per layer, shared across every expert and every column band, with `C` stored at 4-bit.

**Math.** Partition each expert matrix into `64×64` tiles `M_{ab}`. For each row-band `a` of a layer:

`M_{ab} ≈ L_a C_{ab}`, `L_a∈R^{64×8}`, `C_{ab}∈R^{8×64}`.

`L_a` is shared. ALS, 10 iterations, streaming over experts:

- `C ← (L^T L)^{-1} L^T M`, then quantize `C` to 4-bit (per-tile scale, one fp16 scale).
- `L ← (Σ M C^T) (Σ C C^T)^{-1}` over the tiles that share `L`.

Bits: `C` is `8·64·4 = 2,048 bit` per 4,096 weights `= 0.5 bpw`. `L` once per row-band per layer: a `768×2048` matrix has `12` row-bands, `12·64·8·2 B ≈ 12 KiB` per matrix. Negligible.

Expert storage: `14.50 GB · (0.5/4) = 1.81 GB`. Plus fp16 embeddings `0.62 GB` and 4-bit attention `0.35 GB`: about `2.8–3.5 GB` weights. Fits a 16 GiB card with multi-hundred-K fp16 KV, and fits the `10–14 GiB` cap with margin for a 512K compressed KV.

**Gain and cost.** `8×` fewer expert bytes than 4-bit. Routed decode traffic `905.9·0.125 = 113 MB`, plus attn+shared `465 MB`, total `≈ 578 MB/token`. Spark roof `273/0.578 ≈ 472 tok/s`. `sm_120` roof `≈ 3,100 tok/s`. ALS is offline. Runtime is an ordinary GEMM of the thin factors: `Y = (X reshaped against C) L^T`, arithmetic intensity higher than the dense GEMV because `L` is reused across the 8 active experts of the band. `sm_120` wins twice (bytes and a fatter GEMM inside 300 W). `sm_121` wins on bytes. The shared expert stays dense.

**30-minute kill test.** One layer, 8 experts, 10 ALS iterations on GPU. **Pass:** relative Frobenius `||M-LC||_F / ||M||_F ≤ 0.10` averaged over the 8. **Kill:** relative Frobenius `≥ 0.22`. **Negative control:** freeze `L` as a random Gaussian frame with the same shape and orthonormal columns, solve only for `C`, same 4-bit quant. Error must be `≥ 2×` the ALS error. If a random left frame matches ALS, the layer has no shared left structure.

---

## 3. Zero-drift (`n_10 → 0`, `KLD_net → 0`)

### W3-Z01 · DOOB-QV

**Hook.** Promote two layers per token from the low-precision path to a high-precision path, chosen by the quadratic variation of a 1-D Doob martingale of the final top-1 margin. The probe asks "how much did this layer move the decision I will eventually make," which is a different axis from activation magnitude. Universal: one stored probe vector per layer. Qwen4 fit: `48·2048` fp16 probes are `192 KiB`.

**Math.** Offline, for each layer `ℓ`, average the gradient of `(z_{(1)} - z_{(2)})` with respect to the residual, over 256 calibration tokens. Store `u_ℓ∈R^d` fp16. Online, `f_ℓ` is the block output:

`ΔM_ℓ = u_ℓ · f_ℓ`, `⟨M⟩ ← ⟨M⟩ + (ΔM_ℓ)^2`.

Thresholds `θ1, θ2` are the calibration quantiles of `⟨M⟩` chosen so a token crosses `1.5` to `2.5` times on average. On a crossing, the next layer uses the fp16 expert (or the W3-U04 patch if that one passed its own test; this kill test uses a true fp16 reload so the signal is isolated). All other layers stay at the production low precision.

**Gain and cost.** Probe bandwidth: `48·2048·2 B = 192 KiB` per token, negligible. Precision budget: 2 of 48 layers reloaded, `2/48` of expert bytes extra versus all-low-precision, `≈ 37.7 MB/token` at 4-bit. Spark: about `14 tok/s` of roof given back. The purchased object is KL at a fixed, counted promotion budget.

**30-minute kill test.** 64 hard prompts. Compare uniform FP8 against Doob-promoted fp16 on the crossing layers. **Pass:** `KLD_net ≤ 0.75×` uniform FP8, `n_10 ≤ 0.5×` uniform, mean promotions in `[1.5, 2.5]`. **Kill:** KLD ratio `> 0.90`. **Negative control:** promote 2 random layers, same count. Doob must beat random by `≥ 10%` relative KLD. If random ties Doob, the probe is not aimed at the margin.

---

### W3-Z02 · KNOTHE-LOGIT

**Hook.** After the quantized model emits logits, push the top-32 coordinates through a triangular monotone map fit so their joint law matches fp16 on those same ids. The map is 512 bytes and cannot invent oscillations: each conditional is an increasing spline. Untried object: Knothe–Rosenblatt (conditional quantile) transport on the runtime top-32, binned on the previous coordinate, as a constant-memory sampler-side repair.

**Math.** Coordinates are the quantized top-32 logit ids, in that order, centered. Knothe recursion:

`T_1(q_1) = G_1^{-1}(F_1(q_1))`,

`T_j(q_j | q_{j-1}) = G_{j|bin(q_{j-1})}^{-1}( F_{j|bin}(q_j) )`.

`bin` is 4 quantile bins of the parent coordinate. Each conditional is a 4-knot increasing Hermite spline, knots stored as int8 offsets from a unit slope. Bytes: `32·4·4 = 512`. Fit on 4096 calibration tokens by conditional quantile matching against fp16 logits gathered on the same ids. Apply once, before sample. Ids outside the top-32 pass through.

**Gain and cost.** `512 B` constant memory. ALU: 32 spline evals per token. No weight traffic. Same cost on `sm_120` and `sm_121`. Target: cut `KLD_net` of the production quantizer without a weight reload, and hold argmax agreement with fp16.

**30-minute kill test.** Fit on 4096 tokens, score 200 held-out tokens. **Pass:** `KL(fp16 || T#q) ≤ 0.85 · KL(fp16 || q)` and argmax agreement versus fp16 does not fall. **Kill:** KL ratio `> 0.97`, or argmax agreement drops by `≥ 1` point. **Negative control:** randomly permute the 4 knots of each spline (destroys monotonicity and calibration together; also run a second control that only reverses orientation). Both damaged maps must raise KL by `≥ 5%` relative to `T`. If a damaged map matches `T`, the KL gain is noise.

---

## 4. Decode speed (the `1,371 MB/token` wall)

### W3-D01 · MEDOID-MASK

**Hook.** Load one medoid expert per layer once, then load a bitmask plus a 2-bit residual for each of the 8 routed experts. The router is unchanged and all 128 experts stay distinct. The shared bytes leave the bus once per layer instead of eight times. Untried object: the residual coded as a dense bitmask (the right code at the densities that matter) rather than an index list.

**Math.** Medoid `B = argmin_j Σ_i ||E_i - E_j||_F^2`, distance estimated on 4096 random coordinates. Threshold `τ` on `|E-B|`. Store `B` at 4-bit (`2.359 MB` per layer). Per other expert: a `4,718,592`-bit mask (`0.590 MB`) and 2-bit values on the survivors.

Index lists beat bitmasks only when density `< 1/16`, because a 16-bit index is 16 mask-bits. At the densities below, the bitmask is the smaller code. Decode per layer:

`y = B x + Σ_{e active} R_e x`,

and `Bx` is computed once and reused across the 8 actives. `R_e x` is a masked GEMV: contiguous mask words, predicated loads of the 2-bit values.

Byte math at density `0.20`, per layer: base `2.359` + masks `8·0.590 = 4.72` + values `8·0.236 = 1.89` `= 8.97 MB`, versus `8·2.359 = 18.87 MB`. Per token, routed traffic `430 MB` instead of `906 MB`. With attn+shared left dense (`465 MB`): total `896 MB` versus `1,371 MB`, `1.53×`.

**Gain and cost.** Spark roof `273/0.896 ≈ 305 tok/s` (from 199). `sm_120` roof `1,792/0.896 ≈ 2,000 tok/s` (from 1,307). Ceiling energy at a full 300 W draw: `0.150 J/token` versus `0.230 J/token` (`time = bytes/1792 GB/s`). Mask streams are sequential on both GDDR7 and LPDDR5X. Storage of the whole expert set at this code is about `5.0 GB` (masks dominate), inside the small-quant band, but this entry is a decode layout: quality is whatever `τ` does to top-1.

**30-minute kill test.** One layer, 256 decode tokens, fp16 reference path with the same router ids. Sweep `τ`. **Pass:** some `τ` has density `≤ 0.20` and top-1 agreement `≥ 98%`. **Kill:** every `τ` that holds `98%` top-1 has density `> 0.35`. **Negative control:** apply a random mask at the same density and the same 2-bit budget. Top-1 agreement of the random mask must fall below `90%`. If a random mask holds `98%`, those coordinates were not carrying the expert and the medoid test is vacuous.

---

### W3-D02 · PREFIX-DELTA

**Hook.** Q, K, V, O, and the shared expert run on every token, `465.5 MB` of the `1,371 MB`. Cache `y_{t-1} = W x_{t-1}` and load only a fixed prefix of columns for the activation delta, with a full refresh every 16 tokens. The column order is a single offline permutation that packs calibration delta-energy into the first 512 coordinates, then it is baked into `W` so the runtime load is contiguous. Untried object: a fixed (not data-dependent) prefix, width `d/4`, refresh period 16, applied only to every-token matrices. Routed experts stay on their normal path.

**Math.** Offline, for each every-token matrix, permute input coordinates to maximize mean `||r_{1:512}||² / ||r||²` on calibration deltas `r = x_t - x_{t-1}`. Bake that permutation into `W`'s columns. Online:

`y_t = y_{t-1} + W_{:, 1:512} r_{1:512}` on non-refresh steps,

`y_t = W x_t` on steps with `t ≡ 0 mod 16`, and store `y_t`.

Ignored tail `W_{:, 513:2048} r_{513:}` is the bias. Average load fraction:

`(15/16)·(512/2048) + (1/16) = 0.296875`.

Every-token bytes: `465.5 · 0.296875 ≈ 138 MB`. Plus routed `906 MB`: total `1,044 MB`. Speedup `1,371/1,044 = 1.31×`.

Cache: one `y` per every-token matrix. Attention outputs are width `d` or `h_q d_h`. Bound it by `5 · 48 · 2048 · 2 B ≈ 0.94 MB`. Nothing on the roof.

**Gain and cost.** Spark `273/1.044 ≈ 262 tok/s` (from 199). `sm_120` `1,792/1.044 ≈ 1,716 tok/s` (from 1,307). Ceiling energy at 300 W: `0.175 J/token` versus `0.230`. `sm_121` takes the larger relative win because those `465 MB` are a bigger fraction of a `273 GB/s` budget. Contiguous prefix keeps sector alignment on GDDR7 and LPDDR5X. A gather of arbitrary columns is intentionally not the algorithm: it would spend the byte win on segment overhead.

**30-minute kill test.** 512 real decode steps, measure energy of `r` inside the calibrated prefix of width 512. **Pass:** prefix holds `≥ 70%` of `||r||²` on `≥ 70%` of steps, and top-1 agreement versus full `Wx` is `≥ 97%` with the 16-step refresh. **Kill:** median energy in the prefix `< 40%`. **Negative control:** a fixed random coordinate set of size 512, same refresh. Random-set energy must sit near `512/2048 = 25%` (tolerance band `15–35%`). If the random set also clears `70%`, the delta is low-dimensional in every basis and the calibration perm is not the reason.

---

## 5. Prefill speed

### W3-P01 · SEQUENCY-CUT

**Hook.** Hit the expert GEMM in the Walsh basis and do not form the high-sequency quarter. The fast transform is `O(n log n)` and is noise next to the GEMM. Store and load weights already in sequency order so the dropped bands are neither computed nor fetched. This replaces an incoherence rotation for those tensors. It does not stack on top of one: a Hadamard that was applied to flatten the spectrum would make the cutoff useless, so the cutoff is the rotation.

**Math.** Walsh-Hadamard `H_n` on the hidden side, `n=2048`, sequency-ordered. Keep the first `s = n/4 = 512` bands.

`Y ≈ ((W H_n)_{:, 1:s}) · ((H_n X^T)_{1:s, :})`.

Dense expert-matrix FLOPs per token: `2·768·2048 = 3.15·10^6` per gate or up matrix. After the cut: `2·768·512 = 7.86·10^5`, a `4.00×` cut, plus the transform `2048·11 ≈ 2.3·10^4` FLOPs, under `3%` of the reduced GEMM. Same factor on the down projection. Weight bytes for those matrices fall `4×` because high bands are not stored.

Amdahl, stated as an assumption the kill test also times: if expert MLP is `70%` of prefill time and it gets `4×` faster, wall clock is `1 / (0.30 + 0.70/4) = 2.11×`. Byte side of prefill on `sm_121` moves even when the kernel is bandwidth-bound, because the loaded `W` is a quarter.

**Gain and cost.** Expert FLOPs `÷4` on the cut matrices. Expert bytes `÷4` for those tensors. `sm_120` (compute-heavy at large `T` inside 300 W): the `2.1×` Amdahl case is the target, and lower bytes leave power headroom. `sm_121`: prefill at long `T` is closer to the `273 GB/s` roof, so the `4×` expert-byte cut is the primary win. Transform workspace: one `T×512` buffer, reused. No extra permanent VRAM beyond storing the kept bands.

**30-minute kill test.** 10 experts, energy of `W H` in the first `s=n/4` bands, then one `T=2048` prefill of the expert MLP only. **Pass:** kept bands hold `≥ 92%` of `||W||_F^2`, logit KL versus dense on that prefill `≤ 0.02` nats, and the expert-MLP kernel is `≥ 2.5×` faster on `sm_120` (or `≥ 2.0×` fewer bytes on `sm_121` if the run is there). **Kill:** kept-band energy `< 80%`. **Negative control:** keep a random quarter of sequency bands at the same count. Energy must fall below `40%`. If a random quarter matches the low-sequency quarter, the spectrum is white and the cut has no axis to cut on.

---

### W3-P02 · ENVELOPE-ATTN

**Hook.** Exact attention on the blocks that survive a conical upper bound, and no attention on the rest. Four fixed directions give a certified upper bound on `q·k` over a block of 128 keys, from five stored scalars and one witness key. This is branch-and-bound. Survivors are exact, so a loose bound fails by being slow, and a wrong bound fails by moving the output. Both failures have hard thresholds.

**Math.** Fixed orthonormal `d_1..d_4 ∈ R^{128}` per head (the top-4 key principal directions on a calibration batch, else a fixed random frame). Block `B` of 128 keys stores

`α_c = max_{k∈B} d_c·k`, `β_c = min_{k∈B} d_c·k`, `ρ = max_{k∈B} ||k - Σ_c (d_c·k) d_c||`,

plus one witness key (max-norm). For a query, `q_c = d_c·q`, `q_⊥` the residual norm:

`U(B) = Σ_c max(q_c α_c, q_c β_c) + ||q_⊥|| ρ`.

This bounds `max_{k∈B} q·k` because each coordinate of `k` in the frame lies in `[β_c, α_c]` and the perpendicular piece is bounded by `ρ`. Lower bound `L(B) = q·k_witness`. Visit a block iff `U(B) ≥ L* - ln(1/δ)` with `δ = 10^{-3}` and `L*` the best witness score seen so far (one refinement pass over the frontier). Attention on visited blocks is exact softmax. Unvisited mass is dropped, which `δ` is chosen to cap.

Build cost: `O(T · 4 · d_h)` projections. Tree state per block: 4+4+1 scalars plus one key. At `T=32,768`, `256` blocks, witness keys `256·128·2 B = 64 KiB` per head.

**Gain and cost.** If half the blocks prune, attention FLOPs `÷2` on the score-and-weight stage, which is the quadratic term. At `T=8K` that term is `2·8K·8K·128` per head. `sm_120`: attention is a visible fraction of prefill once expert MLP is fast; a `2×` attention cut is the target. `sm_121`: the same prune cuts KV-like reads of `K` during prefill, which matters more at `273 GB/s`. Bound storage at 32K is small on both. The envelope does not change the 4M KV footprint. That is a different section.

**30-minute kill test.** One real layer, `T=4096`, fp16 attention as reference. **Pass:** mean fraction of blocks visited `≤ 0.50` and relative `L2` of the attention output `≤ 0.03`. **Kill:** fraction visited `> 0.80`, or relative `L2 > 0.08`. **Negative control:** replace `U(B)` with `+∞` (visit every block). Output `L2` versus the envelope run must be `≤ 0.03` on the pass side, and the visited fraction must jump to `1.0`. If the envelope visits everything, the bound is too loose to ship. If the envelope's output moves with the `+∞` run by more than `0.03`, the prune is not safe.

---

## 6. Extreme long context (`512K → 4M`, needle-exact, tiny VRAM)

### W3-C01 · CUMULANT-NEEDLE

**Hook.** Most keys in a chunk are a diagonal Gaussian. Store that Gaussian and the diagonal key-value tilt, and store exact 4-bit KV only for leverage tokens, the points the Gaussian cannot explain. A needle is a leverage point or the method is false, which is the kill. The bulk contribution to attention has a closed form, so the decode does not scan the haystack.

**Math.** Chunk length `512`. Remove leverage tokens, then per head store fp8 statistics: `μ^k, σ^k` (diagonal), `μ^v`, and `c_i = mean((v_i-μ^v_i)(k_i-μ^k_i))`. Leverage gate: Mahalanobis

`D²_j = Σ_{i=1}^{128} (k_{j,i}-μ_i)² / σ_i²`

above the `0.999` quantile of `χ²` with 128 degrees of freedom. Leverage tokens leave the Gaussian fit and enter an exact 4-bit KV list.

Query `q`. Bulk logit mean and variance: `m = q·μ^k`, `s² = Σ_i (q_i σ^k_i)²`. Bulk partition estimate `log Z_g = log(n_bulk) + m + s²/2`. Exact partition `Z_e = Σ_{j∈E} exp(q·k_j)`.

`P_e = Z_e / (Z_e + exp(log Z_g))`,

`o = P_e · softmax_E(v) + (1-P_e) · (μ^v + c ⊙ q)`.

The tilt `μ^v + c⊙q` is the exponential-family shift from the diagonal cross-covariance. It is exact when keys are independent across coordinates and `c` is that covariance. It is an approximation otherwise, which the KL check measures.

Footprint at 4M, leverage fraction `2%`:

- Bulk: `7813` chunks · `4` heads · `512 B` · `48` layers `≈ 750 MB`.
- Exact 4-bit KV: `0.02 · 393 GB / 4 = 1.97 GB`.
- Total `≈ 2.7 GB`, versus `393 GB` fp16.

A sub-2 bpw model (`~7 GB`, W3-Q01 class) plus `2.7 GB` KV fits a 16 GiB card. Spark holds it beside much longer caches.

**Gain and cost.** Compression `393 / 2.7 ≈ 145×` at a `2%` leverage rate. Decode attention per token is `O(|E|)` exact dots plus `O(chunks)` closed forms. At `2%`, `|E|≈80K` tokens · `4` heads · `48` layers is still a lot of exact dots: `80e3·4·48·2·128 ≈ 3.9·10^9` FLOPs per decoded token if every leverage token is scored in every layer. That is too many. Practical gate inside the same structure: score exact tokens only in chunks whose Gaussian bulk logit `m` is within `8` nats of the best chunk (a chunk-level prune using the stored `μ^k` only). The kill test measures how many exact tokens survive that prune. `sm_120` can spend FLOPs on the survivors. `sm_121` must prune harder. The VRAM win is the same on both.

**30-minute kill test.** A real 32K document, one layer, all 4 KV heads, 20 planted one-sentence needles at random offsets. Fit chunks, then lower the Mahalanobis gate only if a needle token was missed, and remeasure. **Pass:** `20/20` needles have every content token either in the exact set or inside a chunk whose bulk score ranks in the top 3, leverage fraction `≤ 3%`, and non-needle attention-output relative `L2 ≤ 0.05` versus full KV. **Kill:** the gate that catches `20/20` needles flags `> 8%` of haystack tokens, or any needle's chunk ranks outside the top 3. **Negative control:** plant 20 needles whose token ids are resampled from the haystack unigram (so they are not rare). The method is allowed to miss these. If it also misses `≥ 5` of the original rare needles, "leverage" is not tracking rarity. Report both counts.

---

### W3-C02 · GOLD-HOLO

**Hook.** Bind each key and value into a hierarchical hologram with Gold-code position carriers, and keep exact KV only where unbinding fails a cosine check. A parent hologram routes the query to a few children. One FFT per visited trace estimates the attention peak. Untried object: Gold carriers (bounded cross-correlation) inside a two-level Plate trace, with an explicit `H/G` operating point and a thinning control that predicts the 4M footprint from an 8K run.

**Math.** Gold code of degree 7, length 127, preferred pair, tiled to the hologram length and normalized to unit magnitude in the Fourier domain so circular binding is isometric. Bind

`τ_c = Σ_{t∈chunk} k_t ⊙ g_t`

by FFT multiply, and the same trace's second channel binds `v_t`. Unbind `k̂_t = τ ⊙ g_t^{rev}`.

Hierarchy for the 4M claim:

- Child: `G=64` tokens, `H=128`, real int8, two channels (K and V). Count `62,500`. Bytes: `62500·128·2·4·48 = 3.07 GB`. Processing gain `H/G = 2`.
- Parent: `G=2048`, `H=256`, two channels. Count `1,953`. Bytes `≈ 192 MB`. Parents are a router, not the memory.

Query: correlate `q` against every parent with one IFFT of `conj(FFT(q))·FFT(τ)`, take the top 8 parents, correlate their `8·(2048/64) = 256` children, take the top child peaks, add exact attention on rescued tokens in those children. Rescue rule at build: if cosine `(k̂_t, k_t) < 0.8`, store that token's KV at 4-bit.

`sm_120` can raise child `H` toward 256 when the 96 GiB pool has room (better `H/G`, more FFT work, which this chip can pay). `sm_121` keeps `H=128` and spends the 128 GiB on the `3 GB` trace plus the rest of the model. Consumer 16–24 GiB uses W3-C01 for 4M, not this trace.

**Gain and cost.** Claimed 4M footprint `≈ 3.3 GB` plus rescue. Rescue at `2%` is another `≈ 2.0 GB` (same 4-bit KV math as C01). Total near `5.3 GB` versus `393 GB`, about `74×`. Query work per token: `~2,000` FFTs of length `≤ 256`, under `10^7` FLOPs per head-layer if only parents plus 256 children run, which is small next to a dense 4M attention. The risk is entirely SNR at `H/G=2`, which the thinning control measures.

**30-minute kill test.** `T=8192`, 20 needles, healthier child ratio `H/G=8` (set `G=32`, `H=256`). **Pass:** parent correlation routes to the correct child on `20/20`, and the child peak offset is within `±2` of the true needle offset on `20/20`, with rescue fraction `≤ 5%`. **Kill:** route accuracy `< 16/20`, or rescue `> 8%`. **Negative control (the 4M extrapolation):** zero every other hologram coordinate, dropping `H/G` from 8 to 4, and repeat. If route accuracy falls below `16/20` at ratio 4, the ratio-2 footprint claimed for 4M is dead even though the ratio-8 test passed. Ship the hierarchy only at the thinnest ratio that still clears `18/20`.

---

## Stacking

These fourteen are independently falsifiable. A pass on W3-Q01 does not license W3-D01. A pass on W3-C02 at `H/G=8` does not license the `H/G=2` footprint. The first kill that fires retires that ID.