Wave 11 proposals. Fourteen mechanisms, screened against the 721-title exclusion list. No silicon has been run for these. Every speed below is an expected value with an explicit denominator. `1x` is single-stream.

Design-point constants used in the budgets: `L = 48` layers, residual width `d = 2048`, top-8 of 256 experts, FP8 active weight traffic about `2.1 GB/token` when the expert bodies dominate. Minute 1 of every GPU test measures the real bytes, the real kernel fractions, and watts, and aborts if those inputs miss the predicate the arithmetic needs.

## 1. Far-out universal wildcards

### W11-U01 · GOWERS-PHASE

**Plain-English Hook.** A chain of thought that is secretly a low-degree polynomial over token hashes can be snapped onto that polynomial by a Gowers uniformity test, before the sampler spends a full decode wandering around it.

**Exact Math.** Map the last `N ≤ 4096` committed token ids through a fixed 64-bit hash into `F_p` (`p = 12289`) and the indicator `f`. Large `U^3` is tested through its derivatives: for each dyadic lag `h`, FFT the multiplicative derivative `Δ_h f(x) = f(x+h) conj(f(x))` and read the top coefficient. A quadratic phase `q(x) = ax^2 + bx + c` is fit by second differences when some lag has Fourier mass `≥ 2^{-4}`. The next-token distribution, already in registers from `lm_head`, is restricted to the fiber `{tokens whose hash lies on q}` by a masked softmax. No new weights.

\[
\|\Delta_h f\|_{U^2}^4 = \mathbb{E}_{x,a,b}\, \Delta_h f(x)\,\overline{\Delta_h f(x+a)}\,\overline{\Delta_h f(x+b)}\,\Delta_h f(x+a+b)
\]

**Exact Expected Gain and Budget.** `1x` first. The gate is off unless the FFT fires, so plain greedy stays `303.45 tok/s` on `sm_120` and `68.55 tok/s` on `sm_121`. On a firing math trace the sampler stops exploring off-phase tokens. Extra work is one `N log N` FFT on the CPU, about `2 ms`, overlapping the next GPU kernel. VRAM `+64 KiB`. FLOPs on the GPU `+0`. Watts unchanged (`≤ 300 W` on `sm_120`; stock GB10 envelope on `sm_121`). MoE bytes unchanged. `B = 1`.

**Kill Test (`<30m`).** `32` hard-math prompts, greedy, both chips only if the CPU gate passes. Minute 2: fire rate and leave-one-out phase accuracy. **PASS:** the test fires on `≥ 15%` of traces, and on firing steps the phase fiber contains the teacher-forced next token `≥ 10 pp` more often than plain top-1, with Hard-20 staying `≥ 19/20` on the FP8 stack. **KILL:** fire rate `< 8%`, or conditional lift `< 3 pp`, or Hard-20 drops.

**Screen.** PSLQ snaps numeric literals. Freiman locks sumsets. This projects the sampler onto a quadratic phase detected by derivative FFTs.

### W11-U02 · BROOKS-SCL

**Plain-English Hook.** Tool traces that spin live in the commutator subgroup of a free group. A Brooks counting quasimorphism sees that the reduced word has stopped growing, and free-reduction cuts the loop without another forward pass.

**Exact Math.** Tool names are generators of a free group. For each syllable `s` in a fixed list of `64`, the Brooks count `φ_s` is occurrences of `s` minus occurrences of `s^{-1}`. The brake fires when `max_s |φ_s|` is unchanged for `64` emitted tokens while length grows. The repair is free reduction: delete every adjacent pair `s s^{-1}` and keep the reduced word as the new tool prefix. Defect of a Brooks quasimorphism is at most `2`, so a bounded `φ` on a longer and longer word is a genuine commutator loop, not a long plan.

**Exact Expected Gain and Budget.** `1x` first: `303.45 / 68.55 tok/s` unchanged on traces that never brake. A fired brake deletes a wasted continuation (the spinning segment is not decoded twice). State is `64` int16 counters, under `256 B`. GPU bytes `+0`. Watts unchanged.

**Kill Test (`<30m`).** `30` agent traces that already loop in the logs, plus `30` that make progress. CPU counters only; one GPU pass to confirm the resumed decode matches the unlooped baseline tokens. **PASS:** brake recall `≥ 70%` on loops, false-brake `≤ 1/30` on progress traces, and resumed `1x` within `2%` of baseline. **KILL:** recall `< 40%` or any false brake that changes a correct tool call.

**Screen.** Path-sandpile, Forman collapse, and Reidemeister moves rewrite other complexes. This is a free-group syllable count plus free reduction.

### W11-U03 · TALAGRAND-GATE

**Plain-English Hook.** A second sample is worth its decode only when it sits far outside the convex hull of trajectories that already passed. Talagrand convex distance is that gate, so self-consistency stops paying for near-duplicates.

**Exact Math.** Let `A` be the set of `m ≤ 8` hidden-state hashes (64-bit, layer 24, last token) of trajectories that already passed the checker. With one frozen weight vector `α` (`\|α\|_2 = 1`, fit once on calibration disagreements),

\[
d_T(x,A) = \inf_{y \in A} \sum_{i=1}^{64} \alpha_i \mathbf{1}_{x_i \neq y_i}.
\]

This is a lower bound on Talagrand's convex distance. If `d_T < 3`, keep the first success and do not launch another sample. If `d_T ≥ 3`, one extra `B = 1` decode is allowed. Talagrand's inequality says a draw from a concentrated set lands at distance `t` with probability at most about `μ(A)^{-1} e^{-t^2/4}`, so the threshold is a tail gate, not a temperature.

**Exact Expected Gain and Budget.** `1x` greedy is untouched: `303.45 / 68.55`. The sampled path launches a second decode only on a far point. Extra store `8 × 8 B = 64 B`. No expert traffic on a rejected duplicate. Watts: one extra decode only when the gate fires.

**Kill Test (`<30m`).** `40` unit-test tasks, best-of-4 versus this gate, same total decode budget. **PASS:** equal or higher tests passed, and `≥ 25%` fewer decode tokens than best-of-4. **KILL:** fewer tests passed, or token savings `< 10%`.

**Screen.** Cohen smoothing certifies logit Lipschitz balls. Shafer–Vovk is an e-process on losses. This gate is a weighted Hamming distance to the set of hashes that already passed.

### W11-U04 · STASHEFF-PENTAGON

**Plain-English Hook.** Four-way compositions can be pairwise legal and still fail the associator. The Stasheff pentagon on concrete tool values rejects that trace before a long continuation is decoded.

**Exact Math.** Tools declared associative (integer add, list concat, union) form a partial binary operation. On every arity-4 subexpression with values in a finite carrier (integers mod `2^31-1`, or hashed list ids), evaluate both associations:

\[
\delta = (ab)c - a(bc).
\]

`δ = 0` is required for those tools. Non-associative tools are absent from the table, so subtraction never trips the check. A nonzero `δ` rejects the segment. The check is an integer evaluation on the host. `B = 1`. No MoE load.

**Exact Expected Gain and Budget.** `1x` stays `303.45 / 68.55` on prompts that emit no composition. A reject saves the rest of a wrong coding trace (one short repair decode in its place). VRAM `+0`. Watts unchanged on the accept path.

**Kill Test (`<30m`).** `30` clean coding prompts and `30` with an injected non-associative regrouping of an associative tool. **PASS:** `0` false rejects on the clean set, `≥ 20/30` injected bugs caught, Hard-20 `≥ 19/20`. **KILL:** the checker can see a composition in fewer than `10/30` clean prompts (the model never emits a checkable term), or any false reject.

**Screen.** E-graph congruence closure saturates equations. This is one arity-4 associator evaluation on tool values, with a fixed table of which tools must associate.

## 2. Radical quantization

### W11-Q01 · KOKSMA-NET

**Plain-English Hook.** Dot-product error is bounded by the variation of the activation times the star discrepancy of the weights. Store each 32-group as a scaled Sobol pattern plus a short residual so that bound is the objective, at `1.25 bpw`.

**Exact Math.** Koksma–Hlawka: for a function of bounded variation `V(x)` and a 32-point set `P`,

\[
\left| \frac{1}{32}\sum_{i=0}^{31} x_i w_i - \int x\,dw \right| \le V(x)\, D^\star(P).
\]

Offline, each group of 32 weights is replaced by `s · σ(π)_i · (1 + a · sobol_i) + r_i`, where `π` is an index into a frozen table of `256` Sobol sign-and-rank patterns (8 bits), `s` is UE8M0 (8 bits), and `r` spends 3 bits on each of the 8 largest leftover positions (24 bits). Total `40 bits / 32 = 1.25 bpw`. Decode is a table lookup, a scale, and a residual add, then the existing GEMV. No rank-256 codebook fold. No shared expert subspace.

**Exact Expected Gain and Budget.** `1x` first, on the `EXL3-3090-v1` host that measured `328.21 tok/s`. Byte ratio versus `2.633 bpw` is `1.25/2.633 = 0.475`. If `qmmf` is `46%` of that decode and unpack is free, time fraction is `0.54 + 0.46 × 0.475 = 0.759`, so `1x ≈ 328.21 / 0.759 = 433 tok/s`. Treat `433` as the ceiling. VRAM `22.11 × 0.475 = 10.50 GiB`, inside 16 GiB and above 8 GiB. `sm_120` watts: the kernel reads fewer bytes, so joules per token fall; cap stays `≤ 300 W`. `sm_121`: same bytes over `273 GB/s`; expected `1x` is that machine's own EXL3 baseline times `1/0.759`, not the FP8 `68.55` number. Pattern table `256 × 32 B = 8 KiB`.

**Kill Test (`<30m`).** One mid layer first, then the full routed stack only if the layer passes. **PASS:** teacher-forced top-1 `≥ 98.15%` and full-vocab KL `≤ 0.015` versus BF16 on the lab slice, Hard-20 `≥ 18/20`, `1x C1 ≥ 300 tok/s`, VRAM `≤ 12 GiB`. Stretch proxy for the GSQ-RCO bar: token agreement with BF16 on held-out hard-prompt tokens `≥ 99.0%`. **KILL:** top-1 `< 98.15%`, or KL `> 0.02`, or `1x < 300`, or measured rate `> 1.40 bpw`.

**Screen.** Radial-pin stores a radius and a tangent. Twelve-bearings spends bits on direction. This stores a low-discrepancy pattern index chosen to shrink `D*`.

### W11-Q02 · BMO-ESCAPE

**Plain-English Hook.** Average MSE can look fine while one interval of a row oscillates enough to flip a hard token. John–Nirenberg puts the bits on mean oscillation and exact-escapes the intervals that violate the bound, at `1.75 bpw`.

**Exact Math.** Haar details `d_{j,k}` of each weight row. Bits `b_{j,k} = max(0, ceil(log2(|d_{j,k}|/λ)))`, with `λ` set so the mean rate is `1.75 bpw`. Interval oscillation

\[
Ω(I) = \frac{1}{|I|}\sum_{i \in I} |w_i - \bar w_I|.
\]

John–Nirenberg: `μ{Ω > t} ≤ C exp(-c t / \|w\|_{BMO})`. Intervals with `Ω > t*`, `t*` fit on one layer in minute 1, are stored raw FP8 and marked with a header bit. Reconstruction is an in-register Haar prefix of length 32. Parseval against a Hadamard-rotated activation lets the GEMV skip zero details. Escape mass is capped at `8%` of coefficients. If the cap binds, the rate is illegal and the run stops.

**Exact Expected Gain and Budget.** `1x` first. Byte ratio `1.75/2.633 = 0.665`. Same `46%` `qmmf` split: time `0.54 + 0.46 × 0.665 = 0.846`, ceiling `1x ≈ 328.21 / 0.846 = 388 tok/s`. VRAM `22.11 × 0.665 = 14.70 GiB`. Extra store is the escape header, included in the `1.75 bpw`. `sm_120 ≤ 300 W` because bytes fall. `sm_121` expected `1x` is the Spark EXL3 baseline over `0.846`.

**Kill Test (`<30m`).** Minute 1 on one layer: estimate `C, c` and the escape mass. **KILL immediately** if escape mass `> 8%` (rate would pass `2.5 bpw`). Otherwise full stack. **PASS:** top-1 `≥ 98.15%`, KL `≤ 0.015`, Hard-20 `≥ 18/20`, rate `≤ 1.85 bpw`, VRAM `≤ 16 GiB`, `1x C1 ≥ 295 tok/s`. Stretch: hard-prompt token agreement with BF16 `≥ 99.0%`. **KILL:** any primary miss, or the sparse Haar GEMV slower than the `2.633 bpw` EXL3 GEMV by `> 10%`.

**Screen.** Haar-V-split is a value-cache transform in the RoPE frame. This is a BMO bit allocation on weight rows with an exact escape.

## 3. Zombie synergy

### W11-Z01 · BIAS-INTEGRAL

**Plain-English Hook.** `GDN_QUANT=mxfp8` is already `328.21 tok/s` and `17/20`. The misses that separate `17` from `19` are a rounding bias the recurrent state integrates. A saturating per-row integrator refunds that DC error inside the same kernel.

**Rescue target.** Live `GDN_QUANT=mxfp8` on `EXL3-3090-v1`: `1x C1 = 328.21`, `c_256 = 320.67`, Hard-20 `17/20`, `−0.92 GiB`, `7-SM`, `0 B` spills.

**Exact Math.** MXFP8 error `e = S - Q(S)` is a deterministic function of the value and the block scale, computed in the store path that already quantizes. Per head-row, one saturating FP16 integrator lives in SMEM (not registers):

\[
b_c \leftarrow \mathrm{sat}_{16}(b_c + \overline{e}_c), \qquad |b_c| > \tfrac{1}{2}\mathrm{scale} \Rightarrow S_{c,\cdot} \mathrel{+}= b_c,\; b_c \leftarrow 0.
\]

Integral action drives a constant per-row bias to zero. The refund is a DC correction, which is the mode a static per-code table does not see inside a recurrence. Register file is untouched, so the `0 B` spill result can survive.

**Exact Expected Gain and Budget.** `1x` first: design point `≥ 324 tok/s` if the extra SMEM traffic stays inside the kernel. Integrator store: `32 heads × 128 rows × 2 B × 48 layers ≈ 384 KiB`. FLOPs: one FP16 add per row per token, fused. Watts: same kernel, `≤ 300 W` on the `328` host. `sm_121`: only after the `sm_120`-class host passes; expected delta is the same quality move at that chip's mxfp8 baseline.

**Kill Test (`<30m`).** A-B-B-A, `1x C1 btree_512`, Hard-20, spill counter on. **PASS:** `1x C1 ≥ 320`, Hard-20 `≥ 19/20`, spills `= 0`, VRAM `≤ 24 GiB`, refund fires on `≤ 15%` of tokens. **KILL:** spills `> 0`, or `1x < 310`, or Hard-20 `≤ 17`. Negative control: integrators compiled out must reproduce `17/20` and `≥ 325 tok/s` on the same binary, or the harness is drifted and the result does not count.

**Screen.** Lognormal-debias and Edgeworth correct static code moments. This is an online integral controller on the recurrent state's own rounding residual.

### W11-Z02 · WALSH-CONJ

**Plain-English Hook.** `FWHT-16` plus lognormal debias is `17/20` with math already `12/12`, inside `22.78 GiB`. A baked-in diagonal conjugation `DHD` rotates quantization noise off the retrieval queries without adding a bit per token.

**Rescue target.** `FWHT-16 sealkv3` + `W9-Z01`: Hard-20 `17/20`, Hard Math `12/12`, `≤ 22.78 GiB`, `1x C1` at `262K = 223.69`, `255K` needle pass.

**Exact Math.** `D_s = diag(s)`, `s ∈ {±1}^{16}`, `D_s = D_s^{-1}`. The conjugated transform is `H_s = D_s H D_s`, with `H` the length-16 Walsh matrix. Coordinate descent picks

\[
s^\star = \arg\min_{s} \sum_{q \in Q} \mathrm{KL}\big(p_{\mathrm{bf16}}(\cdot|q)\,\|\,p_{H_s}(\cdot|q)\big)
\]

on `32` needle prompts, one layer, two heads, then broadcasts the winning signs to the other QSA heads. Signs are baked into the stored Walsh coefficients. Decode arithmetic is the current inverse FWHT. Store is `12 × 8 × 16 bits = 192 B` if kept as a table, or `0` extra bytes if baked.

**Exact Expected Gain and Budget.** `1x` first: `223.69 tok/s` at `262K` stays, because the kernel and the byte rate are the same. Short-prompt `1x` on the FP8 stacks stays `303.45 / 68.55` (this quant is the `≤ 24 GiB` path). VRAM stays `≤ 22.78 GiB`. Watts unchanged.

**Kill Test (`<30m`).** Calibration `≤ 10 min`, then Hard-20 and the `255K` needle. **PASS:** Hard-20 `≥ 19/20`, math still `12/12`, `255K` needle pass, `1x C1` at `262K ≥ 215`, VRAM `≤ 23.0 GiB`. **KILL:** Hard-20 `≤ 17`, or math drops below `12/12`. Negative control: `s = +1` (identity conjugation) on the same codes must stay at `17/20`.

**Screen.** RoPE-band waterfill changes bit width across frequencies and was falsified in Wave 10 triage. DC-null and lognormal change magnitudes. This multiplies by a diagonal of signs and stores the same rate.

## 4. Decode speed

### W11-D01 · WAVEFORM-LAYER

**Plain-English Hook.** Single-stream decode is a serial walk down layers, and the certified FP8 run is already at `max 288.49 W`. If earlier tokens predict the next token's residual trajectory, every layer's GEMV can be in flight together, and the token time falls toward the bandwidth roof without a second stream.

**Exact Math.** Store the previous token's per-layer residual, `L × d × 2 B = 192 KiB`. Predict

\[
\hat x_\ell(t) = x_\ell(t-1) + g_\ell \odot \big(x_0(t) - x_0(t-1)\big),
\]

with `g_ℓ` an FP16 vector fit by least squares on `128` calibration tokens (`+192 KiB`). Launch all layer expert GEMVs concurrently on the predicted inputs. A correction sweep recomputes layer `ℓ` only when `\|x_ℓ - \hat x_ℓ\|_∞ > ε`. Let `ρ` be the fraction recomputed. Weight bytes per token become `(1+ρ) B`.

Roof at the design point `B = 2.1 GB`, `ρ = 0.15`:

- `sm_120`: `1792 / (2.1 × 1.15) = 742 tok/s`.
- `sm_121`: `273 / (2.1 × 1.15) = 113 tok/s`.

`742` clears `606.84`. Spark clears `119.8` only if measured `B ≤ 1.85 GB` or `ρ ≤ 0.12` (`273 / (1.85 × 1.13) = 131`). Serial latency math, if the roof does not bind: `L / (ρ L + 1) = 48 / 8.2 = 5.85×` on the layer chain, then the roof caps it. FLOPs scale by `1+ρ`, not by `L`.

**Exact Expected Gain and Budget.** `1x` first. Conditional expectation if minute-1 passes: **`1x C1 ≈ 640–740 tok/s` on `sm_120` at `≤ 300 W`**, and **`≈ 115–130 tok/s` on `sm_121`**. Plain path, not DFlash. VRAM `+384 KiB`. The watt gate is the whole idea: headroom above the certified max is `300.00 − 288.49 = 11.51 W`.

**Kill Test (`<30m`).** Minute 1, one token, stock power: measure `B` (bytes/token), SM active fraction, mean watts, max watts. **KILL immediately** if `B > 2.4 GB` on `sm_120` (roof at `ρ = 0.15` drops under `650`), or SM active `> 70%` and mean watts `> 280` (no idle and no headroom), or `B > 1.9 GB` on Spark. Otherwise a `128`-token `1x` run. **PASS:** `sm_120` `1x ≥ 606` at `≤ 300 W`, Hard-20 `≥ 19/20`, `0` flips; `sm_121` `1x ≥ 120`, Hard-20 `≥ 19/20`. **KILL:** corrected-layer fraction `ρ > 0.25`, or either speed miss.

**Screen.** Parareal splits the GDN time axis and was killed by `p90(α) ≥ 0.9991`. A persistent megakernel is still serial in depth. Tomasulo reorders ops inside a layer. This is a cross-layer waveform: previous residual trajectory as the initial guess, one correction sweep.

### W11-D02 · REJECT-FST

**Plain-English Hook.** `35.1%` (`194/552`) of DFlash2 rejections are a single substitution with `2.70` already-aligned continuation tokens. A finite-state transducer learned from those pairs rewrites the draft before verify, so the first verifier pass commits the tokens the lattice currently salvages only after a reject.

**Exact Math.** On the multiset of single-edit pairs, build a transducer keyed by the draft token: emission is the substitution with the highest count, applied only when that count is `≥ 4`. The verifier then runs one fused chunk of length `γ` (the draft after rewrite), with the GDN state stored at two depths: the start, and the histogram mode of the `194` edit positions. Let `Y` be committed tokens per verify and `C` the verify cost in units of one plain decode. Throughput is plain `1x × Y/C`.

The `+1.30` token premise: `0.351 × (1 + 2.70) = 1.30` extra committed tokens per verify when those rejects become first-pass accepts. If baseline yield is `Y` and the fused chunk holds `C` fixed,

\[
1x_{\mathrm{new}} = 1x_{\mathrm{plain}} \times \frac{Y + 1.30}{C}.
\]

`606` from plain `303.45` needs `(Y+1.30)/C ≥ 2.00`. From the live `287.81` DFlash-flagged 256-tok number, a `+1.30` lift at `Y = 3` is `287.81 × 4.30/3 = 412` before fusion improves `C`.

**Exact Expected Gain and Budget.** `1x` first. Expected on the current harness: **`410–475 tok/s` at 256 tok on `sm_120`**, **`≈ 90–100 tok/s` on `sm_121`** if that chip's DFlash yield moves by the same ratio from `68.55`. The `606 / 119.8` bars are in play only when measured `C ≤ (Y+1.30)/2`. Transducer `≤ 256 KiB` L2. Watts per verify stay at the current verify's watts; tokens per joule rise. Cap `≤ 300 W`.

**Kill Test (`<30m`).** Minute 3, CPU, on the logged `552` rejects: entropy of the pair distribution and leave-one-out repair rate. **KILL** if leave-one-out fixes `< 25%` of the `194` (pairs are not stable), before any GPU bakeoff. If that passes: `32` prompts, fused verify, both chips. **PASS:** `sm_120` 256-tok `1x ≥ 420` and, when `C` is measured `≤ 1.3`, `1x ≥ 606` at `≤ 300 W`; `sm_121` `1x ≥ 120`; Hard-20 `≥ 19/20`; `0` state mismatches against a serial verify on `16` forced accepts. **KILL:** `Y/C < 1.6` after the transducer, or any GDN state mismatch.

**Screen.** The alignment lattice and the substitution derivative run after a reject. Online drafter bias learns a vocabulary prior. This transducer rewrites the draft before the first verify, and the chunk stores GDN state only at the edit-position mode.

## 5. Prefill speed

### W11-P01 · COUNTSKETCH-K

**Plain-English Hook.** Prefill GEMMs reread the `K` axis of every expert. A CountSketch of width `d/4`, with a per-expert operator-norm gate, runs the safe experts at a quarter of the `K` traffic and sends the unsafe ones down the exact kernel.

**Exact Math.** Implicit CountSketch `S` with two `±1` nonzeros per column, width `k = d/4`, hash fixed per expert. Precompute `W_s = S W` offline. Runtime product `(X S^T) W_s`. Residual operator norm `τ_e = \|(I - S^T S) W\|_2` from `8` power iterations offline, one FP16 per expert. If `τ_e \|x\|_{row} > ε` (`ε` set so a probed logit KL stays `≤ 0.01`), that expert takes the exact GEMM. Let `p` be the routed-mass fraction that falls back, and `f` the fraction of prefill wall time inside expert GEMMs. Sketched GEMM time is `1/4` of exact.

\[
\text{time} = (1-f) + f\big((1-p)/4 + p\big).
\]

Design point `f = 0.70`, `p = 0.10`: time `= 0.30 + 0.70 × 0.325 = 0.528`, speedup `1.90×`.

**Exact Expected Gain and Budget.** `1x` decode first, because `W_s` is smaller for safe experts on the decode path too. Decode byte ratio on the expert slice: `(1-p) × 0.25 + p = 0.325`. With `qmmf` at `46%`: time `0.54 + 0.46 × 0.325 = 0.690`, so EXL3-path `1x` ceiling `328.21 / 0.690 = 476 tok/s`, and FP8-path ceiling `303.45 / 0.690 = 440 tok/s`. Prefill, if the design point holds: **`PF32k ≈ 13404 × 1.90 = 25.5K tok/s` on `sm_120`**, **`PF16k ≈ 4500 × 1.90 = 8.55K tok/s` on `sm_121`**. Both clear `22.1K` and `6839`. Extra VRAM is `τ_e`: `256 × 48 × 2 B ≈ 24 KiB`. No `+3 GiB` chunk buffer. The GDN `α` path is not touched, so `p90(α) ≥ 0.9991` stays on the exact scan. Watts `≤ 300 W`: fewer `K` FLOPs and fewer bytes.

**Kill Test (`<30m`).** Minute 1: measure `f` on a `16K` prefill. **KILL** if `f < 0.55` (even `p = 0` cannot clear `22.1K`). Minute 5: `τ_e` on one layer, `p` on `4` prompts. **KILL** if `p > 0.25`. Otherwise one `PF32k` and one Spark `PF16k`, plus Hard-20. **PASS:** `sm_120 PF32k ≥ 22100` at `≤ 300 W`, `sm_121 PF16k ≥ 6839`, Hard-20 `≥ 19/20`, `1x` decode `≥ 303` on FP8 and `≥ 320` on the mxfp8 EXL3 path. **KILL:** any speed miss, or a probed KL `> 0.01` on a token the gate called safe.

**Screen.** Sketch-patch reads a sidecar beside the full expert. Spectral waterfall exits on singular slabs. This replaces `W` by `SW` only when `τ_e` says the operator norm is small, and falls back to the exact GEMM otherwise.

### W11-P02 · HORNER-SPLIT

**Plain-English Hook.** The stiff GDN mode is a geometric series. Channels with `α` at or above the measured `p90` are four scaled GEMMs plus a cubic remainder bound, and the bottom tail keeps today's exact scan, with under `8 MiB` of extra store.

**Exact Math.** `δ_t = −ln α_t`, `P_t = exp(−∑_{i≤t} δ_i)`.

\[
S_n = \sum_{j=1}^{n} \frac{P_n}{P_j} v_j k_j^\top.
\]

On a block of length `m`, `P_n/P_j = exp(−Δ_{j,n})` with `Δ` the prefix difference of `δ`. Cubic Horner:

\[
e^{-\Delta} = 1 - \Delta + \Delta^2/2 - \Delta^3/6 + R_4, \qquad |R_4| \le \Delta^4/24.
\]

Four GEMMs, scales `1, Δ, Δ^2, Δ^3` known from a scalar prefix of `δ` before the GEMM. For `α = 0.9991`, `δ ≈ 9.0×10^{-4}`, `|R_4| < 10^{-4}` forces `m ≤ 245`. Use `m = 192`. Channels below the measured `p90` stay on the exact scan. Extra store: four FP16 scale vectors, `4 × 32768 × 16 heads × 2 B = 4 MiB` at `32K`. Not a `+3 GiB` chunk workspace. Not an iterated coarse/fine loop.

**Exact Expected Gain and Budget.** `1x` decode first: this rewrite is prefill-only, so `1x C1` stays `303.45` on FP8 `sm_120` and `68.55` on `sm_121`. Prefill expectation **only if** the profiler gate holds (GDN-exposed wall `≥ 45%`, rewritten GDN `≤ 10%` of original wall): time fraction `0.60`, **`PF32k ≈ 13404 / 0.60 = 22.3K`**, **`PF16k ≈ 4500 / 0.60 = 7.5K`**. Watts `≤ 300 W` on `sm_120`. Spark stays in the stock envelope.

**Kill Test (`<30m`).** Minute 1: histogram of `α`, and the GDN kernel's share of `PF16k`. **KILL** if fewer than `80%` of channels satisfy `(192 δ)^4/24 < 10^{-4}`, or if GDN-exposed wall `< 30%`. Minute 15: one `32K` prefill, relative state error versus an FP32 serial scan on `1024` random state entries. **PASS:** max relative `|ΔS| ≤ 10^{-3}`, `sm_120 PF32k ≥ 22100` at `≤ 300 W`, `sm_121 PF16k ≥ 6839`, Hard-20 `≥ 19/20`, `1x` decode within `1%` of `303.45 / 68.55`, extra VRAM `≤ 16 MiB`. **KILL:** state error above `10^{-3}`, or either prefill number short.

**Screen.** Macro-affine uses local-zero-init macro steps. Parareal iterates a coarse propagator and was killed with relative error `2–10`. Chunk-solo at `16384` paid `+3.06 GiB` for `+0.44%`. This is a single-shot cubic expansion with an a-priori remainder, split by the measured `α`.

## 6. Extreme long context

### W11-C01 · GAP-CERT-REMAT

**Plain-English Hook.** Walsh scores already rank blocks well enough that math is `12/12`. Recompute exact `K,V` from the token tape for the top few blocks only when a per-head distortion gap certifies the true top-1 sits inside that list.

**Exact Math.** Let `σ_{(k)}` be the `k`-th highest FWHT-16 + lognormal block score on head `h`, and `δ_h` the max absolute score error of that approximation on calibration (one FP32 per head).

\[
\mathrm{cert}(h) = \mathbf{1}[\sigma_{(4)} - \sigma_{(5)} > 2\delta_h].
\]

If `cert` is true, rematerialize exact `K,V` for those `4` blocks from the token tape (`uint32` ids) and re-score. If false, widen to top-8 and test `σ_{(8)} − σ_{(9)} > 2δ_h`. If that fails too, that head's answer is not certified. Fail closed: do not emit the needle answer from the Walsh scores alone. `δ_h` is `12 × 8 × 4 B = 384 B`.

**Exact Expected Gain and Budget.** `1x` first. Short prompts never touch the tape: `303.45 / 68.55` unchanged, and the `262K` `1x` of `223.69` stays within a rematerialized-block swap. Tape at `262K` is `1 MiB`; at `8,388,608` tokens it is `32 MiB`. Exact swap of `4` blocks, `256` tokens, `128`-d, `K` and `V`, FP8: `4 × 256 × 128 × 2 = 256 KiB` per head. VRAM stays `≤ 23.2 GiB` on the `22.78 GiB` stack. Remat runs once when the question arrives, not per decode token. Watts: one extra local projection per certified head, far under the prefill joules.

**Kill Test (`<30m`).** Calibration of `δ_h` on `16` needles, then Hard-20 at `262K`, the `255K` needle, and one planted `1M` needle. **PASS:** Hard-20 `≥ 19/20`, math `12/12`, both needles exact, `1x C1` at `262K ≥ 210`, VRAM `≤ 24 GiB`, and `≥ 90%` of needle heads certify by top-8. **KILL:** any head that holds the needle fails the top-8 gap test, or Hard-20 `≤ 17`. Negative control: remat disabled must return to `17/20` on this stack.

**Screen.** Remat-fault is a general page fault on far `KV`. Cert-page skips by a mass bound. This faults at most `8` blocks, and only when the Walsh gap beats twice the measured per-head score distortion.

### W11-C02 · FRIEZE-PAGE

**Plain-English Hook.** An `8M` tape cannot keep exact `KV`, and a flat Walsh spectrum will not point at a time-local needle. A Frieze–Kannan cut sketch per page proposes a short candidate list, and only those pages are recomputed exactly from the tape.

**Exact Math.** Pages of `128` tokens: `8,388,608 / 128 = 65,536` pages. A fixed hash puts token ids into `k = 8` parts. Each page stores the `8 × 8` part-to-part densities as uint8 (`64 B`). Query tokens use the same hash. Score is the cut form

\[
s(q, p) = u_q^\top M_p v_q.
\]

Frieze–Kannan: there is a complexity `k = O(1/ε^2)` whose cut-norm error is at most `ε`. At `k = 8` the error is coarse, so the candidate set is every page within `ε_cal · \|u_q\|\|v_q\|` of the best score, with `ε_cal` measured on `16` planted pages. Exact `K,V` is rematerialized for that band only. If the band exceeds `32` pages, the sketch is not selective and the run fails closed instead of scanning `8M`.

**Exact Expected Gain and Budget.** `1x` first: ordinary short-prompt decode does not read the sketch, so `303.45 / 68.55` and Hard-20 on the short FP8 path stay put. Sketch `65,536 × 64 B = 4 MiB`. Tape `32 MiB`. Total extra `≤ 40 MiB`, on both `sm_120` and `sm_121`. Exact remat is once per query, for `≤ 32` pages (`≤ 4096` tokens) through the retrieval heads. Decode after that uses the exact window plus the existing compressed background. Watts: one small projection, inside both envelopes.

**Kill Test (`<30m`).** Synthetic tape with one planted rare span at `1M` and one at `8M`. CPU builds the sketch; one GPU recomputes the band and runs the retrieval head. **PASS:** both needles match exactly, band size `≤ 32` pages on each, extra VRAM `≤ 64 MiB`, short-prompt `1x` within `1%` of `303.45` and `68.55`. **KILL:** the true page falls outside the band, or the band exceeds `128` pages. Negative control: a second needle whose tokens were excluded from the part hash must fail closed (band empty or miss), not return a wrong span.

**Screen.** Rabin-span fingerprints contiguous polynomials. The wavelet matrix answers rank/select on the tape. Cubic-disjunct superposes `KV` values. This stores an `8 × 8` cut-density matrix per page and exact-recomputation is limited to the Frieze–Kannan band.

---

**First GPU slots, in order:** `W11-D01` minute-1 byte and watt gate (it either dies in five minutes or it is the `606` attempt), `W11-Z01` (same kernel as the live `328.21`), `W11-P01` minute-1 GEMM-fraction gate. Quality slots `W11-Q02` and `W11-C01` can share a machine after those three abort-or-pass.