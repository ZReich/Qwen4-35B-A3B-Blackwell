Wave 10 is fourteen new mechanisms. They were screened against the 643-title exclusion list. None of them fold or shrink the rank-256 `CB_MCG` table. Stiff GDN channels stay exact: `p90(α) ≥ 0.9991` amplifies a write error by about `1/(1−α) ≥ 10^3`, so any approximate residual on those writes is a kill.

Baselines used below, `1x` single-stream first. `sm_120` is the RTX PRO 6000 Max-Q at `≤ 300 W`, `1,792 GB/s`. `sm_121` is GB10, `273 GB/s`.

| Surface | `sm_120` | `sm_121` |
|---|---|---|
| Current `1x` C1 | `300.14–303.45` tok/s FP8 | `65.85` FP8, `73.16` on `P1-B0` |
| Decode bar | `≥ 620` tok/s (`606.84` Basalt DFlash2, `2.022×` on `300.14`) | `≥ 130` tok/s (bar is `119.8`) |
| Prefill bar | `≥ 22,100` tok/s at 32K (`1.687×` on `13,102`) | `≥ 6,839` (`1.545×` on `4,426`) |
| Bytes if decode were bandwidth-saturated | `1,792e9 / 300.14 = 5.97 GB/token` | `273e9 / 65.85 = 4.15 GB/token` |
| 16 GiB / 8 GiB weight ceilings on the `22.11 GiB` at `2.633 bpw` body | `1.905 bpw` / `0.952 bpw` | same weights |

A 30-minute PASS means the premises that imply the bar survived measurement. A KILL retires the idea. No PASS below claims a full-suite trophy the 30-minute window did not run.

## 1. Universal wildcards

`B = 1` on every open-source stack. No extra expert traffic.

### W10-U01 · SUNFLOWER-CORE

**Plain-English Hook.** Tool-argument sets that share a core are a sunflower. Emit the core once, then only the petal that changed.

**Exact Math.** For argument-hashes `A_i ⊂ {0,1}^256` kept as four `u64` limbs, a 3-petal sunflower is a triple with `A∧B = A∧C = B∧C = K` and `K ≠ ∅`. The petal of `i` is `A_i ⊕ K`. Erdős–Rado says any family of more than `r!(k−1)^r` sets of size `r` contains a `k`-sunflower. The runtime test does not need that bound. On each tool token, check the last `16` sets: `C(16,3) = 560` triple-ANDs, about `560 · 4` limb operations, and only when a tool call is actually emitted. On a hit, the sampler is constrained to tokens that encode `(K, petal)` and the repeated core bytes are copied from the earlier span.

**Exact Expected Gain and Budget.** Canonical `1x` C1 stays on the current number: `300.14` tok/s on `sm_120`, `65.85` on `sm_121`. The matcher is off the MoE path. Register state is `16 · 32 = 512 B`. Extra FLOPs are zero on non-tool tokens. Watts stay inside the current socket draw. The win is agentic work per model call. If `≥ 15%` of tool turns collapse, agentic GEO should move from `600.5` toward `≥ 648` on `sm_120` and from `143.1` toward `≥ 154` on `sm_121`, because those turns stop re-reading experts for a core that was already generated.

**Kill Test (`<30m`).** Thirty-two recorded agent traces, matcher on, greedy decode. **KILL** if sunflower hits `< 5%` of tool turns, or any collapsed call disagrees with the unconstrained core bytes, or `1x` C1 moves by more than `1%`. **PASS** if `≥ 15%` of tool turns collapse, collapsed calls match the unconstrained arguments exactly, Hard-20 stays at the stack's current score (`19/20` FP8, or `17/20` if the stack is `P1-B0`), and `1x` C1 is `300 ± 1%` / `65.85 ± 1%`.

### W10-U02 · SPERNER-WALK

**Plain-English Hook.** A three-way constrained decision is a labeled triangle. Sperner's lemma hands back a rainbow cell, so the model stops sampling plans that cannot be feasible.

**Exact Math.** Fix a triangulation `T` of a triangle with `V = 16` vertices and `F` faces, built once. Colors `{0,1,2}` are the three constraints (budget, latency, tests). Vertex labels are `c(v) = argmax_{i<3} w_i^⊤ h`, with three offline probes `w_i ∈ R^{2048}` (`12 KiB` total). Boundary vertices use only the two colors of their edge, so the labeling is a Sperner labeling. The dual graph connects faces that share a `{0,1}` edge. The outside face has odd degree. Walk from that face. A face of degree 1 is rainbow, and the number of rainbow faces is odd. The walk is `O(F)` with `F < 32`. The decision is the barycenter of the rainbow face, mapped to the legal plan at that point. Wrong probes still return a cell. Label accuracy is the whole hypothesis.

**Exact Expected Gain and Budget.** `1x` C1 unchanged at `300.14` / `65.85` tok/s. Probes run once per constrained decision, `3 · 2048` FMAs, under `0.2%` of one projection and off the expert fetch. No MoE byte increase. Watts unchanged. The intended move is feasible-plan rate on constrained agent tasks, not tokens per second.

**Kill Test (`<30m`).** One hundred scripted decision points with a known feasible label, probes fit on a disjoint 200. **KILL** if probe agreement with the oracle is `< 90%`, or the walk's barycenter is infeasible on `> 5%` of points where all three probes were correct, or `1x` C1 drops `> 1%`. **PASS** if probe agreement is `≥ 90%` and, on 30 constrained tasks, feasible-plan rate rises by `≥ 10` points absolute while `1x` C1 stays within `1%` and Hard-20 does not drop.

### W10-U03 · FREIMAN-LOCK

**Plain-English Hook.** Integer streams with small doubling are generalized arithmetic progressions. Once the energy test locks, the next integers are the progression, not new samples.

**Exact Math.** Let `A` be the last `32` integer literals. Doubling constant `K = |A+A| / |A|`. Additive energy `E(A) = |{(a,b,c,d) ∈ A^4 : a+b = c+d}|`. Balog–Szemerédi–Gowers: `E(A) ≥ |A|^3 / K` puts `A` within a small symmetric difference of a set with small doubling. Freiman: `|A+A| ≤ K|A|` puts `A` inside a GAP of dimension `d ≤ d(K)` and size `≤ f(K)|A|`. Lock only for `K ≤ 2.5` and dimension `≤ 2`, and only when every element of `A` sits on `a0 + n1 v1 + n2 v2` with `n_i ∈ Z` exactly. The lock emits the coefficient of the next point. If the following model token disagrees with the GAP, the lock opens and that trace is a failure. Sumset cost is `32^2` integer adds, on integer tokens only.

**Exact Expected Gain and Budget.** Canonical `1x` C1 stays `300.14` / `65.85` on ordinary C1 text, because the lock stays dark. On traces that lock, model calls per output integer fall. With a lock covering the next `16` integers, those spans cost one coefficient sample plus a host expand. Extra state is `32` int64s. No weight traffic. MoE bytes fall on locked spans because those tokens are not decoded.

**Kill Test (`<30m`).** Forty arithmetic traces with known integer streams. **KILL** if any lock emits a value off the true stream (fail closed: that single event kills), or locks trigger on `< 20%` of traces that are genuinely rank-1 or rank-2 progressions, or a locked span changes Hard-20. **PASS** if `≥ 30%` of the arithmetic traces lock, every locked continuation matches the reference for `16` steps, and canonical `1x` C1 stays within `1%`.

### W10-U04 · DEGREE2-LOCK

**Plain-English Hook.** A Boolean function of at most eight inputs is often a degree-2 polynomial. Interpolate it, and ship the polynomial only when held-out tests pass.

**Exact Math.** Domain `{0,1}^n`, `n ≤ 8`. The multilinear space of degree `≤ 2` has dimension `1 + n + C(n,2)`. At `n = 8` that is `37`. Given tests `(x_t, y_t)`, solve `M c = y` for the `37` coefficients over `Q`, then round to integers. Accept the lock only if residual is `0` on the fit set and on a disjoint held-out set of `≥ 16` tests. The emitted body evaluates `c0 + Σ c_i x_i + Σ c_{ij} x_i x_j` with integer arithmetic. A single held-out miss deletes the lock and the original model text stands. This is an identity on the test domain, not an approximation.

**Exact Expected Gain and Budget.** `1x` C1 unchanged at `300.14` / `65.85`. The solve is a `37×37` CPU factorization, microseconds, beside decode. No expert bytes. On tasks that lock, generated tokens for that function drop from a loop or a truth table to a few dozen coefficient tokens. Hard-20 code is unchanged because a failed hold-out never replaces the body.

**Kill Test (`<30m`).** Thirty pure functions with `n ≤ 8` drawn from coding prompts, half truly degree `≤ 2` and half degree `≥ 3` or non-polynomial. **KILL** if any locked body fails a held-out test, or if a degree-`≥ 3` function locks. **PASS** if `≥ 8` of the degree-`≤ 2` functions lock, all held-out tests on locks pass, no high-degree function locks, and `1x` C1 stays within `1%`.

## 2. Radical quantization

New quantizers. The `CB_MCG` table is not read, folded, or resized. Rate is measured on the same body that is `22.11 GiB` at `2.633 bpw`.

### W10-Q01 · TASK-SPAN-EXACT

**Plain-English Hook.** Keep the few weight-space directions that move AIME, GPQA, and code exact, and quantize only the orthogonal complement.

**Exact Math.** On a calibration split of task prompts, finite-difference the residual at the layer output, `J ∈ R^{T × d}`, and take the top `k = 8` right singular vectors `u_1..u_8`, one shared basis per layer (`8 · d · 2` bytes). For each weight row `w ∈ R^n`,

```
c_j = ⟨w, u_j⟩          stored as FP16, exact
w_⊥ = w − Σ_j c_j u_j   this is what gets quantized
```

Bulk rule, average `1.75 bpw`: the `75%` of groups with RMS above the row median use 2-bit Lloyd on 4 weights; the low-RMS `25%` store a sign bit. Overhead of the eight coordinates is `128/n` bpw. On `n = 2048` rows the total is `1.75 + 0.0625 = 1.812 bpw`. Dequant is `ŵ = Σ c_j u_j + Q^{-1}(w_⊥)`, then the existing GEMM. No trellis, no `CB_MCG`.

**Exact Expected Gain and Budget.** `1x` first. At `1.812 bpw` the body is `22.11 · (1.812/2.633) = 15.22 GiB`, inside 16 GiB and above the 8 GiB line. Decode stays bandwidth-bound, so plain `1x` scales about as `2.633/1.812 = 1.453×` if dequant is hidden: FP8-equivalent `300.14 → ~436` tok/s on `sm_120`, and `65.85 → ~96` on `sm_121`, before DFlash. That does not by itself clear `620` / `130`. The quality target is the point of this slot: top-1 `≥ 98.5%` (above `98.15`) and KL `≤ 0.012` (below `0.0151–0.0188`), with the task slice below. Extra VRAM for the bases: `L · 8 · 2048 · 2 ≈ 1.5 MiB` at `L = 48`. Watts: fewer bytes, so socket power should fall, and anything above `300.00 W` on `sm_120` is a kill.

**Kill Test (`<30m`).** Minute 1: measure real average bpw. **KILL** if it exceeds `1.90`. Then swap one mid layer, 2048 teacher-forced tokens. **KILL** if that layer's KL contribution rises by `> 0.003`, or top-1 falls by `> 0.5` point. Negative control, same rate, eight random orthonormal directions: **PASS** only if the task basis beats the random basis by `≥ 0.005` KL on a held-out 512. If the layer screen passes, run Hard-20 and a 32-item slice (8 arithmetic, 8 science, 16 code). **PASS** if Hard-20 is `≥ 19/20`, the slice has zero misses beyond the FP8 reference, top-1 on 2048 tokens is `≥ 98.5%`, KL `≤ 0.012`, and resident weights `≤ 16.0 GiB`. A full AIME25/GPQA/LCB v6 run does not fit in 30 minutes and is not claimed here.

### W10-Q02 · RAUZY-MASK

**Plain-English Hook.** The mask of large weights is a low-complexity substitution word. Store the Rauzy seed and the innovations, and store magnitudes only on the mask.

**Exact Math.** Tribonacci substitution on `{1,2,3}`: `σ(1)=12`, `σ(2)=13`, `σ(3)=1`. Incidence matrix

```
M = [[1,1,1],
     [1,0,0],
     [0,1,0]]
```

The dominant eigenvalue `ρ ≈ 1.839` is Pisot (`ρ^3 = ρ^2 + ρ + 1`, other roots inside the unit disk), so the fixed point has pure-point diffraction and factor complexity `p(n) = 2n+1`. For each expert row, the mask is `|w_i|` at or above the row's 90th percentile. Viterbi forces the mask onto the factor automaton of `σ`. Stored per row: start state (`1 B`), a run-length list of innovation positions where the real mask disagrees, 4-bit Lloyd magnitudes on the mask, and nothing on the zeros. Rate is `4 · ρ_mask + 8 · ρ_innov` bits per weight, plus the state byte. Target `ρ_mask ≤ 0.10` and `ρ_innov ≤ 0.04`, which is `0.40 + 0.32 = 0.72 bpw` before scales. With a 4-bit scale per 32 weights (`+0.125`) the design point is `≈ 0.85 bpw`.

**Exact Expected Gain and Budget.** `1x` first, and only if the rate is real. At `0.85 bpw`, `22.11 · (0.85/2.633) = 7.14 GiB`, inside 8 GiB. Bandwidth scaling `2.633/0.85 = 3.10×` would put plain `1x` near `300 · 3.1 ≈ 930` tok/s on `sm_120` and `65.85 · 3.1 ≈ 204` on `sm_121` if dequant of a 128-wide tile stays in registers (three substitution steps, then Lloyd lookup). That is the upside the kill test is there to destroy if the mask is not substitutive. Quality target if the mask carries the row: top-1 `≥ 98.5%`, KL `≤ 0.012`, same 32-item slice as `W10-Q01`. GDN layers are included only when the per-layer relative error on `v` is `≤ 10^{-5}`, because `1/(1−α) ≥ 10^3` would otherwise turn a `10^{-3}` error into an `O(1)` state error.

**Kill Test (`<30m`).** CPU first, one layer, no GPU: factor complexity of 200 masks. **KILL** if median `p(32) > 96`. If that passes, requant that layer and run 128 teacher-forced tokens. **KILL** if relative RMS of `Wx` exceeds `0.02`, or innovation rate implies `> 1.40 bpw`, or a GDN layer in the sample exceeds `10^{-5}` relative error on `v`. **PASS** the screen only if `p(32) ≤ 96`, bpw `≤ 0.95`, layer KL increase `≤ 0.002`, and a 64-token greedy string matches FP8 on a non-GDN layer. Hard-20 runs only after that screen. Missing the screen is a KILL, not a tune.

## 3. Zombie synergy

### W10-Z01 · SKOROHOD-INJECT

**Plain-English Hook.** `P1-B0` already has the FP4 remainder in the FP32 accumulator epilogue. Feed that remainder into the BFP15 GDN write, whose KL is already zero, and leave the fast GEMM path untouched.

**Exact Math.** Let `Q` be the E2M1 quantizer and `y` the FP32 MMA accumulator. The remainder `r = y − Q(y)` is a Skorohod correction: for a downstream logit functional `F`,

```
E[F(Q(y)) − F(y)] = −E[⟨DF, u⟩]
```

when `u` is chosen in the GDN input slot. Parameterize `u = β_ℓ r` with one scalar `β_ℓ` per layer. The BFP15 GDN update, which measured `KLD = 0`, becomes `v ← v + β_ℓ r`. Stiff decay stays the native `α`. Because `p90(α) ≥ 0.9991`, the injection persists for `≥ 10^3` tokens, which covers Hard-20, and `|α| < 1` keeps it bounded. Clip so the added state energy is `≤ 1%` of the BFP15 state energy. The MXFP8-in / FP4-out MMA is not modified, so the `73.16` path stays the critical path. Re-dequantizing FP4 and subtracting cannot recover `r`. The kernel must capture `r` before the cast. If the epilogue discards the accumulator, the idea is unimplemented and dies.

**Exact Expected Gain and Budget.** `1x` first, on Spark, where this stack is the speed leader: design point `≥ 72.0` tok/s against `73.16`, Hard-20 from `17/20` to `≥ 19/20`. On `sm_120` the same epilogue add is `O(d)` per token, under `1%` of `qmmf` if it is fused into the GDN write, so FP8 `1x` C1 stays `≥ 297` and a `P1-B0`-style port should not give up more than `1.5%`. Extra state: `L` scalars, `192 B`. Extra VRAM: the remainder is not stored, it is consumed. Power: the added adds are far below `1 W`. Prefill must stay `≥ 4,300` tok/s on Spark `PF16k` (baseline `4,490`).

**Kill Test (`<30m`).** Minute 1, one layer, Spark: confirm `r` is nonzero before the cast. **KILL** if only the already-quantized FP4 value is visible. Fit `β_ℓ` on a 9-point grid, 32 prompts, minimizing KL to the FP8 teacher. **KILL** if the best grid point reduces held-out KL by `< 10%` relative. Otherwise Hard-20 once. **PASS** if Hard-20 is `≥ 19/20`, `1x` C1 is `≥ 72.0` tok/s, `PF16k ≥ 4,300`, and VRAM is within `+50 MiB` of `P1-B0`. **KILL** if `1x < 70` or Hard-20 stays `≤ 17`.

### W10-Z02 · SEQUENCY-2FORM

**Plain-English Hook.** `FWHT-16 sealkv3` is at `16/20` and `KLD = 0.0350`, while EXL3 with BF16 KV was `14/20`. Fit a rank-2 bilinear correction in the Walsh domain so the systematic logit bias moves toward the FP8 teacher, without adding KV bits.

**Exact Math.** On each QSA head the score is `q_w · k_w` in `R^{16}`. Add a rank-2 symmetric form and a rank-2 skew form:

```
Δ = (u1·q)(u1·k) + (u2·q)(u2·k) + (u·q)(v·k) − (v·q)(u·k)
```

Six vectors in `R^{16}` per head. Storage `12` QSA layers `· 8` heads `· 6 · 16 · 2 B = 18 KiB`. The score kernel does six length-16 dots. Fit by alternating least squares on the logit residual `logit_FP8 − logit_FWHT`, calibration 2048 tokens, held-out 512. High sequency (`s ≥ 8`) is penalized so the 255K needle, which already passes, does not move: coefficient energy on `s ≥ 8` is capped at `10%` of `‖Δ‖`. KV bytes stay the 4-bit FWHT packing. C4 at 262K stays near `22.78 GiB`.

**Exact Expected Gain and Budget.** `1x` first, at the long context where this stack was measured: `223.69` tok/s at 262K on `sm_120`. The extra dots are invisible next to attention, so the budget is `≥ 220` tok/s and `≤ 23.0 GiB`. Short-context `1x` C1 stays on the EXL3 number `300.8–310.4` code. Spark `1x` is unchanged to `1%`. Target Hard-20 `≥ 19/20` and `KLD ≤ 0.020`, with the 255K needle still passing. Watts unchanged.

**Kill Test (`<30m`).** Fit one QSA layer. **KILL** if held-out logit MSE falls by `< 15%`. If it falls by `≥ 40%`, fit all QSA layers and run Hard-20 plus one 255K needle. **PASS** if Hard-20 is `≥ 19/20`, the needle passes, `KLD ≤ 0.020`, VRAM `≤ 23.0 GiB`, and `1x` at 262K is `≥ 220` tok/s. **KILL** if Hard-20 stays `≤ 16` or the needle fails.

## 4. Decode speed

Both ideas are exact on committed residuals. Approximate residuals on stiff GDN writes are refused.

### W10-D01 · HOLD-BUNDLE

**Plain-English Hook.** A DFlash verify that re-reads each expert for every draft row is leaving the bandwidth on the table. Hold the tile once and apply it to the whole bundle before it leaves SMEM.

**Exact Math.** For a verify bundle of `γ` rows and expert tile `W ∈ R^{m × k}` in FP8 or MXFP, bytes today are `γ · m · k` if each row reloads `W`, and `m · k` if the tile stays live. SMEM holds one `64×128` FP8 tile (`8 KiB`) plus `γ` activation strips. Cycle time per tile is one TMA plus `γ` MMA fragments. Arithmetic intensity moves from `≈ 2` FLOPs/byte at `γ = 1` to `≈ 2γ`. The output matches the reloading kernel bitwise, including the GDN write, so the `α`-stiffness constraint is satisfied by identity, not by an error budget. Speedup on the expert share `f` of `1x` time is

```
t' = (1 − f) + f · (b_unique / b_measured)
S' = S0 / t'
```

`S0 = 300.14` on `sm_120` and `65.85` or `73.16` on `sm_121`. Clearing `620` needs `t' ≤ 300.14/620 = 0.484`, so the expert term must give up about half of token time. Clearing `130` from `65.85` needs `t' ≤ 0.507`.

**Exact Expected Gain and Budget.** `1x` first. If the profiler finds `b_measured / b_unique ≥ 3` and `f ≥ 0.60`, then `t' ≤ 0.40 + 0.60/3 = 0.60`, which is only `500` tok/s, short of `620`. The bar needs `b_measured / b_unique ≥ 4` and `f ≥ 0.70`: `t' = 0.30 + 0.70/4 = 0.475`, `S' = 632` tok/s on `sm_120`, and `65.85/0.475 = 139` or `73.16/0.475 = 154` on `sm_121`. VRAM unchanged. The SMEM footprint is `8 KiB` per CTA. Power stays under the cap because the same work moves less data. If the hold pushes past `300.00 W`, it is a KILL.

**Kill Test (`<30m`).** Ten minutes of byte counters around one verify step. **KILL** if expert bytes per verify token are `< 1.8×` the unique-expert working set (the hold is already there). Otherwise fuse the hold on one expert layer. **PASS** if that layer's outputs match the reloading kernel bitwise, layer time drops by `≥ 2.0×`, predicted `S'` from the formula is `≥ 620` on `sm_120` and `≥ 130` on `sm_121`, and a 64-token greedy string matches. **KILL** if the layer speedup is `< 1.5×` or any committed logit differs.

### W10-D02 · DELTA-SUPPORT

**Plain-English Hook.** Cache the last exact GEMM output per layer. The next token multiplies only the channels of the residual that actually changed, and a bitwise match makes the skip exact.

**Exact Math.** `y_t = y_{t−1} + W δ`, `δ = x_t − x_{t−1}`, with `y` and `x` cached per layer (`2 · L · d · 2 B ≈ 384 KiB` at `d = 2048`, `L = 48`). Support `J = {j : δ_j ≠ 0}` in the FP8 bits of the RMSNorm output. Then `W[:, J^c] δ_{J^c} = 0` exactly, including inside a stiff GDN write. Density `φ = |J| / d`. A refresh GEMM every `32` tokens clears accumulated scheduler drift:

```
φ_eff = (31/32) φ + 1/32
t' = (1 − f) + f · φ_eff
```

Gather tax is part of the measurement, not the formula. A permutation of channels cannot raise the zero count. A rotation does not commute with RMSNorm, so none is applied.

**Exact Expected Gain and Budget.** `1x` first. `φ_eff ≤ 0.34` and `f ≥ 0.70` give `t' ≤ 0.30 + 0.238 = 0.538`, `S' = 558` tok/s, still short of `620`. The absolute bar needs `φ_eff ≤ 0.25` and `f ≥ 0.70`: `t' = 0.475`, `S' = 632` on `sm_120`, and `≥ 139` from `65.85` on `sm_121`. Cache is `384 KiB`. No extra weights. Power falls if the skip is real. A sparse kernel that pulls less than `40%` of dense GB/s loses the byte win and dies.

**Kill Test (`<30m`).** Dump 128 decode steps at two GDN layer inputs and two QSA layer inputs. **KILL** if median `φ > 0.45` (even `f = 1` cannot reach `2.02×`). If `φ ≤ 0.45`, run a sparse column kernel on one layer. **PASS** if outputs match the dense layer bitwise, sparse time is `≤ 0.45×` dense, achieved sparse GB/s is `≥ 40%` of dense GB/s, and the formula with measured `f` and `φ` yields `≥ 620` and `≥ 130`. **KILL** if any output element differs or the sparse kernel is slower than `0.7×` dense.

## 5. Prefill speed

GDN scans stay exact. `p90(α) ≥ 0.9991` forbids splining or low-rank-approximating a stiff write.

### W10-P01 · PINEDO-CYCLE

**Plain-English Hook.** Expert MMA, GDN's memory traffic, and the epilogue are three resources. The layer's cycle time should be the longest phase, not the sum.

**Exact Math.** Measure phase lengths `t_M, t_T, t_E` inside one prefill layer (`t_M` tensor-core GEMM, `t_T` TMA plus GDN state traffic, `t_E` epilogue and routing). A two-buffer cyclic schedule on a persistent CTA, using `mbarrier` between TMA and MMA, has cycle

```
t_cycle = max(t_M, t_T, t_E) · (1 + τ)
```

where `τ` is the measured contention tax when all three run together. Predicted speedup is `(t_M+t_T+t_E) / t_cycle`. CUDA graphs are not used. This is a shop-schedule identity: the optimal cycle of a three-resource job is the max load. It does not change a single multiply. Greedy tokens stay identical. The `α` recurrence is untouched.

**Exact Expected Gain and Budget.** `1x` decode first, because this schedule is prefill-only: `1x` C1 stays `300.14` / `65.85`. Prefill, if `t_M = 0.50`, `t_T = 0.35`, `t_E = 0.15`, and `τ = 0.10`: `t_cycle = 0.55`, speedup `1.82×`. On the low baselines that is `13,102 · 1.82 = 23,800` tok/s on `sm_120` and `4,426 · 1.82 = 8,050` on `sm_121`. Both clear `22,100` and `6,839`. VRAM: two activation buffers for one tile, a few megabytes. Power is the risk. Overlap can raise socket power. The run is capped at `300.00 W`. If the cap cuts clocks enough to push the realized ratio under `1.69×`, the idea fails even when the uncontended math looked fine.

**Kill Test (`<30m`).** Instrument one layer, then overlap two layers for a 4,096-token chunk on each chip. **KILL** if `max(t_M,t_T,t_E) > 0.72` of the sum, or `τ > 0.20`, or any greedy token differs from the serial kernel on 128 positions, or `sm_120` power exceeds `300.00 W` after the cap. **PASS** if the 4,096-token chunk speeds up by `≥ 1.69×` on `sm_120` and `≥ 1.55×` on `sm_121` at the cap, tokens match, and the predicted 32K / 16K rates clear `22,100` and `6,839`.

### W10-P02 · MONARCH-QSA

**Plain-English Hook.** QSA projections and QSA experts are not a stiff recurrence. Replace those matrices with a Monarch product the tensor core already knows how to run, and leave every GDN write dense and exact.

**Exact Math.** A Monarch factor of width `n = 2048` and block `b = 64` is `P_1 B_1 P_2 B_2`, with `B_i` block-diagonal of `32` blocks of `64×64` and `P_i` permutations. Parameter count `2 · 32 · 64^2 = 262,144` against `n^2 = 4,194,304`, a `16×` cut. Each `64×64` block is one MMA tile. Permutations are TMA swizzles. Projection is the closed-form block SVD, not an iterative ALS. Relative error `ε = ‖W − M‖_F / ‖W‖_F`. Stiff rule: a matrix that writes `v` into a GDN state with `α ≥ 0.9991` stays in the original bytes. Those channels amplify error by `≥ 10^3`, and a post-hoc Monarch factor will not hold `10^{-5}` relative. Compressible share `f_c` is the prefill time in non-stiff GEMMs. With microbench speedup `s` on that share,

```
t' = 1 − f_c · (1 − 1/s)
```

Need `t' ≤ 1/1.687 = 0.593` on `sm_120` and `t' ≤ 1/1.545 = 0.647` on `sm_121`.

**Exact Expected Gain and Budget.** `1x` decode first. Those same factors are smaller, so decode bytes on the compressible share fall too. If `f_dec` is that share of `1x` time and `s ≥ 4`, `t'_dec = 1 − f_dec · 0.75`. A decode `f_dec` of `0.30` gives only `1.29×` (`300 → 387`, `65.85 → 85`), under the decode bars. This slot is a prefill idea. Prefill example: `f_c = 0.55`, `s = 6` gives `t' = 1 − 0.55·(5/6) = 0.542`, speedup `1.85×`, which is `13,102 · 1.85 = 24,200` and `4,426 · 1.85 = 8,180`. Storage replaces the dense QSA tensors. It does not add a second copy. Power should drop with FLOPs. Over `300.00 W` is a KILL.

**Kill Test (`<30m`).** Factor one QSA projection at `b = 64`. **KILL** if `ε > 10^{-3}`, or a 128-token swap of that layer moves KL by `> 0.002`, or the microbench is `< 3.0×` the dense FP8 GEMM. From the existing phase split, compute `f_c`. **KILL** if predicted `t'` misses `0.593` on `sm_120` or `0.647` on `sm_121`. **PASS** the screen if `ε ≤ 10^{-3}`, layer KL increase `≤ 0.002`, microbench `≥ 3×`, and both predicted prefill rates clear `22,100` and `6,839`. GDN tensors are checked to be byte-identical to the original. A full-model Hard-20 is outside this 30-minute screen.

## 6. Extreme long context

Short-context `1x` and Hard-20 stay on the certified path. These indexes are extra structures beside KV.

### W10-C01 · AHO-SPAN

**Plain-English Hook.** An 8M-token passphrase is a string. Match it with a failure-link automaton over the token tape, then rematerialize only that window from a GDN checkpoint.

**Exact Math.** Token tape `uint32[N]`, `N = 8,388,608`, `32 MiB`. At question time, build the Aho–Corasick automaton of the question's contiguous n-grams for `n ∈ [4,16]`. Failure links make the scan `O(N + Z + M)` for `Z` pattern nodes and `M` matches. Take the longest verified match. GDN checkpoints every `8,192` tokens store the exact recurrent state. Replay from the previous checkpoint through the match, at most `8,192` tokens, and build FP8 KV only for that window plus a 128-token sink. Attention logits outside that window are masked. The tape compare is exact, so a false automaton hit cannot return a needle. Paraphrases that share no n-gram do not match. That limitation is explicit.

**Exact Expected Gain and Budget.** `1x` first, short prompt: the automaton is off, so `1x` C1 stays `300.14` / `65.85` and Hard-20 stays on the certified score. At 8M, the scan is `32 MiB`, which is `18 μs` on `sm_120` (`32 / 1,792,000` seconds) and `120 μs` on `sm_121` (`32 / 273,000` seconds). The cost that matters is the remat of `≤ 8,192` tokens, paid once per needle, not per decode step. Checkpoint bytes are `measured_state_bytes · 1,024`. **The design fits the tiny-VRAM claim only if that product is `≤ 768 MiB`.** Index RAM is the tape plus the checkpoint table. KV for the live window is one page.

**Kill Test (`<30m`).** Minute 1: measure GDN state bytes. **KILL** if `1,024` checkpoints exceed `768 MiB`. Otherwise plant verbatim passphrases at `4M` and at `8M−128` in a synthetic tape, plus one paraphrase that shares no 4-gram. **PASS** if both verbatim needles return the exact span, the remat window's tokens match a full replay, short-prompt `1x` C1 stays within `1%`, and the paraphrase is reported as a miss rather than a wrong span. **KILL** if either verbatim miss fires, or a match returns the wrong tokens, or checkpoints exceed `768 MiB`.

### W10-C02 · WAVELET-MATRIX

**Plain-English Hook.** Order-statistic questions over a span ("the median token of the third quarter", "how many times did this id appear between A and B") have exact answers in a sequence wavelet matrix, with no KV.

**Exact Math.** Alphabet size `σ ≤ 2^{18}`. The wavelet matrix stores the bitplanes of the token tape. Rank and select are `O(log σ) = O(18)`. Space of the bitplanes is `N · 18` bits. At `N = 8,388,608` that is `18.00 MiB` exactly. A practical rank directory at `1/4` byte per symbol adds `≤ 4.5 MiB`, total `≤ 24 MiB`. Range-count, range-select, and range-quantile on any `[L,R]` are then exact integer answers. They do not approximate attention. The sampler may emit the integer the structure returns. If the question is not an order statistic, this path stays dark and the model uses ordinary KV. This is the combinatorial wavelet matrix on the token sequence. It is not a Haar transform of `V` and not a dyadic GDN pyramid.

**Exact Expected Gain and Budget.** `1x` first: off during ordinary C1, so `300.14` / `65.85` unchanged, Hard-20 unchanged. At 8M the structure is `≤ 24 MiB` plus the `32 MiB` tape shared with `W10-C01`. Query cost is a few dozen rank calls, host-side, no expert bytes. It does not change the `FWHT-16` `16/20` gap. That gap is the job of `W10-Z02`. What it changes is the class of 8M questions whose answer is a rank, a count, or a quantile, which 4-bit KV aliases even when a needle passphrase still passes.

**Kill Test (`<30m`).** Build the matrix on a `1M` tape first (`≤ 3 MiB` of bitplanes). Plant 20 queries: range counts, a median, and the 17th occurrence of a repeated id. **PASS** if all 20 match a brute-force scan, build of the `1M` matrix finishes inside the window, and a projected `8M` size is `≤ 24 MiB`. **KILL** if any query disagrees, or the directory overhead puts `8M` above `32 MiB`. Short-prompt `1x` C1 is checked once and must stay within `1%`.

## Adversarial review

**Request:** Fourteen new Wave 10 moonshots with equations, byte budgets, and 30-minute kill bars, disjoint from the 643 exclusions.

**Verdict:** COMMENT

### Spec coverage
- [x] Four universal, two quant, two zombie, two decode, two prefill, two long-context, all prefixed `W10-`.
- [x] Each entry has a hook, math, `1x`-first budget, and a numeric PASS/KILL.
- [x] `CB_MCG` is untouched. Stiff GDN writes are exact in the speed ideas.
- [x] `P1-B0` `17→19` at `≥ 72` tok/s and `FWHT-16` `16→19` inside `23 GiB` each have a slot.
- [ ] No idea was run on a GPU in this session. The bars are falsification protocols, not measurements.

### Findings
- `W10-D01`, `W10-D02` — MEDIUM. Clearing `620` tok/s needs measured expert-byte share and skip or reload ratios that may already be absent. The minute-1 counters are designed to KILL those cases. They should not be softened into a partial credit.
- `W10-Q02` — MEDIUM. A substitutive mask is a strong prior. `p(32) > 96` is expected on real rows, and that is a KILL, not a cue to add a second codebook.
- `W10-C01` — LOW. Verbatim needles are covered. Paraphrase needles are an explicit miss, not a silent fallback.

### Edge cases checked
- `p90(α) ≥ 0.9991` on approximate GDN writes — refused in `W10-P02`, `W10-D02`, and `W10-Q02`.
- FP4 remainder reconstructed by dequantizing FP4 — refused in `W10-Z01`.
- Power cap `300.00 W` — KILL condition on every `sm_120` kernel that can raise draw.
- BF16 KV at `14/20` versus FWHT at `16/20` — `W10-Z02` fits the FP8 teacher, not "more bits."

### Verification run
- Arithmetic of the VRAM, bandwidth, and speedup identities was checked by hand against the baselines in the prompt. No GPU binary was launched. Exit code: not applicable.

### Residual risk
- WATCH: decode bars at `2.02×` are only reachable if expert bytes are a large, still-wasted share. The protocols say so.
- WATCH: 30-minute screens on `W10-Q01`, `W10-Q02`, and `W10-P02` are layer screens. They are not full AIME25 / GPQA / LCB v6 runs.