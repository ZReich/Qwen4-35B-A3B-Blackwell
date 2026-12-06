# Hourly Frontier Research Wave 4 (Moonshot Focus)

Physical constraints these 14 ideas are built on (Batch 3, treated as law):

- Layer-major prefill is real: `23.07×`, `~21.7K tok/s`, `26.5×` fewer MoE weight reads, `KLD = 3.4e-7`. Expert re-read is no longer the prefill wall.
- `WARP-TANS-EXP` is bit-exact (`KLD = 0`, `256 B` SMEM): logical BF16 moves at `11.022 bpw` (`+45.2%` free BW), FP8 at `6.889 bpw` (`+16.1%`).
- 256-expert union law: `B=4` uncoupled streams activated **79 unique experts/layer** vs **8**, latency **`+269.4%`**. Every idea below is single-stream, sequential-amortized, or hard-capped on the expert union. No uncoupled multi-branch.
- Spark decode roofline after tANS, if `N_act` bytes are actually read: `tok/s ≤ BW / (N_act · bpw / 8)`. At `N_act = 3.0×10^9`, `bpw = 11.022`, `BW = 273 GB/s`: **`≤ 66.1 tok/s`**. `sm_120` at `1792 GB/s`: **`≤ 434 tok/s`**. Beating either number requires moving fewer bytes, or skipping the read. Clock tricks cannot.

Stand-in geometry for numeric plugs (replace with measured Qwen4-35B-A3B in minute 0 of each test): `d = 2048`, `d_e = 768`, `L = 48`, `K = 8`, `E ∈ {128, 256}`, GQA `n_kv = 4`, `d_head = 128`. Expert FLOPs/token `≈ 6 · d · d_e · K · L = 3.62 GFLOP`. At `21.7K tok/s` that is **`~79 TFLOP/s`**, a utilization hypothesis, not a measured SOL.

KV footprint in that geometry: `2 · L · n_kv · d_head · 2 B = 96 KiB/token` FP16, `48 KiB/token` FP8. `8M` FP8 KV `= 384 GB`. Tiny-VRAM plans keep raw token ids and materialize KV on demand.

---

## 1. Universal wildcard moonshots

### W4-01 — CBF-BUDGET
**Hook.** A control-barrier filter on the router, so the live expert union cannot repeat the 79-expert blowup. One stream. Exactly the bytes of a small union. Quality yields only when the logit gap is large.

**Math.** Window union `U_t = ⋃_{τ=t-w}^{t-1} TopK(z_τ)` with `w = 32`. Safe set `h = B* - |U_t|`, `B* = 12`. Discrete barrier, lowest logit in the candidate set first:

- Keep `e` if `e ∈ U_t` or if adding it leaves `|U| ≤ B*`.
- Otherwise replace `e` with `e* = argmax_{j ∈ U_t \ C} z_j` when `z_e - z_{e*} < μ`.
- If `z_e - z_{e*} ≥ μ`, keep `e` and let `h` go negative (barrier yields; do not destroy a decisive route).

`μ` is swept, not tuned in prose: `{0.1, 0.2, 0.5, 1.0}` on the raw pre-softmax margin. Online cost is `O(K)` after the router that already ran. No second forward. No extra expert GEMV.

Latency model from the measured two-point law (8 experts `→ 1.0×`, 79 experts `→ 3.694×`): `+0.038×` latency per extra unique expert. `B* = 12` predicts **`~1.15×` single-stream latency** on that same paraphrase workload, versus `3.69×` uncoupled.

**Cost.** Extra state: `w · K` expert ids, `< 2 KB`. Extra VRAM: none. Extra HBM: none (union shrinks). `sm_120`: helps only when unique experts were thrashing L2. `sm_121`: the entire win, because the 273 GB/s pipe is the 79-expert tax. Consumer 12–24 GB: same rule, smaller `B*` (`8` or `10`) if the working set exceeds VRAM.

**30-min kill.** Replay the Batch-3 `B=4` paraphrase prompt as **one sequential stream under the barrier** (do not launch 4 live batches). Log unique experts/layer and wall time against one unconstrained stream and against the old uncoupled run.
- **Pass:** unique `≤ 16`, latency `≤ 1.40×` the single stream, next-token KLD `≤ 5×10^{-3}` vs the unconstrained router.
- **Kill:** unique `> 40`, or KLD `> 10^{-2}`, or latency `> 1.8×` single-stream. Any of the three kills it.

---

### W4-02 — MYERSON-IRON
**Hook.** Top-8 by raw logit double-pays correlated experts. Ironed Myerson virtual values plus a similarity tax pick a less redundant set of size exactly `K`. Same bandwidth at equal `K`; fewer bytes if `K` can drop.

**Math.** Offline, per layer, per expert, from a calibration sample of router logits (`~10^5` tokens, one forward, no training):

- Empirical CDF `F_e`, density `f_e` on 64 bins.
- Virtual value `ψ_e(z) = z - (1-F_e(z)) / f_e(z)`.
- Ironing: `h(q) = ∫_0^q ψ(F^{-1}(t)) dt`, `ḡ =` greatest convex minorant of `h`, `ψ̄(z) = dḡ/dq` at `q = F(z)`. Store `ψ̄` as a 64-bin int8 LUT (`E · 64` bytes `= 16 KB` at `E = 256`).
- Similarity tax uses an 8-bit cosine on a fixed 16-d sketch of router rows (`E · 16 B = 4 KB`). Greedy: pick `e` maximizing `ψ̄_e`, then `ψ̄_j ← ψ̄_j - η · cos(e,j)`, repeat `K` times. `η ∈ {0, 0.25, 0.5, 1}`.

Online router GEMV is unchanged. Selection reads the LUT. Expert bytes scale with the `K` you actually launch.

**Cost.** VRAM `+20 KB/layer`, noise. `sm_120` / `sm_121` byte ratio at `K' < 8`, experts a fraction `f` of the token (`f ≈ 0.7` until measured): `bytes' / bytes = 1 - f · (1 - K'/K)`. `K' = 6` `→` `0.825` bytes `→` **`1.21×`** tok/s if, and only if, task NLL holds. No union growth: still one set of size `K'`.

**30-min kill.** One layer first, then all layers if the layer lives. Compare `(K=8, η=0, raw logit)` vs `(K=8, best η)` and `(K=6, best η)` on a frozen 32-prompt mix (prose, code, one math set).
- **Pass:** `K=6` virtual-value NLL `≤` raw `K=8` NLL, or `K=8` virtual-value NLL drops by `≥ 0.01` nat/token at equal bytes.
- **Kill:** both fail. Irregular CDFs whose ironed values are monotone-flat (LUT entropy `< 2` bits) also kill; the auction has nothing to price.

---

### W4-03 — CS-DELTA
**Hook.** A layer delta that is sparse in a Walsh-Hadamard basis can be stored as a sparse matrix chosen by basis pursuit, then applied as a gather GEMV. Online cost is the sparse multiply. CoSaMP runs once, offline, to choose the support. This is the RIP claim, not magnitude pruning: random measurements have to beat top-energy rows at the same sparsity or the idea is dead.

**Math.** Let `Ψ` be the Walsh-Hadamard matrix (`Ψ = Ψ^T = Ψ^{-1}`, `O(d log d)`). For one expert projection `W`:

- Draw `m = 2s` random output coordinates `Ω`, `s = d/8` and `s = d/16` both tried.
- Held-out relative error of CoSaMP recovery of `Ψ W x` from measurements `Ψ_Ω W x`, versus truncation that keeps the `s` highest-energy rows of `Ψ W`.
- Equal stored coefficients: `s · d_in`.
- If CoSaMP wins, freeze its support `S` and ship `W_S = (Ψ W)_{S,:}`. Online: gather-GEMV of `|S|` rows, then `Ψ_S^T` on the `|S|`-vector (`O(d log d)`, arithmetic, no HBM).

Byte ratio on that tensor: `|S| / d`. At `s = d/8`, **`8×` fewer bytes on the projection**. End-to-end expert bytes move only by the fraction this projection represents (down-proj is the gather after the wide hidden; treat `~1/3` of expert bytes until measured). A `3×` cut on one of three projections is **`~1.15×`** token bytes, larger if gate and up also pass.

MoE rule: sparsity is inside one expert. `K` does not grow.

**Cost.** VRAM scales by `|S|/d` on tensors that pass, unchanged on tensors that fail (mixed precision per tensor, fail-closed). `sm_121`: nearly linear tok/s gain with the byte cut, until the roofline formula. `sm_120`: same bytes, smaller tok/s gain if the kernel is compute-bound inside the tile. Consumer: this is a size win and a bandwidth win together; a tensor that fails the test is not sparsified.

**30-min kill.** Capture `X, Y=WX` for one expert, one layer, `N ≥ 4096` tokens. Split half / half.
- **Pass:** held-out `‖ΨWx - recover‖ / ‖ΨWx‖` of CoSaMP `≤ 0.5×` the top-`s` truncation at the same `s`, and `≤ 2×10^{-2}` absolute, at `s ≤ d/8`.
- **Kill:** top-energy wins, or error `> 2×10^{-2}`, or a naive dense GEMV of the full tensor is already faster than the gather at that sparsity (then the support is real but useless online). Do not write a kernel before this passes.

---

### W4-04 — SR-ZERO
**Hook.** MSE-optimal quantizers are the wrong objective in the SiLU deadzone. Stochastic resonance says mutual information through a threshold is non-monotone in noise, with a peak at `D* > 0`. Bake that peak into the quantizer zero-point. Runtime bytes, experts, and kernels stay identical. Intelligence moves, bandwidth does not.

**Math.** SiLU gate preactivation `u`. Threshold at `0`. On calibration tokens, let `Δ` be the median of `|u|` over `u ∈ [-2, 0)`. That is the subthreshold distance, measured, not assumed. Dither / zero-point offset grid:

`o ∈ {0, ±0.25Δ, ±0.5Δ, ±Δ}`

folded into the existing quantizer zero-point (offline requantize of the gate proj only). Selection criterion is not MSE. It is exact-match on a frozen 50-item math-plus-code microset, with a constraint that full-vocab KLD vs the `o = 0` quantizer stays `≤ 0.01`.

Classical SR check recorded beside the task score: bin-occupancy MI proxy `H(Q_o) - H(Q_o | u)`, `H(Q_o | u)` closed form for uniform dither inside one bin. If task score peaks at `o = 0`, the resonance hypothesis is false for this net.

**Cost.** `0` extra VRAM, `0` extra HBM, `0` extra experts. `sm_120` and `sm_121` tok/s unchanged. The only cost is a one-time requantize of gate projs. Consumer 12–24 GB: this is how a sub-1.5 bpw model gets a shot at reasoning without a second weight copy.

**30-min kill.** Requantize **one** layer's gate proj across the grid, score the microset, repeat for the worst layer and a middle layer.
- **Pass:** some `o ≠ 0` gains `≥ 3` absolute exact-match points on the 50, KLD penalty `≤ 0.01`, and the same sign of `o` wins on both layers.
- **Kill:** best `o` is `0`, or the two layers want opposite offsets (no single physical rule), or KLD moves by `> 0.01` at the task-best `o`.

---

## 2. Ultra-small quant (`≤ 8–12 GiB`, sub-1.5 bpw)

### W4-05 — EVT-RANK1
**Hook.** The function of an expert is carried by a Fréchet tail plus a rank-1 body. Store the tail sparse. Replace the body by its best rank-1, whose matvec is one dot and one axpy. Pareto shape is the gate: a light-tailed row refuses this coder.

**Math.** Per projection, per row `i`, threshold `u_i` = empirical 96th percentile of `|W_{ij}|` (also try 90 and 98).

- Tail: CSR/COO of entries `|w| ≥ u_i`, value FP8, column `uint16` (fits `d ≤ 65535`).
- Body matrix `B` (tail zeroed): one power iteration for `B ≈ a b^T`. Store `a, b` in FP16.
- Matvec: `y = a (b·x) + Tail(x)`.

Byte example, `768 × 2048` (`1,572,864` weights), 4% tail, 3 bytes/tail entry (1 FP8 + 2 index), rank-1 FP16:

- Tail `62,915 · 3 = 188,745 B`
- Rank-1 `(768+2048)·2 = 5,632 B`
- Total `194,377 B` vs FP16 `3,145,728 B` `→` **`0.99 bpw`**

Shape gate, per row, peaks-over-threshold MLE of the generalized Pareto `ξ`. If mean `ξ ≤ 0`, the body is not noise and the row stays in the fallback coder (tANS at 11.022 bpw). Fallback is per-row and visible in the bpw report. It does not silently ship a bad rank-1.

**Cost.** Decode bandwidth tracks stored bytes (no decompress blowup: the hot path is the sparse gather plus rank-1). At `0.99 bpw` vs `11.022 bpw` on experts that fully convert, expert HBM `÷ 11`. Mixed rows land in between; report the mixture. VRAM target: expert stack of a 35B-class MoE at `< 6 GB`, attention left at 4-bit (`~1–2 GB`), total **`8–12 GB`**. `sm_121` tok/s scales with the byte cut until the sparse gather's index traffic dominates (index bytes are inside the 0.99). `sm_120`: index gathers are latency-heavy; pass only if a 1024-token layer-major bucket hits `≥ 70%` of dense-tANS tok/s at this size. Consumer 12–24 GB is the point of the format.

**30-min kill.** One expert, three projections, then one full layer if the expert lives. Metric: relative output `‖(W-Ŵ)x‖/‖Wx‖` on 2048 held-out activations, and bpw including fallback rows.
- **Pass:** mean relative error `≤ 2×10^{-2}`, bpw `≤ 1.40` including fallbacks, layer KLD `≤ 5×10^{-3}` vs FP16.
- **Kill:** `ξ ≤ 0` on `> 50%` of rows, or bpw `> 1.5` once error is met, or error `> 2×10^{-2}` at the 90th percentile tail.

---

### W4-06 — PCE-CHEB
**Hook.** Order the 256 experts along the leading singular direction of the router and expand each weight coordinate as a Chebyshev series in that index. Store `P` coefficient matrices, not `E` experts. Every expert matvec becomes Clenshaw on `P` shared matvecs. The 79-expert union stops mattering: there are only `P` matrices to load.

**Math.** Router `R ∈ R^{E×d}`. Power-iterate 20 steps for the top right singular vector `v`. Order experts by `R_e · v`. Map rank `r ∈ {0..E-1}` to `ξ = 2r/(E-1) - 1`.

Across that order, DCT-II each weight coordinate, truncate to degree `P-1`. Coefficient tensors `A_0..A_{P-1}` have the shape of **one** expert. Evaluation, Clenshaw, with `α_p = A_p x` computed once per token (decode) or once per chunk (layer-major prefill):

```
b_{P} = b_{P+1} = 0
b_p = α_p + 2 ξ b_{p+1} - b_{p+2}    for p = P-1 .. 1
y(ξ) = α_0 + ξ b_1 - b_2
```

`K` experts reuse the same `α_p`. Prefill loads `P` matrices per chunk, not `E`. Decode does `P` GEMVs, not `K`, then `K` Clenshaw chains of saxpys.

Storage vs FP16 all-experts: `(P/E) · (bpw_A / 16)`. Example `E=256`, `P=8`, `bpw_A=4`: **`1/128` of FP16 expert VRAM**. If FP16 experts are `~100 GB` at `E=256`, `d_e=768`, this is **`~0.8 GB`** plus 4-bit attention. Hypothesis, killed by the Frobenius test before any claim of a 12 GB system.

**Cost.** Decode matvec count is `P`, not `K`. The speed deal is `P ≤ K` and `bpw_A < 11.022`. At `P=8`, `bpw_A=4` vs eight tANS experts: byte ratio `4/11.022 = 0.36` if one coefficient matrix equals one expert in shape. `sm_121` then approaches `1/0.36 ≈ 2.8×` the expert portion of the roofline. `sm_120` prefill is the better fit: `P` GEMMs amortized over the chunk replace up to `E` expert GEMMs (`32×` fewer weight loads at `P=8, E=256`). Consumer: only if `P ≤ 8` passes; otherwise it is a size format that slows decode, and it does not ship on 12 GB as a "fast" model.

**30-min kill.** Algebraic fit on one layer, all experts, all three projections. No SGD.
- **Pass:** `P ≤ 8` reaches mean `‖W_e - Ŵ_e‖_F / ‖W_e‖_F ≤ 0.02` and max `≤ 0.05`, and swapping that one layer's experts for Clenshaw outputs yields KLD `≤ 10^{-3}` on 64 prompts.
- **Kill:** the smallest such `P` is `> K` (decode matvecs get worse), or any projection's max relative Frobenius stays `> 0.05` at `P=16`.

---

## 3. Zero-drift (`n_10 → 0`, `KLD_net → 0`)

### W4-07 — FISHER-PICK
**Hook.** End-to-end quant KLD is usually concentrated in a few layers. Rank layers by empirical Fisher times quant-error energy. Restore only the winner, from an FP16 master of that layer, and only when the token margin is inside the noise. One extra layer-forward of one layer, not a bit-plane walk and not a full-model second pass.

**Math.** Calibration, 64 sequences, one backward, no weight update. Per layer:

`F_ℓ = mean ‖∂ log p(y|x) / ∂h_ℓ‖_2^2`

Quant error energy `q_ℓ = ‖ΔW_ℓ‖_F^2` from the quantizer residual (scalar per tensor, summed over tensors in the layer). Priority `π_ℓ = F_ℓ · q_ℓ`.

Runtime: if top-1 / top-2 logit gap `δ ≥ 5 σ_q` (`σ_q` = rms logit jitter of this quantizer on the calibration set), emit the low-bit token. If `δ < 5 σ_q`, recompute **only** `ℓ* = argmax π_ℓ` in FP16 and continue the remaining layers in low-bit from that repaired residual. Expert set of `ℓ*` is the same router decision (no union growth).

Rank-4 substitute, used only after the FP16 existence test passes: `ΔW ≈ UV^T`, `U,V` FP16, `r=4`. Bytes per `768×2048` matrix: `4·(768+2048)·2 = 22,528`. Three projections, `E=128`, `L=48`: `~0.41 GB` to hold rank-4 for every layer, while runtime applies one layer. The 30-min gate uses the FP16 recompute, not the rank-4 approximation.

**Cost.** Amortized decode overhead `≈ (1/L) · P(δ < 5σ_q)`. If the ambiguous fraction is `0.2`, overhead `≈ 0.4%` of a forward. VRAM: stream the winning layer's FP16 from host (`~1 GB` for one Qwen3-shaped layer of experts) or keep rank-4 resident. `sm_121` UMA: the FP16 stream shares the 273 GB/s pipe, so prefer resident rank-4 there. `sm_120`: host staging during the ambiguous token is hidden if the copy is `< 1 GB` and the next tokens are BW-bound. KLD target: the repaired model, not a second sampler.

**30-min kill.** Measure each layer's leave-one-out KLD by replacing that layer with FP16 in a teacher-forced run.
- **Pass:** the top layer accounts for `≥ 40%` of `KLD(low-bit ‖ FP16)`, and repairing it (plus the margin gate) cuts end-to-end KLD by `≥ 5×` on the hard half of the 64 prompts. Ambiguous-token rate logged, overhead `≤ 2%` tokens recomputed.
- **Kill:** no layer holds `≥ 40%` (the error is diffuse; one-layer repair is the wrong shape), or the margin gate fires on `> 30%` of tokens.

---

### W4-08 — CRT-GMD
**Hook.** Integer answers drift by orders of magnitude (`n_10`) because the model emits a long base-10 digit string. Emit short residues modulo a redundant prime set, reconstruct by CRT, and erasure-decode the single weakest residue. Sequential suffixes on one KV cache. One expert union, amortized.

**Math.** Primes `101, 103, 107, 109, 113, 127, 131, 137` (product `4.34×10^18`, covers unsigned answers through `10^18`) plus redundant `139`. Nine short answers `r_i = x mod p_i`.

CRT on any 8 whose product exceeds the answer bound. Consistency: `x̂ mod 139 ?= r_139`. On mismatch, GMD: drop the residue with the smallest top-1 logit margin and re-CRT on the remaining 8. A second mismatch after every single drop means **detected, not corrected**: refuse the integer, do not guess.

One prefill of the problem. Nine suffixes, cache reused. CPU CRT is integer arithmetic, microseconds, off the GPU pipe.

`n_10` here means: gold and prediction positive and `|log10(pred) - log10(gold)| ≥ 1`, or any integer exact-match miss. Report both.

**Cost.** Extra decode length `≈ 9 × ~4` tokens versus one integer. Prefill paid once. Expert traffic `≈ 1×` a slightly longer single decode, not `9×`, as long as the implementation is one sequence. A parallel 9-way batch is a kill of the implementation (it recreates the 79-expert law). `sm_120` and `sm_121` pay the extra tokens in proportion to their decode tok/s. No VRAM growth beyond the longer KV of those suffixes (`~2K` tokens of KV, `< 200 MB` FP16).

**30-min kill.** 30 integer problems with known answers, single-stream.
- **Pass:** `≥ 50%` of baseline `n_10` errors become exact, new errors introduced on previously-correct items `≤ 5%` (at most one of the 30), and zero cases where a double mismatch still emits a number.
- **Kill:** exact-match rate `≤` baseline, or the model’s residue accuracy is `< 70%` per prime (CRT has no signal), or measured unique experts during the nine suffixes exceed `2×` the single-answer run (sequential amortization failed).

---

## 4. Decode past tANS and past the two walls

### W4-09 — BROYDEN-SKIP
**Hook.** On low-entropy decode (JSON, boilerplate, repeated agent steps) the hidden step is small and the expert set is sticky. Replace that layer with the last secant. Zero weight reads on a skip. A router change or a large step forces a full fire. This is the 273 GB/s attack: bytes not fetched.

**Math.** Last full fire at this layer stores `x_f, y_f, Δx, Δy` and the expert-id set `C_f`. For token `t`:

`δx = x_t - x_f`

Skip iff `TopK(z_t) = C_f` and `‖δx‖_2 ≤ θ ‖x_t‖_2`.

Prediction (rank-1 secant, frozen until the next fire):

`ỹ = y_f + Δy · (Δx · δx) / (Δx · Δx)`

`θ ∈ {0.01, 0.02, 0.05}`. A skip does not refresh `(Δx, Δy)`. Next fire does: `Δx = x_new - x_f`, `Δy = y_new - y_f`, then `x_f, y_f ←` the new point.

State per layer: two `d`-vectors plus one expert set. At `d=2048`, FP16: `8 KB/layer`, `L=48` `→` **`384 KB`**.

If a fraction `σ` of layer-applications skip, and skipped layers are a fraction `f` of token bytes (`f ≈ 0.85` if attention KV still updates), byte ratio `≈ 1 - f σ`. **`σ = 0.30` `→` `≈ 0.75` bytes `→` `1.34×` tok/s** on a BW-bound Spark, i.e. `66 → ~88` tok/s before kernel overhead. `sm_120` gains less if already compute-bound inside a fired layer; skips still remove whole layers.

**30-min kill.** Hook one forward, log `(x, y, TopK)` for every layer on 200 JSON tokens and 200 prose tokens. Simulate the skip offline. Do not write the kernel in this window.
- **Pass:** a `θ` exists with skip rate `≥ 0.30` on JSON, mean `‖y - ỹ‖/‖y‖ ≤ 10^{-2}`, max `≤ 5×10^{-2}`, and prose is allowed a lower skip rate (`≥ 0.10`) at the same error. Predicted byte cut `≥ 20%`.
- **Kill:** no `θ` clears the error at skip rate `≥ 0.15`, or skips occur with expert-set mismatches (gate bug), or error is concentrated in the two layers before the lm_head (then a skip there is an `n_10` machine and is forbidden even if the mean looks fine).

---

### W4-10 — KNEE-PLL
**Hook.** After tANS, decode on `sm_120` sits under a 300 W cap and decode on `sm_121` sits under 273 GB/s. The throughput identity is `tok/s = min( C_core(f_core), BW(f_mem) / bytes_per_token )`. Power is minimized on that knee, not at max clocks. One Newton step on a measured power curve. The tANS kernel is not modified.

**Math.** Dynamic power model `P(f) = A f^3 + P_leak + P_mem(f_mem)`, used only as a local quadratic, not as a datasheet claim. Measure five lock points. Fit `A` and the BW plateau. Knee:

- If achieved HBM `≥ 0.85 · BW_peak` while SM busy `< 40%`, core clock is too high. Drop `f_core` until SM busy `≈ 70%` or tok/s falls `2%`. That point is the joule knee.
- If achieved HBM `< 0.5 · BW_peak` and power is at the cap, the card is compute-capped. Raise the power limit only inside VBIOS short-duration max, or raise `f_core` if the cap allows.
- Independent `f_mem` is attempted only where the driver exposes it. Coupled PLL (expected on Spark LPDDR5X) is a recorded negative, not a silent fallback.

Safety inside the test: restore the original power limit on exit; abort the sweep if temperature `≥ T_slowdown - 5°C`.

**Cost.** VRAM unchanged. Bytes/token unchanged. `sm_120` is where a tok/s gain is possible (core and memory clocks can be locked apart on workstation SKUs; the test checks). Expected tok/s gain is **`1.10×` or it fails**. Joule win can be larger: core power `∝ f^3`, so a `20%` unnecessary core clock is `≈ 0.51×` that component. `sm_121`: expect **no BW increase**; a pass there is joules/token `≤ 0.80×` at iso tok/s. Consumer 12–24 GB cards: same sweep, their BW peak substituted into the knee formula.

**30-min kill.** Existing tANS decode, batch 1, fixed prompt, 60 s per lock, five locks.
- **Pass:** some legal lock is `≥ 1.10×` tok/s vs stock, or (`≥ 0.98×` tok/s and `≤ 0.80×` joules/token). Temperature stayed under the abort line.
- **Kill:** no lock clears that bar, or memory clock is immutable and core-only changes move tok/s by `< 3%`. Report the five-point table either way. A kill here is a physical result, not a kernel bug.

---

## 5. Prefill past 21.7K tok/s

Layer-major already removed the expert re-read. The next wall is one of: attention `O(T^2)`, GEMM utilization (`~79 TFLOP/s` hypothesis), or the 300 W cap. W4-11 attacks attention with a router-indexed candidate set. W4-12 attacks the cap with thermal mass. Each test's first five minutes measures the time split so a win on the wrong wall is scored as a kill.

### W4-11 — RHASH-ATTN
**Hook.** Full attention scores every key. The router already computed a cheap cluster id: the top-1 expert. Restrict scores to that expert's posted list plus a fixed landmark stride. Build the lists during the routing pass layer-major already does. No second MoE, no extra experts.

**Math.** During the routing pass, CSR `posted_ℓ[e] = { t : top1(z_{t,ℓ}) = e }`. Landmark set `Lnd = { t : t ≡ 0 (mod 64) }`.

Query `q` at layer `ℓ` attends only to

`S_ℓ(q) = posted_ℓ[top1(q)] ∪ Lnd`

Mean list length under a uniform router: `T/E`. Landmarks: `T/64`. At `E=256`, `T=32,768`: `|posted| ≈ 128`, `|Lnd| = 512`, `|S| ≈ 640`, versus `32,768` keys, **`~51×` fewer scores** if the top-1 is uniform. Zipf routers make hot lists longer; the test uses the empirical mean `|S|/T`, not the uniform formula.

Attention FLOP ratio `≈ |S|/T`. Wall-clock ratio:

`1 / (f_attn · |S|/T + (1 - f_attn))`

`f_attn` is the measured fraction of layer-major prefill spent in score+value. `|S|/T = 1/50`, `f_attn = 0.5` `→` **`1.92×`** (`21.7K → ~42K`). `f_attn = 0.3` `→` **`1.39×`** (`~30K`). `f_attn = 0.7` and `|S|/T = 1/50` `→` **`~3.1×` (`~67K`)**. The 80K claim needs `f_attn ≥ 0.75` and `|S|/T ≤ 1/40` together. Anything else is an honest miss.

Correctness structure: landmarks every 64 tokens bound the maximum unattended gap. They do not guarantee a needle whose query top-1 differs from the needle's top-1. That case is the kill, not a fallback.

**Cost.** Extra VRAM: the CSR of token ids, `T · 4 B` per layer if stored densely as expert-id plus a sort, or `~T · 8 B` for lists. At `T=128K`, `L=48`: **`~50–100 MB`**. No new weight traffic. `sm_120`: this is where 40K+ can appear, and only if `f_attn` is large. `sm_121`: same FLOP cut, lower ceiling. A 4× attention cut on a bandwidth-bound Spark prefill moves tok/s by `f_attn` only. Consumer long prompts: the candidate set is what makes 100K+ prefill fit a 16 GB card's time budget; KV of the full prompt is still the other problem (W4-13).

**30-min kill.** Instrument one full-attention layer, `T=32K`, 100 needle insertions (one rare sentence at a random offset, question after the haystack).
- **Pass:** needle key lies in `S(q)` for the question's query at that layer on `≥ 99/100` needles; empirical `|S|/T ≤ 1/20`; measured `f_attn` implies wall-clock `≥ 1.5×` (`≥ 32.5K tok/s` on the same box that measured 21.7K).
- **Kill:** needle-in-`S` `< 99/100`, or `|S|/T > 1/10` (no leverage), or `f_attn < 0.25` (attention was not the wall; do not ship a sparse pattern that cannot move 21.7K).

---

### W4-12 — T-SPRINT
**Hook.** A large layer-major chunk is compute-bound, and a 32K prefill at 21.7K tok/s lasts **`~1.5 s`**. Cold-plate thermal mass can absorb a VBIOS short-duration power bump for that window, then the cap returns to 300 W before decode. Decode is bandwidth-bound; extra watts there only make heat.

**Math.** Let `P_cap = 300 W`, `P_burst` = the card's VBIOS default short-duration limit (read it; do not invent it). If the kernel is compute-bound and clocks track the DVFS cube,

`f_burst / f_cap ≈ (P_burst / P_cap)^{1/3}`

`450/300` gives **`1.14×`**. That moves `21.7K → ~25K`, not 80K. The idea is allowed to be this small. It is killed if even the cube-root gain is absent (the wall was not TDP).

Compose with a FLOP cut only as arithmetic, not as a claim: a future `2×` FLOP cut times a `1.14×` sprint is `2.28×` (`~49K`). This entry does not take credit for the FLOP cut.

Duty rule: sprint only while the prefill kernel is on the GPU; restore `P_cap` before the first decode token. Abort if `T ≥ T_slowdown - 5°C`.

**Cost.** VRAM unchanged. Bytes unchanged. `sm_120` at 300 W is the only device where this can move tok/s. `sm_121` is a negative control: LPDDR5X will not get faster because the SoC ate more watts; if Spark tok/s rises by `> 5%` under a raised cap, the "BW wall" story is wrong and must be rewritten. Consumer 300 W-class cards: same protocol. Laptops with a hard skin-temperature limit: do not raise the cap; the kill is automatic.

**30-min kill.** Phase timer around attention vs expert GEMM vs epilogue on one 32K prefill at stock power (the split W4-11 also uses). Then three prefills at `P_burst`, then restore.
- **Pass:** `sm_120` prefill tok/s `≥ 1.10×` stock, temperature under the abort line, decode tok/s after restore within `2%` of stock, and the phase timer shows the expert GEMM or attention at `≥ 60%` of prefill time (compute-bound enough for watts to matter).
- **Kill:** gain `< 1.05×`, or temperature abort, or decode slowed after restore (power limit leaked), or the phase timer shows `> 50%` of time in HBM-idle stalls (then the cube-root model does not apply).

---

## 6. Extreme long context (`1M → 8M`, needle-exact, tiny VRAM)

Raw token ids are the source of truth: `4 B/token`, so `8M` ids `= 32 MB`. KV is a cache, not the document.

### W4-13 — ORBIT-PAGE
**Hook.** During the single ingest prefill, throw KV away. Keep, per layer, per 256-token page, the 256-bit set of experts that fired. At question time, run the **router only** on the question, score pages by popcount overlap, and layer-major-prefill the winning pages from raw ids. Needle-exact when the page is selected, because the tokens are re-read, not approximated.

**Math.** Page `p` covers tokens `[256p, 256p+256)`. Bitmap `B_{ℓ,p} ∈ {0,1}^E`, bit `e` set if any token on that page routed to `e` at layer `ℓ`.

Question: one router pass, no expert GEMV. `Q_ℓ =` bitwise OR of `TopK` expert bits over question tokens at layer `ℓ`.

`score(p) = Σ_ℓ popcount(B_{ℓ,p} ∧ Q_ℓ)`

Take the top `P_pages = 32` pages (`8192` tokens). Layer-major prefill those, from ids, into fresh KV. Answer from that KV only.

Storage: `E=256` `→` `32 B` per page per layer. Pages `= T/256`. Bytes `= T/256 · 32 · L = T · L / 8`. At `L=48`, `T=8×10^6`: **`48 MB`**. Ids: **`32 MB`**. Live KV: `8192 · 96 KiB ≈ 0.75 GB` FP16, or `0.38 GB` FP8. Weights dominate. The haystack does not.

MoE rule: ingest is one stream. Query routing launches no experts. Answer prefill is one layer-major chunk of 8K tokens, union capped by ordinary `K`.

**Cost.** Ingest compute equals one prefill (unavoidable if expert bits are real). Ingest HBM for KV is **zero** if KV is not written. Query cost `≈` router on `~64` tokens plus a `0.4 s` prefill of 8K at 21.7K tok/s. `sm_120`: 1M ingest `≈ 46 s` at 21.7K; 8M ingest `≈ 6 min`, inside a longer job, not inside the 30-min falsification. `sm_121`: ingest slower by the prefill ratio; the bitmap is tiny either way. Consumer 12–24 GB: the weight already fills the card, so this is the only 1M+ path that does not also need a KV quantizer.

**30-min kill.** Ingest `T=1M` synthetic haystack (or 128K if 1M does not finish in 10 min; do not extrapolate recall, only bytes). 100 needles, one rare sentence each, question afterwards. Expert bitmaps only. No lexical index beside them.
- **Pass:** gold page is inside the top 32 on `≥ 99/100` needles; the decoded answer matches the needle string on `≥ 99/100`; auxiliary VRAM measured `≤ 2 GB` including the 8K KV.
- **Kill:** recall `< 95%`. Expert collision (question top-K misses the needle's experts) is the expected failure and it kills the idea. Do not add a token-id occurrence list to save it.

---

### W4-14 — BARRIER-KV
**Hook.** Between exact checkpoints, store only the AR(1) residual of K and V as address events. Attention runs on the reconstruction. A control barrier recomputes a window from raw ids whenever the top-two attention margin is small or the winning key is not a checkpoint. Needle-exactness is the barrier's job. The event store is only a fast path.

**Math.** Per channel, `k̂_t = α ⊙ k_{t-1}` with `α` fit by one ridge pass on the ingest (closed form, per channel, per layer). Residual `r_t = k_t - k̂_t`. Store an event when `|r_t,i| > θ`: `(token offset within the checkpoint block, head, dim, int8 quantized residual)`. Same for V.

Exact FP8 checkpoint every `S = 2048` tokens.

Reconstruction walks forward from the checkpoint applying `α` and adding stored residuals; missing coords stay on the AR(1) trajectory (error `≤ θ` per step before drift; the barrier does not trust that bound).

Barrier at each query, after approximate attention, top-two pre-softmax logits `m1 > m2`:

- If `m1 - m2 ≥ γ` **and** the argmax key is a checkpoint token, accept.
- Otherwise layer-major recompute of the `S`-token block containing the argmax, plus the neighbor block if the argmax lies within 64 tokens of a block edge. Answer from the exact block. `γ` swept `{0.5, 1, 2}` nats.

VRAM at `T=8×10^6`, this geometry:

- Ids `32 MB`
- FP8 checkpoints: `(T/2048) · 48 KiB ≈ 187 MB`
- Events at rate `ρ` of the `49,152` KV elements/token, 3 bytes each (uint16 index + int8): `ρ · 49,152 · 3 · T` bytes. `ρ = 0.001` `→` **`1.18 GB`**. Total **`~1.4 GB`** plus live recomputed window (`2048–4096` tokens, `< 0.4 GB` FP16).

**Cost.** Approximate attention reads events, not 384 GB. A query that trips the barrier pays one layer-major prefill of `≤ 4096` tokens (`< 0.2 s` at 21.7K on `sm_120`, longer on `sm_121` by the prefill ratio). If `> 30%` of queries trip it, the fast path is decorative and the idea fails its own budget. `sm_120` and `sm_121` store the same bytes; Spark has the RAM and lacks the BW, so a useless event stream that still streams 2 GB through 273 GB/s is worse than ids-plus-recompute (W4-13). Consumer: 1.4 GB auxiliary is the difference between 8M-capable and not, on a 16 GB card that already holds a small quant.

**30-min kill.** Ingest 32K with forced checkpoints and events. 100 needles. Also log confident-wrong: barrier silent **and** argmax key is the wrong block.
- **Pass:** confident-wrong `= 0/100`; recompute tokens/query mean `≤ 4096`; measured `ρ` scales to `≤ 2.0 GB` at 8M (linear extrapolation of bytes only, after recall is shown at 32K).
- **Kill:** any confident-wrong, or the `θ` that hits the VRAM budget produces a confident-wrong, or the barrier fires on `> 30%` of non-needle queries (prose control of 50 prompts). A method that recomputes everything is W4-13 with extra steps; it does not ship under this id.

---

## What would change the next hour

Run minute-0 dim probe (`d, d_e, L, E, K, n_kv`) and the prefill phase split (attention vs expert GEMM vs stall) before any kernel work. Those two measurements kill or promote W4-11 and W4-12 immediately, and they rescale every byte ratio above. W4-06, W4-05, W4-03, and W4-09 are CPU-side or single-layer captures: they can run in parallel on one GPU without a new fused kernel, and each has a numeric kill that does not depend on the others.