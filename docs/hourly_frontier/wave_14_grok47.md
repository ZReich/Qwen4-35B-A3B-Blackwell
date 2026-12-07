Wave 14 is fourteen new mechanisms. Baselines are the live official-FP8 M4C numbers: `1x` `331.63` tok/s on `sm_120` at `<= 300 W`, and `1x` `70.66` tok/s on `sm_121`. Implied peak-equivalent traffic is `1.792e12 / 331.63 = 5.404 GB/tok` and `2.73e11 / 70.66 = 3.864 GB/tok`. The last published decode split (`qmmf ≈ 46.2%`, `fn_gdn_fused ≈ 32%`) is treated as stale until minute 1 remeasures it. Weight footprint `22.11 GiB` at `2.633 bpw` is the same kind of prior-wave figure. No idea below uses an `mxf8f6f4` throughput claim.

## 1. Four universal wildcard moonshots

### W14-U01 · ROYEN-AND

**Plain-English Hook.** When a plan is a conjunction of two preconditions, Royen's Gaussian correlation inequality says the joint success probability is at least the product of the marginals. If that product already clears the bar, the second full forward is wasted work.

**Exact Math / Kernel / Data Structure / Algorithm.** Fit one 4-dimensional Gaussian on the pre-head residual from probes the model already emits. Two preconditions are half-spaces `H_i = {z : a_i·z ≤ b_i}`. Royen (2014): for a centered Gaussian measure and two symmetric convex sets, `μ(A ∩ B) ≥ μ(A)μ(B)`. The operational test uses the fitted orthants `A, B`:

```
p_i = Φ_Σ(H_i),    p_∧ ≥ p_1 p_2
```

Skip the second forward when `p_1 p_2 ≥ τ` and both marginal probes were actually run as cheap logit reads. `τ` is the task's accept threshold (default `0.9`). The inequality direction is checked on a 200-prompt calibration slice before it is allowed to skip anything. State is the `4×4` covariance (`64 B`) plus two 4-vectors. No expert bytes move. `B = 1`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` stays `331.63` tok/s on `sm_120` and `70.66` on `sm_121` on the ordinary path. On conjunction probes that fire, one full forward is not launched. Design point: `≥ 30%` of two-precondition probes skip the second forward, so those turns cost `~0.5×` the probe joules. Extra VRAM `< 1 KiB`. Extra FLOPs are the `4×4` CDF, under `10^4` per decision. Watts unchanged. Cap still `<= 300.00 W` on `sm_120`.

**Honest `<30m` GPU Falsification / Kill Test.** One layer's residual, 200 conjunction prompts, both forwards logged. **PASS:** empirical joint rate `≥ 0.98 · p_1 p_2` on the slice (inequality not violated), skip fires on `≥ 30%` of pairs, and skipped pairs match the two-forward decision on `200/200`. **KILL:** joint rate `< p_1 p_2` on more than `2%` of pairs, skip rate `< 10%`, or any decision mismatch.

### W14-U02 · GROMOV-TRACE

**Plain-English Hook.** Two prompts are the same job when their residual clouds are close as metric spaces, even if no token matches. A verified tool trace can be replayed through a landmark correspondence instead of a second generation.

**Exact Math / Kernel / Data Structure / Algorithm.** From a finished request keep `m = 16` landmarks `L ∈ R^{16×d}` (first, last, and 14 farthest-point samples of layer-`L/2` residuals) and the tool-call tape. For a new prompt with landmarks `L'`, form pairwise distance matrices `D, D' ∈ R^{16×16}` and the correspondence distortion

```
dis(R) = max_{(i,j)∈R} |D_ab − D'_R(a)R(b)|
d_GH ≈ ½ min_R dis(R)
```

`R` is the bottleneck matching of the two 16-point sets (`O(16^3)`). Accept transplant when `d_GH ≤ ε` with `ε = 0.05 · median(D)`. Replay the tape. On mismatch of the verifier's first observation, fall back to ordinary decoding from that step. Signature is `16 · d · 2 B`. At `d = 2048` that is `64 KiB` per stored trace. No MoE traffic on the hit path.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` stays `331.63 / 70.66`. A hit replaces a multi-step agent rollout with a `64 KiB` compare plus the replayed tool I/O. Design point: `≥ 20%` of repeated-schema agent turns hit, and those turns emit `≥ 3×` fewer generated tokens. VRAM is `64 KiB · N_traces` (cap `N_traces = 256`, `16 MiB`). FLOPs negligible beside one expert. Watts unchanged, `<= 300.00 W`.

**Honest `<30m` GPU Falsification / Kill Test.** 40 prompt pairs: 20 paraphrases of the same task, 20 unrelated. **PASS:** paraphrases have median `d_GH ≤ 0.5×` the unrelated median, and on `10` live replays the transplanted first tool call matches a fresh generation on `≥ 8/10`. **KILL:** the two medians overlap within `10%`, or replay accuracy `< 7/10`.

### W14-U03 · GERSHGORIN-SKIP

**Plain-English Hook.** The router logit is a dot product, so each expert sits in a disk whose radius is the off-support mass of that row. If the top disk is disjoint from the rest by more than the op-norm of the unread experts, those experts cannot change the layer output enough to flip the token.

**Exact Math / Kernel / Data Structure / Algorithm.** Router row `r_e`, residual `x` already RMSNormed. Exact top-2 experts are always computed, producing outputs `y_(1), y_(2)`. Offline, store one FP16 op-norm `σ_e ≈ ||W_e||_2` per expert (`E · L · 2 B`; at `E = 256`, `L = 48`, `24 KiB`). The Gershgorin-style disk for an unread expert is the scalar bound `σ_e ||x||_2`. Skip the tail when

```
Σ_{e ∉ top-2} σ_e · ||x||_2  <  ½ ||y_(1) − y_(2)||_2
```

The unread perturbation then cannot cross the Voronoi wall between the top two materialized outputs. This is a deterministic bound, not a calibrated probability. If the inequality fails, load the next expert by `σ_e` descending and retest. Distinct from a top-k fence: the fence spends work on the boundary, while this test deletes the tail only when the disks are disjoint.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Let `a` be the measured `qmmf` time share and `f` the fraction of tokens that skip `6` of `8` experts (`5/8` of expert bytes). Design `a = 0.462`, `f = 0.50`:

```
t' = 1 − a + a · (1 − 0.50 · 5/8) = 1 − 0.462 · 0.3125 = 0.856
```

`1x` design `331.63 / 0.856 = 387` tok/s on `sm_120`, `70.66 / 0.856 = 82.5` tok/s on `sm_121`. Byte cut on the expert term is `1.60 GB/tok` off the `5.404 GB` roof if experts are `70%` of traffic and half the tokens skip. Extra VRAM `24 KiB`. The op-norm table is read once per token (`~0.5 KB`). Watts: same cap, design `<= 280 W` because fewer DRAM rows toggle. **KILL** the watt claim if the skip path raises average power.

**Honest `<30m` GPU Falsification / Kill Test.** 128 decode tokens, one mid layer instrumented, then a 32-token `1x` if the layer passes. **PASS:** skip fires on `≥ 25%` of tokens, greedy token matches the full top-8 path on `128/128`, and layer output rel-err `< 1e-3`. **KILL:** fire rate `< 10%` (bound too loose), any token mismatch, or `1x` `< 340` tok/s on `sm_120` when the fire rate was `≥ 25%` (the skip did not reach the weight load).

### W14-U04 · HAWKES-OGATA

**Plain-English Hook.** A tool schedule is a point process. The model emits the Hawkes intensity once; Ogata's time change turns accepted calls into a unit Poisson process, and a bad schedule fails a KS test before it spends a generation.

**Exact Math / Kernel / Data Structure / Algorithm.** For tool types `k = 1..8`, the compensator is

```
Λ_k(t) = μ_k t + Σ_{t_j < t} Σ_ℓ A_{kℓ} (1 − e^{−β_ℓ (t − t_j)})
```

The model emits `μ ∈ R^8`, `A ∈ R^{8×8}`, `β ∈ R^8` (`80` FP16 values, `160 B`) and a proposed event list `(t_i, k_i)`. Ogata: if the list is a realization of that Hawkes process, the transformed gaps `Λ_{k_i}(t_i) − Λ_{k_i}(t_i−)` are i.i.d. Exp(1). Apply KS against Exp(1) with critical value `1.36 / sqrt(n)` at `α = 0.05`. Accept the tape when KS passes. Otherwise decode normally. No weight traffic on the accept path. `B = 1`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` stays `331.63 / 70.66`. Design point: on schedule-following agent turns, `≥ 25%` of proposed tapes pass KS and skip a regeneration of `≥ 64` tokens. Saved work is that many decode tokens at the live `1x`; the test itself is `O(n · 8^2)` scalar ops. VRAM `160 B` per live schedule. Watts unchanged.

**Honest `<30m` GPU Falsification / Kill Test.** 30 traces: 15 real tool logs from the session, 15 with shuffled timestamps. **PASS:** KS accepts `≥ 12/15` real traces and `≤ 2/15` shuffles, and a replay of an accepted tape matches the log's tool-type sequence. **KILL:** accept rate on shuffles `> 4/15`, or the emitted `A` is the zero matrix on `> 50%` of traces (the model is not actually writing a process).

## 2. Two radical quantization moonshots

Prior-wave scale: `22.11 GiB` at `2.633 bpw`. Linear rescale puts `14 GiB` at `1.67 bpw` and `8 GiB` at `0.95 bpw`. Both designs sit inside `8–14 GiB` and under `2.2 bpw`. EXL3 `1x` baseline for this section is `291.87` tok/s. Functional KL is the objective. Weight MSE is allowed to rise, because a code already within a few tenths of a decibel of the iid Gaussian rate-distortion bound cannot win on MSE at a lower rate.

### W14-Q01 · MAXWELL-BULK

**Plain-English Hook.** A Gaussian block is determined, for quadratic forms, by its norm and a few heavy coordinates. Store those exactly, and regenerate the bulk from the chi law with a fixed seed.

**Exact Math / Kernel / Data Structure / Algorithm.** Block length `n = 64`, outlier count `q = 3`. Stored bits: `64` signs, one `uint8` bulk norm, three `(uint6 index, uint5 magnitude)` pairs. Total `64 + 8 + 3·11 = 105` bits, **`1.6406 bpw`**. Footprint design `22.11 · (1.6406 / 2.633) = 13.78 GiB`.

Reconstruction, seed `Philox(layer, row, block)`:

```
ξ ~ N(0,1)^{64}
ν = dequant(norm)
w_i = σ_i · a_i                         i ∈ S
w_i = σ_i · ν · |ξ_i| / ||ξ_{S^c}||_2   i ∉ S
```

The bulk direction is the folded normal; the stored signs restore the orthant; the norm is the exact `χ_{n−q}` scale. Outlier axes are coordinate axes, so the bulk does not need a rotation. The seed is the block address, not a stored field. No `CB_MCG` table and no rank-256 fold.

Functional claim: for `y = w·x`, with the heavy coordinates exact and `||w_bulk||` exact,

```
E[(y − ŷ)^2] = ||x_{S^c}||^2 · O(ν^2 / (n − q))
```

by concentration of a uniform spherical draw. That is the only error term.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Expert-byte ratio `1.6406 / 2.633 = 0.623`. If routed experts are `70%` of EXL3 decode bytes, `t' = 0.30 + 0.70·0.623 = 0.736`, so `1x` design `291.87 / 0.736 = 397` tok/s on the `sm_120` EXL3 path and `70.66 · (291.87/331.63) / 0.736 = 87` tok/s if Spark scales the same way from its FP8 `1x` (re-baseline on the live EXL3 Spark number in minute 1). VRAM `13.8 GiB` weights versus `22.11`. Dequant is one Philox block plus `64` FMAs, far under the DRAM term. Watts: fewer weight bytes, design `<= 290 W`. Prefill of a regenerated block is the same FLOPs as a dense FP8 GEMM after dequant into on-chip SRAM; do not claim an `mxf8f6f4` rate.

**Honest `<30m` GPU Falsification / Kill Test.** One mid-layer expert, 512 calibration tokens, full-vocab KL against BF16, plus Hard-20 Math. **PASS:** measured bpw `≤ 1.65`, slice KL `≤ 0.0151`, top-1 `≥ 98.15%`, Math `10/10`, pack `≤ 14.0 GiB` on the weight tensor this layer extrapolates to. **KILL:** KL `> 0.0151`, or KL not better than round-to-nearest at the same `105` bits (the chi regeneration is then doing nothing). AIME25 `28/30` is the follow-up bar; eight held-out AIME items in the same half hour must score `≥ 7/8` or the idea does not graduate.

### W14-Q02 · HESSIAN-ATOM

**Plain-English Hook.** Two learned atoms per block, chosen in the diagonal output-Hessian metric, plus 2-bit residuals only on the heavy half of the coordinates. Bits sit on the weights that move the logits.

**Exact Math / Kernel / Data Structure / Algorithm.** Block `n = 32`. Dictionary of `64` atoms per layer, each an `int8` vector of length `32` (`2 KiB` per matrix). Per block: `6`-bit atom id, `4`-bit scale, `2`-bit Lloyd residuals on the `16` coordinates with the largest diagonal Hessian entries, and zero residual bits on the other `16`. Total `6 + 4 + 32 = 42` bits, **`1.3125 bpw`**. Footprint `22.11 · (1.3125 / 2.633) = 11.02 GiB`.

Diagonal Hessian from `32` calibration tokens, no backward graph beyond a single gradient of the teacher-forced NLL:

```
h_j = E_t (∂ℓ_t / ∂w_j)^2
c* = argmin_c (w − a_c)^T H (w − a_c),   H = diag(h)
```

Atom update is the `H`-weighted mean of assigned blocks with ridge `10^{-3}`. Four Lloyd levels on each heavy coordinate use weights `h_j`. Light coordinates take the atom value as-is. This is a block code, not a trellis path cost and not a `128 KiB` non-antipodal LUT.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Byte ratio `1.3125 / 2.633 = 0.499`. With the same `70%` expert-byte assumption, `t' = 0.30 + 0.70·0.499 = 0.649`, `1x` design `291.87 / 0.649 = 450` tok/s on `sm_120` EXL3, Spark scaled design `~99` tok/s prose pending the live EXL3 baseline. VRAM `11.0 GiB` plus `2 KiB` dictionaries per matrix. Dequant is a table lookup plus a `16`-wide residual add. Watts design `<= 280 W` on `sm_120`.

**Honest `<30m` GPU Falsification / Kill Test.** Same slice as W14-Q01, plus an ablation that replaces `H` with the identity. **PASS:** bpw `≤ 1.32`, KL `≤ 0.0151`, top-1 `≥ 98.15%`, Math `10/10`, extrapolated weights `≤ 14.0 GiB`, and identity-metric KL at least `1.25×` worse than `H`-metric KL (otherwise the Hessian is not the mechanism). **KILL:** KL `> 0.0151`, pack `> 14 GiB`, or the identity ablation matches within `5%`. Same AIME proxy: `≥ 7/8` on eight held-out items.

## 3. Two zombie-synergy rescues

### W14-Z01 · KERDP-AXIS

**Plain-English Hook.** The mixed-precision SwiGLU kill showed a long cell axis with product rel-err `0.232` and, separately, `mxf8f6f4` running at `1.000×` the FP8 TFLOPS (`885.46` vs `885.49`). Point that long axis along the kernel of the product derivative so the `0.232` lands in a direction the product cannot see at first order. Do not ask the format for a rate increase.

**Exact Math / Kernel / Data Structure / Algorithm.** `P = silu(g) · u`. The gradient and a kernel vector are

```
∇P = (silu'(g) · u,  silu(g))
v   = (silu(g),  −silu'(g) · u),    ∇P · v = 0
```

Bake, per neuron, the angle of `v` at the calibration-mean activation. Rotate the stored `(g, u)` into `(z_∥, z_⊥)`, quantize `z_∥` at `2` bits and `z_⊥` at `8` bits on ordinary grids, and choose the cell representative that minimizes the second-order remainder

```
(1/2) e^T H_P e,   H_P = [[silu''(g)·u, silu'(g)], [silu'(g), 0]]
```

evaluated inside the cell at quant time. Runtime rotates back and multiplies. Average width on the pair is `(2+8)/2 = 5` bits. `down_proj` stays official FP8. Expert-body byte ratio on the three matrices: `(5+5+8)/24 = 0.75`. The format of the MMA is whatever already hits `1.000×` on this chip (official FP8 after a register expand, or a dense low-bit unpack into that same FP8 MMA). No `kind::mxf8f6f4` throughput is assumed. Distinct from an `SO(2)` level-set split of the signal: the rotation here is chosen so the quantizer's long axis lies in `ker ∇P`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first, quality is the point. Byte ratio `0.75` on expert traffic. If `qmmf` is `46.2%` of decode and scales with bytes, `t' = 0.538 + 0.462·0.75 = 0.885`, `1x` design `331.63 / 0.885 = 375` tok/s on `sm_120` and `70.66 / 0.885 = 79.9` on `sm_121`. That is a small speed move. The design target is product rel-err `≤ 0.04` at `5` bits on `(g, u)`, with `1x ≥ 331` (no regression versus today's FP8 path) once the unpack is overlapped. Extra storage is one `FP16` angle per neuron. Watts `<= 300 W`; the kernel should draw less, not more, because the MMA op count does not increase.

**Honest `<30m` GPU Falsification / Kill Test.** Layer 16, the layer that failed at rel-err `0.232`. **PASS:** product rel-err `≤ 0.04` versus BF16, ablation with the rotation disabled stays `≥ 0.15`, and a 64-token `1x` is `≥ 320` tok/s at `<= 300 W`. **KILL:** rotated rel-err `> 0.04` (second-order remainder still dominates), or the ablation is already `< 0.08` (the axis was not the failure), or any use of `mxf8f6f4` as a speed claim.

### W14-Z02 · DECAY-WALD

**Plain-English Hook.** The Snell-wave verify policy died in a CPU pregate, and `C=64` chunk-WY is the live winner (`21.84 ms`, `2.324×` BF16, HiLo rel-err `1.84e-4`). Replace the host dynamic program with a contraction upper bound on the continuation value, computed from the decay factors `C=64` already holds in registers.

**Exact Math / Kernel / Data Structure / Algorithm.** Let `α_i ∈ (0,1)` be the GDN forget gates of the next chunk, already formed by the passing `C=64` kernel. The continuation value of verifying `J ≤ 4` more draft tokens is bounded by the semigroup contraction

```
V_cont ≤ Σ_{j=1..J} (Π_{i=1..j} α_i) · λ
```

with `λ` the average accepted-token value measured on a 32-token warmup (one FP16). Stop when `V_cont < V_stop`, where `V_stop` is the value of committing now. Cap `J ≤ 4` so the optional-stopping theorem applies to a bounded time. The overshoot token, if the product crosses the threshold mid-chunk, is dropped using the pre-token GDN state the chunk kernel already has. The compare is a device-side prefix product, not a host staging queue. `C=256` Woodbury stays retired (`41.55 ms`, `1.221×`). Distinct from a Gittins index: the test statistic is the decay product of this chunk, not an arm index across experts.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Design accept length `1.25×` the current DFlash commit, with draft overhead `0.15` of a verify: speedup `1.25 / 1.15 = 1.087` on the speculative path. `1x` design `331.63 · 1.087 = 360` tok/s on `sm_120` and `70.66 · 1.087 = 76.8` on `sm_121` if a drafter is on; if the live `331.63` path has no drafter, this idea's `1x` is unchanged and the gain is only on the DFlash configuration. Extra FLOPs are `J ≤ 4` multiplies per chunk. Extra bytes: one FP16 `λ` per layer. Watts unchanged, `<= 300 W`. GDN rel-err budget stays `≤ 1.84e-4`.

**Honest `<30m` GPU Falsification / Kill Test.** 64 speculative tokens, device-side decision only, dump GDN state versus eager verify. **PASS:** bitwise state match on every committed prefix, Hard-20 `≥ 19/20`, commit length `≥ 1.15×` the current drafter, and zero host-side wave staging in the trace. **KILL:** any state mismatch, speedup `< 1.05×`, or the decision leaves the device.

## 4. Two decode moonshots

### W14-D01 · JDELTA-RANK8

**Plain-English Hook.** A decode step's residual move is a small vector. Replace every active expert GEMV `W x` with the previous output plus a rank-8 Jacobian on the delta, and fall back to the exact GEMV only when a stored curvature bound says the remainder can flip the token.

**Exact Math / Kernel / Data Structure / Algorithm.** Per active expert, store factors `A ∈ R^{m×8}`, `B ∈ R^{8×d}` in FP16, the previous output `y`, and one FP16 curvature `λ_max` from an offline power iteration on the expert Hessian at the RMSNorm sphere. Online:

```
δ = x_t − x_{t−1}
ŷ = y_{t−1} + A (B δ)
fallback if  ||δ||^2 · λ_max  >  ε · ||ŷ||
```

`ε = 10^{-3}`. On fallback, run the live official-FP8 GEMV and refresh `y`. Factors for `E` experts are resident; only the active `k` are read. Example arithmetic (replaced in minute 1 by measured shapes): `d = 2048`, `m = 768`, `k = 8`, `L = 48` gives active factor traffic `k · L · 2 · 8 · (d+m) = 17.3 MB/tok` versus an expert-byte term of several GB. Distinct from an exact `W δ` update, which still reads `W`, and from a quant-error lens: `W` is not read on the hit path at all.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Two roofs, because the stale `46.2%` share and the byte roof disagree.

Time-share, if `qmmf` is `46.2%` and falls to the factor ratio `17 MB / 3.78 GB ≈ 0.45%` of that share:

```
t' = 1 − 0.462 · (1 − 0.0045) = 0.540
1x = 331.63 / 0.540 = 614 tok/s     (sm_120)
1x = 70.66 / 0.540 = 131 tok/s      (sm_121 prose)
```

Byte-roof, if experts are `70%` of `3.864 GB` on Spark and the rest is unchanged: new traffic `1.176 GB/tok`, roof `273 / 1.176 = 232` tok/s, which is the only model in which code `226` falls. Extra VRAM for all-expert factors, same example shapes and `E = 256`: `~0.55 GiB`. FLOPs on the hit path `~2 · k · L · 8 · (d+m) ≈ 1.7·10^7`, under `20 µs` even at a modest `1 TFLOP/s`. Joules: `300 / 614 = 0.49 mJ/tok` versus `300 / 331.63 = 0.90 mJ/tok`. Watts design `<= 300 W`; fallback traffic must not push the average over.

**Honest `<30m` GPU Falsification / Kill Test.** Minute 1: `dram__bytes` share of `qmmf`, median `||δ||/||x||`, and fallback rate on 128 tokens. **PASS:** `1x ≥ 606.8` tok/s on `sm_120` at average `<= 300.00 W`, Spark prose `1x ≥ 91`, Hard-20 `≥ 19/20`, fallback `≤ 5%` of tokens, greedy match versus the exact expert path `≥ 99%` on 256 tokens. Spark code `≥ 226` is a **PASS** only if the byte-roof condition is the one minute 1 measured (expert bytes `≥ 65%` of DRAM). **KILL:** fallback `> 8%`, median `||δ||/||x|| > 0.08`, `qmmf` byte share `< 40%` (614 is then impossible), or measured `1x < 500` on `sm_120`.

### W14-D02 · KACCUM-GEMV

**Plain-English Hook.** The dense maps (GDN projections and `lm_head`) still move after experts are gone. Read each of those tiles once and accumulate four residuals in registers: the true residual and three constant-velocity guesses. Commit every guess the curvature bound accepts.

**Exact Math / Kernel / Data Structure / Algorithm.** For a dense weight `W` and residuals `x, x+δ, x+2δ, x+3δ` with `δ = x_t − x_{t−1}`:

```
Y = X_K W,    X_K ∈ R^{4×d}
```

one load of `W`, four register accumulators. A guess commits only if `||j δ||^2 λ_max(W) < ε ||y||` for step `j`, with the same `ε = 10^{-3}`, and the GDN state is advanced exactly for committed steps only. This is exact GEMV for each committed residual, not a low-rank replacement of `W`. Register budget is four output tiles; if occupancy drops, the kernel splits the `N` tile so each accumulator stays in registers. Distinct from filling MMA rows the hardware already rounded up to a tile: those wasted rows do not cut weight bytes when the GEMV is already full-width. Here one load produces up to four committed tokens.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Let `ω` be the dense-map time share (the old `32% + lm_head`, remeasured), `α` the per-step commit rate, `K = 4`, draft overhead `c = 0.08` per extra accumulator. Expected commits per load `E = (1−α^K)/(1−α)`. Portion speedup `s = E / (1+(K−1)c)`. Overall

```
t' = (1 − ω) + ω / s
```

Design `ω = 0.40`, `α = 0.92`: `E = 3.545`, `s = 2.86`, `t' = 0.60 + 0.40/2.86 = 0.740`, `1x` design `331.63 / 0.740 = 448` tok/s on `sm_120` and `70.66 / 0.740 = 95.5` on `sm_121`. That clears Spark prose `91` and does **not** alone clear `606.8` or code `226`. Stacked with W14-D01, if expert time is additionally removed to `1%`, `t' ≈ 0.01 + 0.32/2.86 + 0.22 = 0.342` using the stale split, `1x` `331.63 / 0.342 = 970` and Spark `207`, still short of `226` unless `α ≥ 0.97` (`E = 3.82`, dense portion `s = 3.08`, Spark stack `≈ 240`). Extra VRAM: one `λ_max` per dense matrix, `< 1 MiB`. Watts `<= 300 W` only if occupancy holds; four accumulators can spill and raise energy per token.

**Honest `<30m` GPU Falsification / Kill Test.** One dense projection, `K = 4`, 128 tokens, occupancy and `dram__bytes` logged. **PASS:** `α ≥ 0.90`, achieved DRAM GB/s stays `≥ 85%` of the `K = 1` kernel, committed outputs match exact GEMV bit-for-bit, and standalone `1x ≥ 420` tok/s on `sm_120` at `<= 300 W` with Spark prose `≥ 91`. **KILL:** `α < 0.75`, DRAM GB/s falls by more than the byte saving, any committed mismatch, or register spill traffic exceeds `10%` of the weight read. Code `226` is not claimed unless the stack test with W14-D01 is the one that was actually run.

## 5. Two prefill moonshots

Official FP8 prefill is `13,437` tok/s at `16k` on `sm_120` (`12,193` at `131k`) and `4,445` on `sm_121`. The `30.8K` public figure is a `600 W` workstation number. Hitting `30,800` at `<= 300 W` is `300/30800 = 9.7 µJ/tok` versus today's `300/13437 = 22.3 µJ/tok`, a `2.29×` joule cut, and about `2×` better joules than that `600 W` system. `C=64` WY stays the GDN solver. `mxf8f6f4` stays a `1.000×` MMA rate.

### W14-P01 · GOHBERG-GEN

**Plain-English Hook.** A weight matrix with a short Stein displacement is a handful of generators, and a matvec is a handful of FFTs. Fit rank-4 generators offline; if the fit is tight, expert prefill FLOPs collapse without leaving official FP8.

**Exact Math / Kernel / Data Structure / Algorithm.** For the shift `Z`, the Stein displacement `∇(W) = W − Z W Z^T` is approximated at rank `r = 4` by generators `G, H ∈ R^{n×4}`. The Toeplitz-like reconstruct `T(G, H)` satisfies a Gohberg-Semencul matvec in `O(r n log n)` via FFTs of the generators. Offline fit minimizes `||W − T(G,H)||_F` by alternating least squares, 200 steps, one expert. Stored object is `(G, H)` in official FP8, `2 · n · 4` bytes, applied as FFT-multiply-iFFT. This is displacement rank, not a circulant (`r = 1` scalar polynomial in `Z`) and not a prompt-side convolution. `C=64` WY is untouched.

Worked example `n = 2048`, `r = 4`: matvec FLOPs `≈ 8 n log2 n = 1.8·10^5` versus dense `n^2 = 4.2·10^6`, ratio `0.043`. Generator bytes `16 KiB` versus a `4 MiB` FP8 square.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` decode first: if generators replace expert storage, expert bytes drop by the same ratio and the EXL3/FP8 `1x` design rises; if they are a prefill-only shadow, `1x` stays `331.63 / 70.66`. Prefill, conditional on the fit: expert FLOP fraction `φ` (minute 1) becomes `0.043 φ`.

```
t' = 1 − φ · (1 − 0.043)
```

At `φ = 0.75`, `t' = 0.282`, `PF16k` design `13,437 / 0.282 = 47,600` tok/s on `sm_120` and `4,445 / 0.282 = 15,800` on `sm_121`. Joules `300 / 47600 = 6.3 µJ/tok`. That clears `30.8K` and `6,840` only when `φ ≥ 0.62` and rel-F is small. VRAM falls for every expert that converts. Watts: FFT binds math units, so the cap can still saturate; **PASS** requires measured average `<= 300.00 W`.

**Honest `<30m` GPU Falsification / Kill Test.** Minute 1 is the fit, before any full prefill. **KILL** immediately if `||W−T||_F / ||W||_F > 0.03` on one expert, or if measured `φ < 0.55`. **PASS:** rel-F `≤ 0.02`, a 2K-token chunk logit rel-err `≤ 1e-3` versus official FP8, `PF16k ≥ 30,800` on `sm_120` at `<= 300 W`, and Spark `PF16k ≥ 6,840`. If rel-F passes but `φ` only supports `PF < 30,800`, that is a **KILL** against this wave's bar, not a partial accept.

### W14-P02 · SRHT-HEAD

**Plain-English Hook.** Keep the top 64 right-singular directions of each expert exact, in official FP8, and contract the orthogonal complement with a seeded subsampled randomized Hadamard transform. The MMA never changes kind; it just gets fewer columns.

**Exact Math / Kernel / Data Structure / Algorithm.** Offline, per expert input axis of width `n`: top-`64` right singular vectors `V` and the exact head `W V`. On the complement projector `I − V V^T`, apply a seeded Hadamard, subsample with density `ρ = 1/8`, and store the contracted official-FP8 matrix. Column count

```
n' = 64 + ρ (n − 64)
```

Example `n = 2048`: `n' = 64 + 256 = 320`, fraction `0.156`. In-register butterflies, no HBM for the Hadamard. Error split:

```
||XW − X W'||_F / ||XW||_F  ≤  σ_{65}(W)/σ_1(W)  +  ε_JL
ε_JL ≤ sqrt( 4 log(2m / δ) / (ρ n) )
```

Distinct from a pivoted-Cholesky prefill fold and from a learned signed collision map: the transform is an untrained Ailon-Chazelle SRHT, and the head is the exact singular subspace, not a sparse mask. `C=64` WY is untouched. No `mxf8f6f4`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Expert bytes and expert FLOPs both scale by `n'/n = 0.156` in the example. Decode time-share at `qmmf = 46.2%`: `t' = 0.538 + 0.462·0.156 = 0.610`, `1x` design `331.63 / 0.610 = 544` tok/s on `sm_120` (under `606` unless `qmmf` share is larger) and `70.66 / 0.610 = 116` tok/s on `sm_121` (clears prose `91`, misses code `226`). Prefill at expert time fraction `φ`:

```
t' = 1 − φ(1 − 0.156)
```

`φ = 0.70` gives `t' = 0.409`, `PF16k` design `13,437 / 0.409 = 32,850` tok/s on `sm_120` and `4,445 / 0.409 = 10,870` on `sm_121`. Joules at `300 W`: `9.1 µJ/tok`. VRAM of converted experts scales by `0.156`. The singular head is the part that protects KL.

**Honest `<30m` GPU Falsification / Kill Test.** Minute 1: one expert, `σ_65/σ_1`, and a 512-token KL. **KILL** if `σ_65/σ_1 > 0.1` or slice KL `> 0.02` or `φ < 0.60`. **PASS:** KL `≤ 0.015` versus official FP8 on that chunk, `PF16k ≥ 30,800` at `<= 300.00 W` on `sm_120`, Spark `PF ≥ 6,840`, and `1x` decode `≥ 331` (no regression). If prefill clears and `1x` lands between `331` and `606`, report that split; do not borrow W14-D01's decode number.

## 6. Two extreme long-context moonshots

### W14-L01 · COOK-PROMOTE

**Plain-English Hook.** The `mask=1 + sealkv3` pack is one Hard-20 miss away from `19/20` and has almost no VRAM left at `4×262K` (`23.63–23.955 GiB`). Promote only the keys with the highest Cook's distance, and pay for them by demoting an equal number of low-influence bytes so the pack stays `≤ 24.00 GiB`.

**Exact Math / Kernel / Data Structure / Algorithm.** At ingest, one randomized rangefinder (`q = 32`, two subspace iterations) yields a thin basis `U` for the key matrix of each QSA head. Leverage and Cook's distance of token `i`:

```
h_ii = ||U_{i,:}||^2
D_i  = (h_ii / (1 − h_ii)) · ||r_i||^2
```

`r_i` is the residual of predicting that token's value from the other keys in the block (a `32`-wide least squares, reused from the rangefinder). Promote the top of `D_i` from the sealkv3 code to FP8. Demote the bottom of `D_i` by one bit. Net byte constraint, pessimistic headroom `24.00 − 23.955 = 0.045 GiB`:

```
Σ_promoted (8 − b_i)/8  −  Σ_demoted (b_j − b_j')/8   ≤  40 MiB
```

across all four `262K` streams. That is about `0.36%` of elements if the live KV is ~`4`-bit, concentrated on one retrieval head rather than spread across the model. Distinct from graph effective-resistance sparsification and from a RoPE-band bit assignment: the score is Cook's influence of a token on the value regression, and the byte net is forced to zero within `40 MiB`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Short-prompt `1x` does not touch the pack: `331.63 / 70.66` unchanged, EXL3 `1x` `291.87` unchanged. Long-context decode at `4×262K` stays inside the measured `23.63–23.955` envelope plus at most `40 MiB`, so `≤ 24.00 GiB`. Rangefinder is ingest-only, `2 · q` GEMVs over the keys of one head. Watts: the `1M` needle already averaged `250.2 W`; this does not add a kernel to the decode hot path. Design quality: Hard-20 `19/20` with Math `10/10` and Code `5/5`, KL still `≤ 0.0151`, `255K` needle still exact.

**Honest `<30m` GPU Falsification / Kill Test.** Build `D_i` on a `32K` prefix, promote within the `40 MiB` net, run Hard-20 and the `255K` needle. **PASS:** Hard-20 `≥ 19/20`, needle exact, resident `4×262K ≤ 24.00 GiB`, `1x` C1 `≥ 280` tok/s on the EXL3 path, KL `≤ 0.0151`. **KILL:** still `18/20`, or a random promotion of the same byte count also reaches `19/20` (then leverage is not the mechanism), or the pack exceeds `24.00 GiB`.

### W14-L02 · CAP-VP

**Plain-English Hook.** On normalized post-RoPE keys, the winning key is the angular nearest neighbor. A vantage-point tree prunes spherical caps by the triangle inequality, so an `8M` needle is an exact branch-and-bound search rather than a scan or a hash.

**Exact Math / Kernel / Data Structure / Algorithm.** Store int8 keys on the sphere, `d` dims, plus the token id. Distance `d∠(u,v) = arccos(⟨u,v⟩)`, which obeys the triangle inequality. A vantage point `p` with radius `τ` prunes a child ball of angular radius `r` around center `c` when

```
d∠(q, c) − r  >  d∠(q, k*)
```

for the incumbent best key `k*`. Softmax mass, not just argmax: also prune when the upper bound on the dot is below `logit(k*) − ln(1/ε − 1)`, with `ε = 10^{-4}` of attention mass. Visit survivors and add their exact values. Leaf size `64` keys. Distinct from cross-polytope LSH and from Hilbert-order axis-aligned boxes: the prune is the spherical triangle inequality, which cuts caps that an ambient AABB still has to open.

Byte sketch at `N = 8·10^6`, `H = 8`, `d = 128`, int8 keys and 4-bit values: keys `8e6·8·128 = 7.63 GiB`, values `3.81 GiB`, ids `32 MiB`, tree nodes about `1.2×` keys. Total about `13 GiB` plus weights. A `14 GiB` weight pack plus this index fits `sm_120` `96 GiB` and Spark `128 GiB`. It does not fit a `24 GiB` card next to `13 GiB` of weights; that card keeps W14-L01.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first, short prompt: the tree is off, so `1x` stays `331.63 / 70.66`. At `8M`, a scan of `7.63 GiB` is `4.3 ms` on `sm_120` and `28 ms` on Spark per head-layer. Design visit fraction `≤ 1%`: `0.043 ms` and `0.28 ms` per head-layer. With `12` QSA layers and `2` active heads, Spark decode overhead `≈ 6.7 ms`, which still allows `~100` tok/s beside a `70` tok/s baseline only if visits stay nearer `0.3%`. The quality claim is exact needle identity at `8M`, not a tok/s record. Watts: search reads a small fraction of the index; design `<= 300 W` on `sm_120`.

**Honest `<30m` GPU Falsification / Kill Test.** Build the tree on a `1M` synthetic haystack first (the `8M` build only if `1M` passes). Plant `8` rare-token needles. **PASS:** `8/8` needles return the exact token id and span, visit fraction `≤ 1%` of nodes, and a control query whose best key sits in a pruned cap is shown to be impossible by the logged bound (one forced audit). **KILL:** any needle miss, visit fraction `> 5%`, or the bound audit finds a pruned node that could have beaten the incumbent. `8M` is in scope only after the `1M` pass; if the `1M` tree already visits `> 5%`, do not start the `8M` build.

## Adversarial review
**Request:** Wave 14, fourteen novel moonshots with equations, byte budgets, and `<30m` kill tests, aimed at the FP8 prefill gap, MQ3C `≤ 2.2 bpw`, and `1x` decode.

**Verdict:** COMMENT

### Spec coverage
- [x] 4 universal, 2 quant, 2 zombie, 2 decode, 2 prefill, 2 long-context — 14, prefixes `W14-`.
- [x] Each entry has hook, math, `1x`-first budget, and a numeric PASS/KILL bar.
- [x] No solo replay of `mxf8f6f4` rate, `C=256` Woodbury, `CB_MCG` rank-256, or the listed kills.
- [ ] Independent clearance of Spark code `226` and `sm_120` `606.8` by every decode idea — only W14-D01's byte-roof arithmetic reaches code `226`; the time-share arithmetic reaches `614` and Spark prose `131`.

### Findings
- `W14-D01` / `W14-D02` — the `46.2%` `qmmf` split is from an older profile. Both PASS bars require a fresh `dram__bytes` measurement, and D02 does not by itself clear `606.8` or code `226`.
- `W14-P01` — rank-4 displacement on real expert weights is the most likely minute-1 kill (`rel-F > 0.03`). That is intended.
- `W14-Q01` / `W14-Q02` — `13.8 GiB` and `11.0 GiB` assume the prior-wave `22.11 GiB` at `2.633 bpw` still scales. The kill prints measured GiB.

### Edge cases checked
- Pessimistic `4×262K` headroom `46 MiB` — W14-L01's net is capped at `40 MiB`.
- `mxf8f6f4 = 1.000×` TFLOPS — used only as the error axis being rotated, not as a rate.
- `C=64` WY `2.324×` / `1.404×` — left in place; W14-Z02 only reads its `α` product.
- Bandwidth roofs versus time-share roofs — both written where they disagree.

### Verification run
- No GPU and no source edits this turn. All tok/s, GiB, and bpw figures are design arithmetic from the brief, not new measurements.

### Residual risk
- WATCH: D01's `614` tok/s disappears if `qmmf` is under `40%` of DRAM bytes or the rank-8 fallback exceeds `8%`.
- WATCH: both quant ideas can lose KL at `1.3–1.6 bpw` even when the bit packing is right; the identity-metric and round-to-nearest ablations are the tells.
- WATCH: Gohberg and SRHT both assume expert GEMM is the prefill majority. If minute 1 shows `φ < 0.55`, neither can reach `30.8K`, and the kill says so.