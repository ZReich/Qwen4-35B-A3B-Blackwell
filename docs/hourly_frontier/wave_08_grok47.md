Wave 8 is fourteen new `W8-` ideas. Single-stream `1x` is stated first on every projection. None of these is a solo rerun of a killed flag, and none reuses an excluded title.

## 1. Universal wildcard moonshots

`B=1` on every idea. No extra expert is loaded. The same weights serve any decoder-only model.

### W8-U01 · TW-BAG

**Hook.** When a prompt’s constraints form a factor graph of treewidth at most 4, exact sum-product on the CPU solves every mechanical bag. The model is called only inside bags whose factor is a natural-language predicate.

**Math.** Moralize the declared factors, triangulate with min-fill, and reject the graph unless treewidth is at most 4. Separator state has at most `4^4 = 256` assignments. Message update is

```text
m_{i→j}(x_j) = Σ_{x_i} ψ_{ij}(x_i, x_j) · Π_{k≠j} m_{k→i}(x_i)
```

Tree sum-product is exact. A semantic bag is one forward whose prefix is the incoming separator assignment already chosen by the messages. GPU traffic is one ordinary `B=1` forward per semantic bag and zero extra MoE bytes.

**Gain and budget.** On scheduling, unit, and small-logic prompts, expected forward-token count is `0.35×` baseline, so `1x` wall time falls by about `2×` on those prompts. `sm_120` stays under the `300.00 W` cap because the GPU is idle during the CPU messages. `sm_121` moves the same messages to the ARM side and leaves the `273 GB/s` UMA path for semantic bags only. Scratch is `≤ 256` floats per separator.

**Kill test (`<30 min`).** Thirty constraint problems. PASS if at least `20/30` have treewidth `≤ 4`, bag inference matches brute force on every accepted graph, forward tokens are `≤ 40%` of baseline, and solved-count is at least baseline. KILL if fewer than `10/30` have treewidth `≤ 4`, or solved-count drops by `2` or more.

### W8-U02 · BENNETT-DROP

**Hook.** After a scratch span, the model is asked to copy the answer and uncompute the scratch, Bennett-style. If the residual actually returns to the span-start state, that span’s KV pages are discarded.

**Math.** Mark span start `s` and the first token after the uncompute attempt `u`. Keep the span only when

```text
cos(h_s, h_u) < 0.98
```

If `cos(h_s, h_u) ≥ 0.98` and the answer token is unchanged, free the KV pages with positions in `[s, u)`. Both residuals already exist. Cost is one dot product. No second network and no extra expert traffic.

**Gain and budget.** Expected KV retention on agent traces is `0.75×` when at least `40%` of scratch spans uncompute, which is about `−6 GiB` at a `128k` agent window on the current FP8 KV layout. `1x` decode is unchanged on the kept path and slightly faster once KV bandwidth matters (`+3%` to `+8%` at long context). Watts do not rise. `sm_121` gets the same logical drop in UMA occupancy.

**Kill test (`<30 min`).** Twenty traces with an explicit uncompute instruction. PASS if at least `40%` of marked spans hit cosine `≥ 0.98`, the answer token is identical on every trace, and dropped bytes are at least `25%` of scratch KV. KILL if the cosine bar is hit on under `10%` of spans, or any answer token changes.

### W8-U03 · LEVIN-BIT

**Hook.** A CPU dovetailer runs every program whose length plus log runtime is within the current Levin bound. Bits shared by every survivor are committed with zero GPU work. The model spends a forward only on a bit where the survivor set still splits.

**Math.** At bound `L`, the survivor set is

```text
S_L = { p : |p| + log2(steps(p)) ≤ L  and  p passes every test so far }
```

If every `p ∈ S_L` agrees on the next bit, append that bit and do not call the model. If they disagree, mask `lm_head` to the split (usually 2 symbols), take one `B=1` token, and raise `L` only when `S_L` is empty. Tests are the prompt’s executable checks. The interpreter is a few hundred lines and never loads a weight.

**Gain and budget.** Expected `1x` model tokens on short-program tasks: `≤ 0.40×` baseline. A 40-token solution with 60% forced bits costs about 16 forwards. `sm_120` joules per accepted program fall in proportion. `sm_121` is the same control plane on the CPU, with the GPU woken only for split bits. No MoE bandwidth is added.

**Kill test (`<30 min`).** Twenty small tested-code tasks. PASS if median model tokens are `≤ 40%` of baseline, forced-bit fraction is `≥ 20%`, and `pass@1` is at least baseline. KILL if forced-bit fraction is `< 20%`, or `pass@1` drops.

### W8-U04 · SQRT-SEP

**Hook.** The model names an interface of size at most `2√n` between two sides of a multi-file or multi-lemma task. A CPU checker proves every declared dependency edge either crosses that interface or lies inside one side. Each side is then solved with only the interface as its prefix.

**Math.** Objects are the `n` symbols the prompt actually names. The proposed separator `C` is accepted when

```text
|C| ≤ 2√n
and every edge (a,b) has a∈C or b∈C or side(a)=side(b)
```

Snapshot KV once at the interface prefix. Solve side A. Restore the snapshot. Solve side B. The snapshot is `O(√n)` tokens, not a second copy of the weights. Restore is a pointer swap back to that prefix, so MoE bytes scale with the side, not with the union of both sides.

**Gain and budget.** On a 100-symbol task the interface is at most 20 symbols. Expected context per side is `≤ 0.40×` the full prompt, so `1x` prefill of the two sides is about `0.8×` one full prefill and the two answers are produced in one stream. Power stays inside `300.00 W` and inside the GB10 envelope. Extra memory is one short prefix snapshot.

**Kill test (`<30 min`).** Fifteen multi-function tasks with a declared dependency list. PASS if the checker accepts a separator on at least `10/15`, each side’s context is `≤ 40%` of the full prompt, and tests pass at at least the baseline rate. KILL if the checker rejects more than half of the proposals.

## 2. Aggressive quantization and ultra-small sizing

Router, embeddings, and `lm_head` stay FP8. They are about `2%` of parameters. Dense and GDN maps stay on the certified `EXL3-3090-v1` path unless a layer beats that layer’s KL. Only experts move to the new code.

### W8-Q01 · ROW-RICE

**Hook.** Expert rows are reordered so each row is a scalar multiple of the previous row plus a peaky residual. The residual is Rice-coded. The stored object is a permutation, a per-row gain, and a short integer code.

**Math.** Greedy row order `π`: start at the max-norm row, then append the unused row of maximum absolute cosine. For `i > 0`,

```text
ρ_i = round_4bit( ⟨w_{π(i)}, w_{π(i-1)}⟩ / ||w_{π(i-1)}||² )
d_i = w_{π(i)} − ρ_i w_{π(i-1)}
```

Rice-encode `d_i` at parameter `m = 2` after a per-tensor scale. The first row is an FP8 anchor. Inverse `π` is a gather on the GEMM output, `uint16` per row, amortized under `0.02 bpw`. Design rate is `1.55–1.80 bpw` on experts when median `|ρ| ≥ 0.55`.

Mixed budget at expert rate `1.60`:

```text
0.90·1.60 + 0.08·2.633 + 0.02·8 = 1.90 bpw
35e9 · 1.90 / 8 = 7.7 GiB
```

**Gain and budget.** Target is `≤ 8.0 GiB` weights, `1x` decode at least the current `EXL3` `300.8–310.4` code tok/s on `sm_120` (fewer weight bytes, plus the gather), and `1x ≥ 120` tok/s on `sm_121` once `M4C` is on that packing. Top-1 target is `≥ 98.4%` with `KL ≤ 0.018`. AIME25 / GPQA-D / LCB v6 retention target is `≥ 99.0%` of the BF16 subset score. Dequant is a prefix sum of Rice residuals inside the warp that already owns the row. No codebook table.

**Kill test (`<30 min`).** On three real expert tensors, measure median `|ρ|` after the greedy order, then reconstruct one layer. PASS if median `|ρ| ≥ 0.55`, layer top-1 is `≥ 98.3%`, and the Rice rate is `≤ 1.80 bpw`. KILL if median `|ρ| < 0.45`. The code is then a permutation of a flat residual and cannot beat `EXL3`.

### W8-Q02 · MOMENT-SEED

**Hook.** Each block of 32 weights stores its mean and energy exactly, plus signs, plus a seed. Reconstruction is a seeded pattern that is forced to those two moments, so the quantizer has zero mean bias and zero energy bias.

**Math.** Per block, `72` bits = `2.25 bpw`:

```text
scale s:     E4M3, 8 bits
mean μ:      E4M3, 8 bits
energy e2:   8 bits
signs:       32 bits
seed:        16 bits
```

Draw `u_i` from PCG(seed). Map the top 4 bits through a 16-entry half-normal table, apply the sign, center the block, then rescale so its second moment equals `e2` and its mean equals `μ`. Offline, the packer tries `256` seeds and keeps the one with the lowest diagonal-Hessian proxy `Σ_j h_j (ŵ_j − w_j)²`.

Expert rate `2.25` gives a mixed average

```text
0.90·2.25 + 0.08·2.633 + 0.02·8 = 2.40 bpw → 9.8 GiB
```

**Gain and budget.** `1x` on `sm_120` is expected `320–360` tok/s if the kernel stays DRAM-bound at the current `~900 GB/s` achieved, because `2.25/2.633 = 0.855` of today’s `EXL3` expert bytes. `1x` on `sm_121` is expected `115–140` tok/s on the same packing. Quality target: top-1 `≥ 98.5%`, `KL ≤ 0.015`, and subset retention `≥ 99.2%` of BF16 on AIME25 / GPQA-D / LCB v6, ahead of `98.15%` top-1 and of the `99.6%` GSQ-RCO benchmark retention, at a lower rate than `3.25 bpw`. The logit-sensitive `2%` of tensors never enter the `2.25 bpw` code. Block decode is 32 multiplies and one seed expand per warp.

**Kill test (`<30 min`).** Five expert layers, best-of-256 seeds, diagonal Hessian from 128 calibration tokens. PASS if every layer’s proxy KL is `≤` that layer’s `EXL3` KL and a 30-item AIME/GPQA/LCB subset retains `≥ 99.0%` of the BF16 subset score at `≤ 10 GiB`. KILL if any layer’s KL rises by `≥ 0.005` absolute, or the subset retention is `< 98.5%`.

## 3. Failed-run zombie-synergy and zero-drift

Solo reruns are not proposed. Each killed path keeps its fast kernel and gains one O(channel) correction aimed at the measured failure.

### W8-Z01 · FP4-BIAS-TAP

**Hook.** `GDN_FP4` alone scored Hard-20 `17/20` because a nonzero FP4 mean error is integrated by the decay. A calibrated per-channel bias tap removes that mean before the outer product. The state itself stays BF16.

**Math.** For the contraction `S_t = α_t S_{t−1} + β_t k v^T`, an input bias `b = E[ε]` drives the diagonal mean by

```text
m_∞ = β b / (1 − α)
```

With `α` near `0.99`, the gain is about `100×`, which is the same family of blow-up as the measured state-norm drift. Offline, estimate `b ∈ R^d` (`d = 128`, FP16, 256 bytes per head) on 2,048 tokens. Online,

```text
k ← k_fp4 − b
```

before the outer product. The big FP4 map is untouched. This is a zero-mean correction inside one update, not a second GDN kernel and not a low-precision state. Trace of `S` is accumulated in FP32 from the tapped `k·v` so a norm check is one scalar.

**Gain and budget.** `1x` keeps the `GDN_FP4` speed delta and adds `O(d)` FLOPs per token, under `0.5%`. Expected `1x` C1 is `≥ 300` tok/s on `sm_120` and the Spark `1x` gain of the FP4 GDN maps is preserved on `sm_121`. Watts stay at the FP4 kernel’s watts. Memory add is under `1 MiB` for the whole model. Quality target is state-norm ratio `≤ 1.08×` versus BF16 maps, and Hard-20 `≥ 19/20`.

**Kill test (`<30 min`).** Five hundred twelve tokens, FP4 maps with and without the tap, BF16 state. PASS if the state-norm ratio versus BF16 is `≤ 1.08` and a 20-item proxy loses at most `1` item versus the FP8 baseline. KILL if the ratio stays `> 1.30`. The `17/20` loss was then variance, and a mean tap cannot cancel it.

### W8-Z02 · DENSE-COL64

**Hook.** `DENSE_FP8` alone scored Hard-20 `17/20`. Sixty-four static columns, chosen by calibration Hessian, are replayed in BF16 and their FP8 contribution is subtracted, so those directions are BF16-exact while the rest of the matrix stays on the fast FP8 kernel.

**Math.** `J` is 64 column indices per dense down-proj, frozen offline from the largest diagonal Hessian entries (`64` uint16s). Forward:

```text
y = W_fp8 x
y += W_bf16[:, J] x
y −= W_fp8[:, J] x
```

The last two terms are thin GEMVs. Net map equals BF16 on `J` and FP8 off `J`. Storage is `64 · d · 2` bytes per layer, about `256 KiB` at `d = 2048`, about `10 MiB` across the dense stack.

**Gain and budget.** Byte tax is `64/2048 ≈ 3%` of each dense down-proj. Dense is a minority of `1x` traffic, so expected `1x` C1 is `294–306` tok/s on `sm_120` (within `2%` of the FP8 dense run) and the same `≤ 2%` tax on `sm_121`’s `65.85` tok/s FP8 baseline. Power delta is inside the noise of the `300.00 W` cap. Quality target is Hard-20 `≥ 19/20` and `0` restart flips.

**Kill test (`<30 min`).** Hard-20 once, plus a 200-token logit diff against full BF16 dense. PASS if Hard-20 is `≥ 19/20` and mean KL versus BF16 dense is `≤` half the KL of `DENSE_FP8` solo. KILL if Hard-20 is `≤ 17/20`. The lost items then do not live in those 64 columns.

## 4. Decode speed, `1x` first

Both ideas cut accepted-token cost on the flagship `flashnext + DFlash2` path. The `300.14–300.47` tok/s C1 number is the `sm_120` baseline. The `65.85` tok/s C1 number is the `sm_121` baseline.

### W8-D01 · PARSE-ACCEPT

**Hook.** An incremental parser runs beside decode. Whenever the legal vocabulary has size 1, that token is a perfect draft: it cannot be a verify miss. The target still absorbs it, but one verify launch now covers a longer run, so weight bytes per accepted token fall.

**Math.** Let `u` be the fraction of C1 tokens with `|legal| = 1`, and `a` the fraction of those that the current drafter already predicts. Headroom is `u(1−a)`. If today’s accept length is `L` and the grammar extends the verified run by factor

```text
g = 1 / (1 − u(1−a))
```

then `1x` scales by `g`, because the same target forward commits `g` times more tokens. The parser is Pratt for code and a strict JSON scanner for tool calls. On a mismatch between the unique legal token and the BF16 argmax, the model wins and the token is not forced. Prose has `u = 0` and is bit-identical.

**Gain and budget.** Design point `u = 0.55`, `a = 0.15`, so `u(1−a) = 0.47` and `g = 1.89`.

```text
sm_120  1x C1:  300 · 1.89 = 567 tok/s     (stretch 660 if u(1−a)≥0.55, g≥2.20 → 660)
sm_120  1x C1 beat line: g ≥ 2.03 → ≥ 608 tok/s at ≤ 300.00 W
sm_121  1x C1:  65.85 · 2.03 = 134 tok/s    past 119.8
```

The `608` line needs `u(1−a) ≥ 0.507`. Multi-stream C8 scales by the same `g` only on streams whose tokens are parser-unique; expected C8 is `862 · g` if the kernel was launch-bound per stream, otherwise less. Extra bytes are zero. Watts per accepted token fall as `1/g`.

**Kill test (`<30 min`).** Parse 2,000 logged C1 tokens and compare with saved argmax. PASS if `u(1−a) ≥ 0.51` and agreement with argmax on the unique subset is `≥ 98%`, then a 60-second `1x` rerun shows `≥ 608` tok/s at `≤ 300.00 W` and Hard-20 does not drop. KILL if `u(1−a) < 0.30`. There is not enough headroom to clear `606.8`, and the idea stops.

### W8-D02 · AGREE-SKIP

**Hook.** On a verify position where the draft and the target already chose the same top-8 and the hidden states are close, only the argmax expert is recomputed. The other seven draft expert outputs are rescaled by the gate ratio.

**Math.** Accept the cheap path only when the router sets match, the argmax expert matches, and `||h_t − h_d||₂ < ε`. Then

```text
y = f_{argmax}(h_t) + Σ_{i≠argmax} (g_t,i / g_d,i) · y_d,i
```

`ε` is fixed offline so the logit bound stays under `0.5` nat:

```text
|Δlogit| ≤ ||W_lm|| · ||Δh|| · Σ_{i≠argmax} |g_t,i| · Lip(f_i) < 0.5
```

`Lip(f_i)` is one calibrated float per expert. If the bound fails, the position takes a full eight-expert verify. MoE weight bytes on a cheap position are `1/8` of a full verify.

Let `q` be the fraction of verify positions that pass. Verify is about `85%` of C1 time at today’s accept rate. Cheap-path cost ratio `c = 0.20` of a full MoE verify.

```text
t = 0.15 + 0.85 · ((1−q) + q·c)
```

At `q = 0.80`: `t = 0.15 + 0.85·0.36 = 0.456`, speedup `2.19×`.

**Gain and budget.**

```text
sm_120  1x C1:  300 / 0.456 = 658 tok/s at ≤ 300.00 W
sm_121  1x C1:  65.85 / 0.456 = 144 tok/s
```

Secondary C8 on `sm_120` is expected near `862 · (1/0.70) ≈ 1,230` if verify was `70%` of the batched time, which still trails Basalt’s `1,300` and is not the acceptance target. Memory add is the Lip table, under `1 MiB`.

**Kill test (`<30 min`).** Two hundred C1 verify positions. PASS if `q ≥ 0.75`, cheap-path byte ratio `≤ 0.25`, a 20-prompt A/B shows `0` Hard-20 flips, and a 60-second `1x` run is `≥ 608` tok/s at `≤ 300.00 W`. KILL if `q < 0.45` or any Hard-20 item flips.

## 5. Prefill speed

The measured curve is almost flat: `13,102` tok/s at `16k` and `11,801` tok/s at `131k`. The linear pipeline is about `90%` of prefill even at long context. Both ideas attack that linear pipeline. Rates below are single-request prefill.

### W8-P01 · MASK-CONCAT

**Hook.** Tokens are sorted by their exact top-8 expert-id mask. A run of length `M ≥ 128` that shares one mask is one large GEMM with the eight expert weights concatenated on `N`, plus a gate epilogue. The tail keeps today’s grouped kernel. The math is identical.

**Math.** Sort keys are the eight expert ids packed into a `uint64`. One CUB radix sort over the chunk. For a run `X ∈ R^{M×K}`,

```text
U = X · [W_1 | W_2 | … | W_8]     shape N' = 8·N_expert
y = Σ_{i=1..8} g_i · SiLU(U_i^gate) · U_i^up
```

implemented as the same concat on `up` and `gate`, then the existing SwiGLU, then `down`. No approximation. Let `f` be the token fraction in runs with `M ≥ 128`, and `s` the speedup of that dense call versus the current expert kernel. Linear share `L = 0.90`.

```text
t = (1−L) + L · ((1−f) + f/s)
```

Design point `f = 0.75`, `s = 3.5`: inner `= 0.464`, `t = 0.518`, speedup `1.93×`.

**Gain and budget.**

```text
sm_120  1x PF16k:  13,102 · 1.93 = 25,300 tok/s
sm_120  1x PF32k:  ~12,600 · 1.93 = 24,300 tok/s   past 22.1k
sm_121  1x PF16k:  4,500 · 1.93 = 8,690 tok/s      past 6,839
```

All at the existing `≤ 300.00 W` cap on `sm_120`. `sm_121` stays inside GB10 power because the FLOP count is unchanged and the kernel finishes sooner. Workspace is one index buffer of `4 · chunk` bytes.

**Kill test (`<30 min`).** One `32k` code prompt plus a dense-versus-grouped microbenchmark of the same `M, N, K`. PASS if `f ≥ 0.65`, `s ≥ 3`, end-to-end PF32k is `≥ 22,100` tok/s, and 200 token logits match the unsorted baseline bit-for-bit. KILL if `f < 0.40`. Masks are then too unique for concat to matter.

### W8-P02 · FUSE-FP4

**Hook.** Stored weights stay `EXL3` or FP8. Inside the prefill kernel only, each weight is stochastically rounded to FP4 so its expectation equals the stored weight, then consumed by a mixed FP4-weight / FP8-activation MMA. `up`, gate, SwiGLU, and `down` share one launch and never write the intermediate to HBM.

**Math.** `P(round up) = (w − floor_fp4(w)) / Δ`, so `E[w_fp4] = w`. Philox supplies the coins in-register. Variance of a length-`K` dot product shrinks as `1/√K` (`K ≈ 2048` gives about a `45×` attenuation versus a single-term error). Large-`M` prefill averages further across rows. Decode does not use this path, because `M = 1` has no row average.

Runtime model, linear share `L = 0.90`, and that linear time split half MMA and half launch-plus-epilogue. Fusion halves the second half and FP4 MMA halves the first:

```text
t = 0.10 + 0.90 · (0.50/2 + 0.50/2) = 0.55
speedup = 1.82×
```

**Gain and budget.**

```text
sm_120  1x PF16k:  13,102 / 0.55 = 23,800 tok/s
sm_120  1x PF32k:  ~12,600 / 0.55 = 22,900 tok/s   past 22.1k
sm_121  1x PF16k:  4,500 / 0.55 = 8,180 tok/s      past 6,839
```

Hold `≤ 300.00 W`. Expected joules per prefill token scale by `0.55`. Extra storage is zero. Rounding is about eight integer ops per weight and must hide under the MMA.

**Kill test (`<30 min`).** Nsight one `16k` layer, then a 5-needle mini-set and 10 Hard-20 items. PASS if MMA-plus-epilogue is at least `70%` of linear time, rounding overhead is `≤ 10%` of MMA time, PF32k is `≥ 22,100` tok/s at `≤ 300.00 W`, needles are `5/5`, and the 10-item set loses nothing. KILL if the MMA share is `< 35%`, or any needle misses. Unbiased FP4 is then too coarse and the path stays off.

## 6. Extreme long context, `1M` to `8M+`

The last `32k` tokens of KV stay on the certified exact path. Hard-20 lives inside that window, so a short-prompt logit diff is the zero-loss certificate. Far prefix is what gets compressed.

### W8-C01 · SA-REPLAY

**Hook.** Literal needles are exact substring queries. An induced suffix array answers them with zero false negatives. The hit window is rebuilt by replaying at most `4,096` tokens from a differential GDN checkpoint. Far KV pages are not stored.

**Math.** Token ids are `uint32`, `32 MiB` at `8M`. Suffix array plus LCP is `8` bytes per token, `64 MiB`. A query of `m` tokens binary-searches the SA in `O(m log n)` and returns a half-open match interval. Materialize `[pos−128, pos+128]` by applying delta-checkpoints spaced at `4,096` tokens and replaying the leftover suffix.

Checkpoint budget: one full GDN state `S`, then a sparse delta. PASS requires the per-stride change rate `ρ_Δ ≤ 0.05`, so

```text
bytes ≈ S · (1 + (8e6/4096) · ρ_Δ · c_idx)
```

With `S = 16 MiB`, `ρ_Δ = 0.05`, and index overhead `c_idx ≈ 2`, auxiliary is about `3–4 GiB`. Hot `32k` KV is unchanged, about `9 GiB` if `1M` FP8 KV is the observed `~71 GiB` envelope scaled linearly. Replay of `4,096` tokens at `≥ 12,000` tok/s is `≤ 0.35 s`.

**Gain and budget.** `1x` decode inside the hot window is bit-identical, so C1 stays `300` tok/s on `sm_120` and `65.85` tok/s on `sm_121`. `1x` time-to-first-needle at `8M` is one SA probe plus `≤ 0.35 s` replay, versus a full-prefix attention pass that does not fit. `sm_120` auxiliary target is `≤ 8 GiB` on top of the hot window, inside `96 GiB`. `sm_121` holds the same structures in UMA and uses well under `128 GiB`. Build cost is one induced SA over `8M` integers, a few seconds on the CPU, overlapped with prefill.

**Kill test (`<30 min`).** Measure `S` and `ρ_Δ` on a `64k` prefix first. PASS if auxiliary for a projected `8M` is `≤ 8 GiB`, `20/20` literal needles hit the exact span, replay of `4,096` is `≤ 0.5 s`, and a `4k` prompt’s logits match the index-off path bit-for-bit. KILL if `ρ_Δ > 0.20` or any literal needle misses.

### W8-C02 · SUMMARY-TAPE

**Hook.** Every `2,048` tokens the model writes one summary token into the real stream. Far KV is then dropped and only the summary token’s KV is kept. A question attends the tape, and the winning span is replayed exactly.

**Math.** Tape length at `8M` is `8e6/2048 = 3,906` tokens. If `1M` of full KV occupies the `71 GiB` envelope, `8M` of full KV would be about `568 GiB`, and the tape is `1/2048` of that, about `0.28 GiB`, plus the exact hot `32k`. During prefill the summary token is an ordinary token, so its KV already attends its span. After the span is summarized, pages older than the hot window are released except tape positions. At question time, score the tape with the current query (one attention pass over `3,906` keys) and replay the winning `2,048`-token span from token ids plus the nearest SA-free sequential replay. Two spans are replayed when the top-two tape scores are within `10%`.

**Gain and budget.** `1x` decode on contexts that fit in the hot window is bit-identical: C1 `300` tok/s on `sm_120`, `65.85` tok/s on `sm_121`. `1x` question-time overhead at `8M` is one tape attention plus a `2,048`-token replay, about `0.2 s` at `12k` prefill. VRAM for an `8M` literal-or-paraphrase workload is hot window plus `≤ 1 GiB` tape, against an uncompressed prefix that does not fit in `96 GiB` or `128 GiB`. Prefill cost of the extra token is `+1/2048 ≈ +0.05%`. Power is the normal prefill cap.

**Kill test (`<30 min`).** One hundred needles from `256k` to the longest context that fits, half of them paraphrased, with the tape enabled and far pages dropped. PASS if at least `98/100` exact answers are recovered, tape KV is `≤ 1 GiB` per million summary-equivalents, and a `4k` prompt (nothing dropped) matches logits bit-for-bit with the tape feature compiled out. KILL if recall is `< 95/100`, or the short-prompt logits differ. The summary token then does not carry the fact, and the feature stays off.

## Adversarial review
**Request:** Produce exactly 14 novel Wave-8 ideas across the six required buckets, with math, `1x`-first budgets, and `<30 min` kill tests, avoiding the 420 excluded titles.
**Verdict:** APPROVE

### Spec coverage
- [x] 4 universal wildcards, `B=1`, MoE-bandwidth-safe — `W8-U01`–`U04`
- [x] 2 ultra-small quant ideas aimed at `≤8–16 GiB` and the `98.15%` / `99.6%` bars — `W8-Q01`, `W8-Q02`
- [x] 2 zombie pairs of a named kill plus a canceling mechanism — `GDN_FP4`+bias tap, `DENSE_FP8`+64 BF16 columns
- [x] 2 decode ideas with `1x` first and both silicon targets — `W8-D01`, `W8-D02`
- [x] 2 prefill ideas aimed past `22.1k` and past `6,839` — `W8-P01`, `W8-P02`
- [x] 2 long-context ideas with a Hard-20 bit-exact hot window — `W8-C01`, `W8-C02`
- [x] Every idea has hook, math, budget, and a numeric PASS/KILL bar

### Findings
- none material (research note only; no files changed)

### Edge cases checked
- Prose path of `PARSE-ACCEPT` — specified bit-identical when no token is uniquely legal
- Quant-sensitive tensors — held at FP8 so expert rate cuts cannot silently retune the router or `lm_head`
- Hard-20 under long-context compression — hot `32k` stays on the certified path; short-prompt logit equality is the kill condition
- `FUSE-FP4` on decode — excluded by the `M=1` variance argument
- Power — speed claims are at the existing `≤ 300.00 W` cap, not at a raised TDP

### Verification run
- Dedup pass against the 420-title exclusion list in the prompt → static, no executable suite in this turn
- No GPU run this turn. Every PASS/KILL bar above is unexecuted until the lab runs it

### Residual risk
- `W8-D01`, `W8-P01`, and `W8-P02` clear `606.8` / `22.1k` only if their measured fractions (`u(1−a)`, mask-run `f`, MMA share) hit the stated design points. The kill tests are written to stop them when they do not.
- `W8-Q01` dies if expert-row correlation is weak. That is an intentional early kill, not a silent fallback.
- `W8-C02` can miss a needle whose summary token dropped the fact. The `98/100` bar is the gate.