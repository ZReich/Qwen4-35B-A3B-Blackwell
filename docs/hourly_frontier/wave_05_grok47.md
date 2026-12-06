# Hourly Frontier Research Wave 5 (Moonshot Focus)

Baked bars on every idea: real EXL3 QTIP trellis (never uniform rounding); full `GDN+QSA+HC+MoE` wall cost whenever a tok/s claim is made; packed-byte DRAM as issued loads, with the 256-expert union counted as the sum of experts actually touched; `rows=1` and `rows≥16` must share one per-row math path so `|Δlogprob|` stays far under the `0.170–0.581` split that dropped STT from `98.12%` to `88.03%`. Naive `HEAD_FP8` (`17/20`) and naive `GDN_FP4` (`16/20`) are the scores a surgical head/GDN method has to clear back to the `DENSE_FP8` hold of `18/20`.

Planning constants (replace with the live TensorFold config before a run; roofs below use these): `N=3.5e10`, `N_act=3.0e9`, `E=256`, route `K=8`, `L=48`, `d=2048`, `V=151936`, `L_q=4` QSA layers, `n_kv=8`, `d_k=128`. Active payload at `3 bpw`: `B0=N_act*3/8=1.125e9` bytes/token. Decode roofs if the kernel is packed-byte bound: `sm_120` `1.792e12/B0=1593 tok/s` at `300 W`; `sm_121` `2.73e11/B0=243 tok/s`. Hard-20 and STT are the existing harnesses. A 30-minute window that cannot finish Hard-20 scores the five items that moved under naive `HEAD_FP8` / `GDN_FP4`, pre-registered before the run.

---

## 1. Universal wildcard moonshots

### W5-MERA-CONE — Causal cone of a layer MERA

**Hook.** Any hybrid open-source stack (DeepSeek, Qwen, GLM, MiniMax, Llama, GDN+attention MoE) is a depth circuit with a small entanglement spectrum between neighboring blocks. Fit a multiscale entanglement renormalization ansatz over layer pairs, evaluate only the causal cone of the final residual, and run the last two layers exact. Nobody has shipped Vidal MERA as the decode schedule of a production MoE: tensor-network papers compress one weight matrix, they do not delete depth at runtime under a KL budget. On `Qwen4-35B-A3B` the coarse map is a surrogate that never loads the 256 experts.

**Exact math.** Group layers into cells of 4. Per cell fit an isometry pair and a coarse map on a bond space of width `χ`:

- `W_down ∈ R^{d×χ}`, `W_up ∈ R^{d×χ}`, both FP16, column-orthonormal (`W^T W = I_χ`).
- Coarse map `C: R^χ → R^χ`, a dense residual MLP of width `χ` (two matrices `χ×4χ`, `4χ×χ`), FP16.
- Variational fit on a calibration stream, frozen base model: minimize `E[ ||h_full - W_up C(W_down^T h_in)||^2 ] + λ KL(p_full || p_cone)`.
- Runtime cone: `h ← W_up C(W_down^T h)` for every cell except the last, which runs exact `GDN+QSA+HC+MoE`.
- Bond default `χ=32`. Storage per cell: `2*d*χ*2 + 2*(χ*4χ)*2` bytes `= 2*2048*32*2 + 8*1024*2 = 278528` bytes. Twelve cells: `3.26 MiB`.

**Expected gain and cost.** A cell that hits the fit replaces four active layer reads (`4 * B0 / L = 9.375e7` bytes/token) with the coarse MLP (`8*χ*4χ*2 = 65536` bytes) plus two skinny GEMVs (`2*d*χ*2 = 262144` bytes). Twelve coarse cells plus one exact 4-layer tail: about `1.06e7` bytes/token versus `B0`, an ~100× payload cut on the coarse prefix if the fit holds. Decode roof would leave the `243 tok/s` Spark wall only while the exact tail still reads real experts (`4/48` of `B0` → roof ~`2900 tok/s` on `sm_120`, ~`440 tok/s` on `sm_121`). VRAM of the surrogates is `3.26 MiB`. Risk sits entirely in the KL term. `sm_120` and `sm_121` run the same map; the exact tail is the only bandwidth-sensitive piece, so Spark gains more if the cone hits.

**30-minute kill test.** Fit one cell (`χ=32`) on 512 sequences already in the TensorFold cache. Pass requires all three: cell KL `< 0.02` nats against the live EXL3 forward of those four layers; zero flips on the five pre-registered Hard-20 items when that cell is swapped in and the rest of the net stays live EXL3; measured packed bytes for the cell `< 10%` of the real four-layer union (top-8 experts per layer, headers included). Kill on any miss. Also report `|Δlogprob|` of the exact tail at `rows=1` versus `rows=16` and kill if it exceeds `1e-3` (the tail must already be on the locked epilogue, or this result is void).

---

### W5-SWAP-PACK — Swap-regret packs under a byte cap

**Hook.** Top-k router softmax is a one-shot score, not a learner of which 8-expert pack actually cuts downstream cross-entropy per packed byte. Run a swap-regret ledger over a dictionary of byte-feasible packs so every MoE (256-expert Qwen, DeepSeek, MiniMax, GLM) converges to a correlated equilibrium of the pack game. No prices, no router-logit power, no dense 256-expert read on the online path. `Qwen4-35B-A3B` keeps today's union-byte cap as a hard constraint.

**Exact math.** Offline, build a dictionary of `M=8` packs (production target `M=64` only if the small one passes). Each pack `S_m ⊂ {1..E}`, `|S_m|=8`, with measured packed size `b(S_m)` including scales and headers. Admit `S_m` only if `b(S_m) ≤ b(S_router)`, where `S_router` is the live top-8 union.

Blum–Mansour over external-regret Hedge copies. Copy `i` has weights `w_i(j)>0`.

- `Q_{ij} = w_i(j) / Σ_j w_i(j)`
- Stationary `p = p Q`, solved as the positive left eigenvector of `Q` at eigenvalue 1, normalized.
- Play pack `S ~ p`. Load only those 8 experts.
- Clipped loss `ℓ_m = min(Λ, KL(z_teacher || z_{S_m})) / Λ` with `Λ=0.5` nats. Teacher is the frozen router top-8 distribution, not the 256-way dense mixture.
- Hedge update on every copy with `η = sqrt(8 log M / T)`.

Online path reads at most 8 experts. Once per 256 tokens, one calibration step may score all `M` packs; their union byte cost is logged and must be amortized under the per-token cap `b(S_router)`.

**Expected gain and cost.** Ledger state is `M^2` floats per layer: `48*64*4 = 12 KiB` at `M=8`. Byte traffic per decode token stays `≤ b(S_router)` by admission, so the `1593 / 243 tok/s` roofs do not move backward. The gain is KL per byte: packs the router underrates can replace the top-8 when their realized CE is lower at equal or lower `b(S)`. `sm_120` hides the 256-token probe in spare ALU. `sm_121` must skip the probe unless the amortized probe bytes (`union(S_1..S_M)/256`) fit inside `5%` of `B0`.

**30-minute kill test.** Replay 2048 tokens through one live EXL3 layer, dictionary fixed, Hedge started uniform. Pass: mean CE `≤` router top-8 CE; mean `b(S)` `≤` mean `b(S_router)`; realized regret versus the best fixed pack `≤ sqrt(8 log M / T)+0.01`; clip rate `≤ 5%`; zero flips on the five Hard-20 items with the learned `p` frozen and installed in all layers. A single offline 32-token probe reports `KL(z_dense || z_p)` where `z_dense` is the full 256-expert mixture of that layer, so the union cost is measured and not used online. Kill if regret or bytes miss, or if any of the five items flip.

---

### W5-FIBER-SMOOTH — Smoothing certificate on the QTIP fiber

**Hook.** A decoded token is safe to emit when every near-optimal EXL3 codeword in the trellis fiber agrees on the argmax. That is randomized smoothing whose noise law is the QTIP cell, not an isotropic Gaussian glued on after the fact. Universal: any EXL3/QTIP open model can refuse an uncertified low-margin token and recompute only `lm_head` in FP16. On `Qwen4-35B-A3B` this is the reliability layer that sits on top of surgical head compression without trusting naive `HEAD_FP8`.

**Exact math.** Let `b` be the packed trellis bits of the matrices that feed the final logits, and `c(b)` the Viterbi cost of the shipped codeword. The fiber of radius `δ` is

`F_δ = { b' : c(b') ≤ c(b)+δ }`.

Logit map `z(b')`. Certificate, in order:

1. Interval bound. Per QTIP cell the reconstruction sits in an interval `I_{ij}` already implied by the stored centroid and the cell half-width (the same width the trellis used). For residual `h`, logit `i` lies in `[L_i, U_i]` by interval arithmetic on `<w_i, h>`. If `L_{top1} > U_{top2}`, certify. Cost is one extra pass over the head at interval endpoints, and only when the pointwise margin is `< 2`.
2. Counterexample search. If the intervals overlap, run k-best Viterbi, `k=8`, keeping 8 survivors per trellis stage, and retain paths with `c ≤ c(b)+δ`, `δ=0.05*c(b)`. If any path flips the argmax, the token is uncertified.
3. Uncertified branch: FP16 `lm_head` on the same `h` for that step only. Experts stay on their EXL3 packs.

A certified token has unanimous argmax on `F_δ ∩ {k-best}` and a non-overlapping interval bound. The interval test is the certificate. The k-best list is a falsifier inside the cell.

**Expected gain and cost.** Most steps should certify on the margin test and add zero weight traffic. Low-margin steps pay a list decode of the head tiles plus, on failure, an FP16 head GEMV: `V*d*2 = 6.22e8` bytes (`0.579 GiB`) for that step only. At `sm_120` that stall is `~0.35 ms`; at `sm_121` `~2.3 ms`. VRAM: the FP16 head is already the reference tensor or it is not; this idea does not require it resident if the step falls back to the existing FP16 copy on host and streams it. Target: uncertified rate `< 5%` of tokens so mean Spark decode stays within `10%` of the no-certificate roof.

**30-minute kill test.** On 64 live-EXL3 tokens, compute the FP16-head reference argmax (probe only). Pass: zero certified tokens disagree with that reference; uncertified rate is reported; k-best actually returns a second path on at least one low-margin token (else `δ` is vacuous and the test kills). Kill if any certified mismatch occurs. Record `|Δlogprob|` between `rows=1` and `rows=16` dequant of the same head tiles; the fiber is void if that split exceeds `1e-3`, because the cell then depends on which kernel produced it.

---

### W5-GODUNOV-TVD — Upwind limiter on the layer residual

**Hook.** Multi-step math and coding traces oscillate in the residual the way a shocked conservation law oscillates under a centered scheme. Apply a minmod limiter along depth, and only along the single dominant residual direction, and only when a shock sensor fires. Every other coordinate and every quiet layer is bitwise unchanged. Universal across decoder-only models. On `Qwen4-35B-A3B` it is a residual epilogue between existing blocks, with the live EXL3 pack untouched.

**Exact math.** `r_ℓ = h_ℓ - h_{ℓ-1} ∈ R^d`. From calibration, `u` is the top left singular vector of the matrix whose rows are `r_ℓ` (power iteration, 20 steps, stored FP16, `d*2=4096` bytes).

Shock sensor:

`σ_ℓ = |u^T (r_ℓ - r_{ℓ-1})| / (||r_ℓ||_2 + ||r_{ℓ-1}||_2 + ε)`, `ε=1e-6`.

Projected scalar `ρ_ℓ = u^T r_ℓ`. If `σ_ℓ ≤ σ*`, set `r̃_ℓ = r_ℓ` with a branch that does not touch `h`. If `σ_ℓ > σ*`:

`ρ̃_ℓ = minmod(ρ_ℓ, ρ_{ℓ-1})`,

`minmod(a,b) = 0` when `ab≤0`, else `sign(a) min(|a|,|b|)`,

`r̃_ℓ = r_ℓ - u (ρ_ℓ - ρ̃_ℓ)`,

`h_ℓ ← h_{ℓ-1} + r̃_ℓ`.

`σ*` is the 90th percentile of `σ` on calibration traces that already match the FP16 reference answer, so the quiet path stays the identity on traces the model already solves.

**Expected gain and cost.** Extra traffic is one axpy of size `d` per layer when the sensor fires, and a dot with `u`. Bytes: `L*d*2 ≈ 1.97e5` per token, under `0.02%` of `B0`. No expert is skipped, so union bandwidth is unchanged. `sm_120` and `sm_121` both sit in the noise of the decode roof. The product we want is fewer bad agent steps, with `n_10=0` on quiet prompts because the branch is bitwise off.

**30-minute kill test.** Set `σ*` on 128 calibration tokens. On a fresh 128-token slice of prompts the model already answers correctly, the fraction of layers with `σ>σ*` must be `≤ 10%`, and token argmax agreement with the unfiltered EXL3 run must be `100%` (identity on the success path). On the five pre-registered Hard-20 items, score must be `≥` the unfiltered EXL3 score. Kill if the sensor never fires (no-op) or if any previously correct item flips. Report `n_10` against the unfiltered run; target `0` on the quiet slice.

---

## 2. Ultra-small quant (`≤ 8–12 GiB`, sub-1.5 bpw vs real EXL3)

### W5-RM-BCH — Affine signs in RM(1,7), flips in BCH

**Hook.** At sub-1.5 bpw the sign bit is half the budget and is the part a quadratic trellis spends on a Boolean function. First-order Reed–Muller is the affine Boolean functions on 7 bits; Berlekamp–Massey then corrects the leftover flips. Any open weight matrix can take this path per 128-length segment, with an automatic fall back to live EXL3 when the segment is not affine. `Qwen4-35B-A3B` expert rows are the first target because they dominate `N`.

**Exact math.** Segment length `n=128`, index `x ∈ {0,1}^7` in binary count order. Signs map to `f(x) ∈ {0,1}`. Fast Walsh–Hadamard:

`f̂(a) = Σ_x (-1)^{f(x) + <a,x>}`, `a ∈ F_2^7`, `128` adds via the butterfly.

`a* = argmax |f̂(a)|`, `b* = 1` iff `f̂(a*)<0`. Agreement `γ = |f̂(a*)|/128`. Disagreement set `E = {x : f(x) ≠ <a*,x>+b* }`.

Admit the algebraic path only when `γ ≥ 0.85` and `|E| ≤ 8`. Store:

- `a*` (7 bits) and `b*` (1 bit).
- A binary BCH code on `n=127` (shortened into 128), designed distance for `t=8`. Parity length `≤ 7*8=56` bits. Encoder offline. Decoder is Berlekamp–Massey on the 56-bit syndrome, then Chien search, `O(t^2 + n t)` per segment.
- Magnitudes `|w|` through the live EXL3 trellis at `0.5 bpw` (64 bits per 128 weights).

Algebraic-path budget: `8+56+64=128` bits per 128 weights `= 1.00 bpw`. Rejected segments stay on live EXL3 at the checkpoint rate `b_fb` (measured, expected near `2–3 bpw`). Mixture rate `b_net = h*1.00 + (1-h)*b_fb`.

**Expected gain and cost.** Sub-1.5 bpw needs `h ≥ (b_fb - 1.5)/(b_fb - 1)`. At `b_fb=2.5`, `h≥0.667`. At `b_fb=2.0`, `h≥0.50`. Expert-only application, experts at `90%` of `N`: `0.9*3.5e10*1.5/8 = 5.91e9` bytes, other tensors at `3 bpw` `≈1.31e9` bytes, total `≈6.7 GiB` before KV, inside `8–12 GiB`. Dequant is a sign XOR from the RM codeword plus a BM decode of the syndrome; BM is per segment and is compute, not DRAM. `sm_120` hides BM behind the GEMV. `sm_121` is hurt if BM is launched per row rather than batched per warp; the kernel must decode one syndrome per warp from the already-loaded 56 bits.

**30-minute kill test.** First gate, before any kernel: on 4096 random expert rows from the live checkpoint, measure `h = P(γ≥0.85 and |E|≤8)`. Kill immediately if `h` is below the threshold for `b_net≤1.5` at the measured `b_fb`. If `h` passes, quantize one full expert layer both ways at equal packed bytes and at the mixture's natural bytes. Pass: end-to-end logit KL of that layer (GDN+QSA+HC+the quantized MoE, rest live) `≤` KL of live EXL3 QTIP at the same packed-byte count, and `max |logprob_rows1 - logprob_rows16| < 1e-3` on 256 tokens. Kill if the row-local BM+XOR path still diverges across row counts.

---

### W5-MUSCL-CELL — Minmod reconstruction of cell averages

**Hook.** QTIP spends bits on raw samples. A shock-capturing finite-volume scheme stores cell averages in the same EXL3 trellis and rebuilds the four samples with a minmod slope, which is exact on linear stretches and constant at extrema. The reconstructor is per-row and has no cross-row reduction, so the `rows=1` kernel and the `rows≥16` kernel are the same function. Fits every open dense or MoE projection. On `Qwen4-35B-A3B` it is applied to expert `gate/up/down` only; GDN and `lm_head` stay on `W5-RADIAL-PIN`.

**Exact math.** Cell width 4 along the row. Cell average `ā_i` is the mean of weights `i..i+3`, fed to the live EXL3 trellis (real codebook, real trellis, new source signal). Slope

`σ_i = minmod(ā_i - ā_{i-1}, ā_{i+1} - ā_i)`

with `minmod` as in `W5-GODUNOV-TVD`. Subcell centers `ξ ∈ {-3/8,-1/8,1/8,3/8}`:

`ŵ_{i,s} = ā_i + σ_i ξ_s`.

No side bits: the slope is a function of the averages. Equal-byte match against QTIP: the trellis on averages is given `4×` the per-weight bit budget, so total packed bytes match a raw QTIP row. The trellis then sees a smoother scalar sequence. Piecewise-constant fallback is what minmod already does when neighboring differences disagree in sign, which is the honest behavior on noise-like rows.

Invariance: `ŵ` is a pure function of the row's own `ā`. Both kernels call one device function. Pad rows are not read.

**Expected gain and cost.** If equal-byte KL matches native QTIP, the production schedule drops the average-stream budget until KL is `1.25×` native, aiming at `1.5 bpw` on experts. Same `≈6.7 GiB` whole-model sketch as `W5-RM-BCH`. Extra ALU is a handful of FMAs per four weights, invisible on a bandwidth-bound decode (`sm_121` especially) and visible on `sm_120` only if the expert GEMM was already compute-bound in prefill. Prefill cost must be re-measured end to end.

**30-minute kill test.** Quantize one expert layer two ways at matched packed bytes (live QTIP on raw weights vs live QTIP on averages plus the minmod epilogue). Pass: full-layer logit KL (that layer's GDN+QSA+HC+MoE, neighbors live) `≤` the raw-QTIP KL; packed-byte counter agrees within `1%`; `max |Δlogprob|` across `{rows=1, rows=16, rows=128} < 1e-3` on 256 tokens; STT on a 200-position slice `≥ 98%`. Kill if any bar fails. If it passes, one more run at `1.5 bpw` on the averages (total bytes half of `3 bpw` raw, because the `4×` budget is removed). Pass the stretch only if KL `≤ 1.25×` native-rate QTIP KL.

---

## 3. Zero-drift

### W5-ASSOC-LOCK — One FMA tree, proved by an e-graph

**Hook.** The STT collapse is an association bug: prefill (`rows≥16`) and decode (`rows=1`) reduce the same EXL3 dot with different FMA trees and different scale-application points. Force both entry points through one tree, and ship the kernel only when an e-graph proves the two row shapes are the same term. Applies to every quantized GEMM in every open model. On `Qwen4-35B-A3B` it is the gate in front of TensorFold's EXL3 epilogue.

**Exact math.** Pad `K` to the next power of two with explicit `+0` summands so the tree depth depends on the pad, not on the live `K` and not on the row count. Accumulator of output row `i`:

`acc(i) = TreeFMA_{k=0}^{Kpad-1}( fmaf(A[i,k], s[k], ·) )`

pairing `(0,1), (2,3), ...` then up, rounding mode `.rn.f32` at every node. Scales `s[k]` enter inside that `fmaf`, never in a second epilogue on one path and inside the MMA on the other.

Hardware atom: both paths issue the same MMA atom (`tcgen05` / TMEM on `sm_120` and `sm_121`, atom `M` read from the device). Decode has one live row. The other `M-1` rows of operand A are register zeros, included in the issued MMA so the atom's internal reduction matches prefill's atom. They are not predicated off.

E-graph, built on the scalar expression before codegen. Nodes are `fma`, `scale`, `load`, `zero`. The single allowed congruence that equates shapes is:

`row_0(MMA(A_live ; 0_{M-1}, B, s)) = TreeFMA(A_live, s)`

when the pad rows are the constant `0` and both sides use the same binary tree. Rewrite rules that move a scale across a dot, or that drop a zero row, are excluded unless the e-graph attaches an interval proof that the fp32 accumulator interval is a singleton and is identical. Extraction fails closed: no congruent term means the kernel is not built.

Symbolic check after compile: parse the PTX, recover the per-row `fma.rn.f32` chain, and reject a horizontal add whose width depends on `rows`.

**Expected gain and cost.** Target is `|Δlogprob|` from the observed `0.170–0.581` band down under `1e-3`, and STT back to `≥ 98.12%`. Decode pays the MMA atom's pad rows as extra FLOPs on register zeros, not as extra HBM bytes. On a packed-byte-bound decode the FLOP pad should hide; the kill bar allows at most an `8%` tok/s drop on `sm_121` and `5%` on `sm_120`. Prefill tok/s drop `≤ 3%`, because prefill already issues full atoms. VRAM unchanged. Union bytes unchanged.

**30-minute kill test.** Compile both entry points from the extracted term. On 1000 tokens of the live EXL3 stack, one layer instrumented and then the full net: `max |logprob_rows1 - logprob_rows16| < 1e-3`, and the fp32 accumulator of row 0 matches within `1 ulp` before the cast to the residual dtype. STT on the 200-position slice `≥ 98.12%`. Decode tok/s and prefill tok/s versus the current split kernels, full `GDN+QSA+HC+MoE`, inside the drop caps above. Kill if the e-graph cannot prove congruence (do not ship a hopeful kernel) or if STT stays under `98%`.

---

### W5-RADIAL-PIN — Exact radius, quantized tangent

**Hook.** Naive `GDN_FP4` and naive `HEAD_FP8` smear the radius of the vector the nonlinear step actually uses: the delta-rule contraction depends on `||k||`, and the logit scale of a vocab row is `||w||`. Pin that radius in FP16 and run live EXL3 only on the tangent (or the normalized direction). The epilogue is a reconstruction identity. It covers GDN projections and `lm_head` in every open model that has either. On `Qwen4-35B-A3B` those two sites are exactly the ones that lost Hard-20 points.

**Exact math.** Head rows. Offline, store `r_i = ||w_i||_2` in FP16 (`V*2 = 303872` bytes, `0.290 MiB`). Quantize the normalized row `w_i / r_i` with the live EXL3 trellis. Epilogue, both row shapes:

`u = dequant(b_i)`, `ŵ_i = r_i * u / ||u||_2`.

If `||u||_2 < 1e-8`, fail closed: emit the FP16 row for that index and count a radius fault.

GDN `k` projection, per head. Store the Fréchet mean direction `k0` (FP16, `d` elements per head). Householder `H` is the reflector mapping `e_1` to `k0`, determined by `k0` alone (no frame matrix stored). The QTIP matrix emits tangent coordinates `u ∈ R^{d-1}`. A separate FP16 GEMV, one row per head, emits the radius `r>0`. Reconstruct

`k = r * H ( sqrt(max(0, 1-||u||^2)) , u )`.

Clamp rate is a recorded fault. The contraction then sees the FP16 radius, so `1 - β||k||^2` matches the FP16 reference radius even when the tangent pack is coarse.

Same epilogue source is compiled into the `rows=1` and `rows≥16` entry points after `W5-ASSOC-LOCK`.

**Expected gain and cost.** Head: direction pack at `2 bpw` is `V*(d-1)*2/8 ≈ 7.77e7` bytes (`74.1 MiB`) plus `0.290 MiB` of radii, versus naive FP8 at `V*d = 3.11e8` bytes (`296 MiB`). GDN radial GEMVs: `L * n_heads * d * 2` weights. At 32 heads, `6.0 MiB` total, plus one extra dot per head per token (`L*32*d` FMAs), negligible next to `B0`. Decode byte cut versus an FP16 head is large; versus an already-QTIP head the cut is whatever the tangent rate saves, and the real target is `n_10 → 0` and Hard-20 back to `≥ 18/20`. `sm_121` feels the head-byte cut directly. `sm_120` feels it only when the head is the dominant GEMV, which it is at batch 1.

**30-minute kill test.** Ablation gate: FP8 head plus the radius epilogue alone, no tangent claim, on the five Hard-20 items. Record the score. Then the full pin at `2 bpw` tangent EXL3 for the head and for GDN `k`. Pass: Hard-20 `≥ 18/20` on the full set if it finishes, else `≥` the pre-registered five with none of the naive-loss items still wrong; `n_10 = 0` and `KLD_net ≤ 1e-3` nats on a 200-token slice against the FP16-head / FP16-GDN reference; radius-fault rate `< 0.1%`; GDN clamp rate `< 1%`; `|Δlogprob|` across row shapes `< 1e-3`. Kill if the radius epilogue itself moves a correct item (the identity `r*u/||u||` on an exact `u` must match FP16 within `1e-5` relative; that control runs first on 32 rows stored uncompressed).

---

## 4. Decode speed

### W5-ZONO-SKIP — 128-byte interval header, then skip the body

**Hook.** A routed expert whose dequantized image cannot move the residual by `ε` should not spend a DRAM burst. A 128-byte header of blocked max-abs bounds gives an interval (zonotope) certificate computed from the real EXL3 reconstruction. Sound skips only. Universal for routed experts. On `Qwen4-35B-A3B` the header is read for the top-8, never as a 256-wide sweep, and the union counter includes headers plus surviving bodies.

**Exact math.** Per expert, 32 column groups. Header: for each group, an FP16 scale `s_g` and an FP8 max-abs `m_g` rounded up from the true max of the live dequantized tile. `32*(2+1)=96` bytes, padded to one 128-byte sector.

For active `x` and router weight `α`:

`|(W x)_i| ≤ Σ_g s_g m_g Σ_{j∈g} |x_j|`.

Let `Bnd` be that vector's L2 and `Lip` the stored scalar Lipschitz of the rest of the layer (one FP16 per layer, power iteration offline on the live dequantized downstream map). If `|α| * Lip * Bnd < ε` with `ε = 1e-3` in residual L2, skip the body sectors. The test uses the rounded-up `m_g`, so it is sound for that exact dequant.

**Expected gain and cost.** Headers of the top-8: `8*128=1024` bytes per layer, `L*1024=49152` bytes/token, `0.004%` of `B0`. If `30%` of routed expert bodies skip, effective payload `0.70*B0=7.88e8` bytes, roofs `2275 tok/s` on `sm_120` and `347 tok/s` on `sm_121`, and joules/token fall by the same ratio while the `300 W` cap binds (`0.188 J/token` at the `1593 tok/s` roof, before the skip). VRAM: `E*L*128 = 1.57e6` bytes (`1.5 MiB`) of headers. `sm_121` gains the most per skip because it is on the `273 GB/s` wall. `sm_120` gains only while decode stays DRAM-bound after the skip.

**30-minute kill test.** Build headers from the live dequant of one layer. On 200 tokens, run the bound and the full expert, and count skips. Pass: zero token mismatches versus the no-skip EXL3 layer (soundness); skip rate `≥ 15%` of routed bodies; kernel byte counter equals header bytes plus unskipped packed bodies within `1%`; full-net install then matches on the five Hard-20 items. Kill if any mismatch occurs or if the skip rate is under `15%`. Report the 256-expert union only as a footnote: headers of all 256 would be `32 KiB/layer`, and the online kernel must not load them.

---

### W5-SECTOR-128 — GDDR7 sector atoms via TMA boxes

**Hook.** Issued DRAM bytes, not logical packed bytes, set the roof. GDDR7 traffic moves in 128-byte sectors; a QTIP superblock that straddles a sector pulls dead bytes on every expert read. Repack so every TMA box is one live 128-byte sector. Same bits, same association, so the numerical result is identical, including `rows=1` versus `rows≥16`. Any EXL3 checkpoint can be repacked. `Qwen4-35B-A3B` on `sm_120` is the one with GDDR7; `sm_121` LPDDR5X still pays a 128-byte transaction alignment, so the same pack is measured there separately.

**Exact math.** Let `P` be the logical packed size of an expert and `D` the measured `dram__bytes_read` attributed to that expert's loads. Amplification `a = D/P`. Sector map: split the pack into a header sector and body sectors of exactly 128 bytes, each sector `100%` live scales or live trellis bits. If the tail needs fewer than 128 bytes, compare padding waste `w` with the measured split-sector waste. Accept the pad only when `w` is smaller than the waste it removes. TMA tensor-map box equals one sector. The bit string inside a sector is unchanged, so dequant(bitstring) is unchanged. `W5-ASSOC-LOCK` still governs the FMA tree.

**Expected gain and cost.** If `a=1.25` and padding nets a `1.20×` cut in issued bytes, roofs move from `1593` to `1912 tok/s` (`sm_120`) and from `243` to `291 tok/s` (`sm_121`). At a binding `300 W` cap, joules/token scale with `1/tok/s`. If `a<1.05` already, the idea has nothing to reclaim. VRAM may rise by the pad fraction; cap the pad at `3%` or reject the repack.

**30-minute kill test.** Nsight or an in-kernel load-byte counter on one expert layer, 128 decode tokens, live EXL3, before and after the repack. Pass: logical bits identical (hash); `|Δlogprob|=0` against the unrepacked kernel at both `rows=1` and `rows=16` (a nonzero delta means the repack changed a bit or the tree, and the test kills); issued bytes `≤ 0.90×` the unrepacked issued bytes; pad fraction `≤ 3%`; full-layer tok/s, not a single GEMV, up by `≥ 1.08×` on the device under test. Kill immediately if baseline `a<1.05`. Record watts and `J/token` on the `300 W` part. Repeat the byte counter on `sm_121` before claiming a Spark gain; do not copy the GDDR7 ratio across.

---

## 5. Prefill speed

### W5-PARAREAL-GDN — One parareal correction on the GDN scan

**Hook.** The GDN state scan is the serial spine inside an otherwise parallel prefill. Parareal runs a cheap coarse propagator in serial and the exact fine scan in parallel across chunks, with one correction. QSA, HC, and MoE stay exact on the corrected state, so the timed unit is the full layer. Any hybrid open model with a gated linear scan can use it. On `Qwen4-35B-A3B` the coarse operator is a chunk-mean gate, and the fine operator is the existing GDN kernel.

**Exact math.** Split the prompt into `P=8` chunks. Coarse propagator `G` advances a chunk by one step whose gate, key, and value are the chunk means (one state update per chunk). Fine propagator `F` is the exact GDN scan of the chunk. Initial serial coarse pass gives `U_n^0`. One correction, serial across chunk index and parallel inside `F`:

`U_{n+1}^{1} = G(U_n^{1}) + F(U_n^{0}) - G(U_n^{0})`.

After `U^1`, run exact QSA, HC, and MoE at every token. No second iteration in the 30-minute test. Warp-specialized launch on `sm_120`: TMA producer warps fill the next chunk's packed weights, math warps run `F` and the MoE MMA into TMEM. `sm_121` uses the same split with the device's TMEM capacity queried at runtime, not a hardcoded size.

**Expected gain and cost.** Ceiling is the GDN share of full-layer prefill. If that share is `s` and one correction runs `F` fully parallel across `P` with a serial `G` of cost `s/P`, the GDN piece drops from `s` toward `s/P + s_G`, and end-to-end speedup is at most `1 / (1 - s + s/P + s_G)`. For `s=0.25`, `P=8`, `s_G=0.03`: at most `~1.22×`. That can move a `30k` prefill toward the mid-`30ks`, not by itself through `60k`. Bytes: `F` reads the same packed GDN weights as today; `G` reads only the means, which are already in registers. No change to the 256-expert union except that MoE still runs exact.

**30-minute kill test.** Profile one full layer for the GDN fraction `s` on a 4096-token prefill. Kill if `s<0.15`. Otherwise run one correction. Pass: relative L2 error of the GDN state versus the serial scan `< 1e-4`; end-to-end logit KL `< 0.01`; full-layer tok/s (GDN+QSA+HC+MoE, live EXL3 experts, union bytes logged) `≥ 1.15×` the serial baseline; `|Δlogprob|` of `F` at `rows≥16` versus a `rows=1` replay of the same chunk `< 1e-3`. Report `sm_120` and `sm_121` separately. Kill if the speedup is only inside the GDN kernel and disappears in the full-layer timer.

---

### W5-VCYCLE-MOE — Two-grid MoE with an op-norm certificate

**Hook.** Prefill tokens that share a top-8 expert set and sit near each other in residual space do not each need a full expert GEMM. A two-grid V-cycle restricts those tokens to their mean, runs one exact MoE, and prolongates, but only when the operator-norm certificate says the prolongation error cannot move logits. High-frequency tokens take the fine operator. GDN, QSA, and HC stay exact on every token. Universal for prefill MoE. On `Qwen4-35B-A3B` the certificate uses the live dequantized expert, and groups of 4 rows must not grow a third numerics path.

**Exact math.** After routing, partition tokens into groups that share the same ordered top-8 and have size 4 (leftover tokens stay fine). For a group, `x̄ = mean x_i`. Coarse result `ȳ = Σ_{j∈S} ᾱ_j W_j x̄` with the live EXL3 experts. Prolongation is injection: `y_i ← ȳ`.

Certificate, per token: `||W||_op` is one FP16 per expert from power iteration on the dequantized matrix. Then

`||y_i - y_i^{exact}||_2 ≤ ||x_i - x̄||_2 * Σ_j |α_{ij}| ||W_j||_op`.

If this bound `≤ η` for every token in the group, keep the coarse result. Else run exact fine MoE for the failing tokens. `η = 1e-3 / Lip_rest`, with `Lip_rest` from the same downstream scalar used by `W5-ZONO-SKIP`.

One V-cycle, no W-cycle. Restriction is full weighting inside the group. Prolongation is piecewise constant. The fine operator is the production `rows≥16` kernel. A group of 4 must call that same kernel, not a third epilogue.

**Expected gain and cost.** Let `f` be the MoE fraction of full-layer prefill and `q` the fraction of tokens that stay coarse. Wall time scales as `1 - f*q` relative to baseline, speedup `1/(1-f*q)`. Breaking `30k → 60k` needs `f*q ≥ 0.5`. A realistic pass is `f=0.75`, `q=0.60`, speedup `1.82×` (`30k → 55k`) on `sm_120` if MoE is compute-bound. On `sm_121`, MoE prefill is closer to the `273 GB/s` wall, so `q` translates more directly into issued expert bytes: coarse groups read each expert once per group instead of once per token (`4×` fewer body bytes on those tokens). Union accounting: bytes are the unique `(expert, group)` loads plus fine-token loads, not `256 * tokens`.

**30-minute kill test.** Profile `f` on a 4096-token prefill. Kill if `f<0.35` (the ceiling cannot justify the method). Else run the V-cycle on one layer, then the full net. Pass: `q≥0.40`; end-to-end logit KL `< 0.01`; full-layer tok/s `≥ 1.25×`; a planted high-frequency token (random residual orthogonal to its neighbors) fails the certificate and takes the fine path (asserted); `|Δlogprob|` among `rows∈{4,16,128}` `< 1e-4` on the fine kernel. Kill if the planted token is coarse-accepted, or if tok/s was measured on MoE alone.

---

## 6. Extreme long context (`1M → 8M+`, needle-exact, tiny VRAM)

### W5-SHOCKFIT-KV — Shock-fitting polyline of K and V

**Hook.** An 8M QSA cache at the planning shape is `8e6*L_q*n_kv*d_k*2 = 6.55e10` bytes (`61.0 GiB`). The sequence of unrotated keys and values is a curve. Store the shortest polyline whose chord error on **both** `k` and `v` stays inside `η`, apply RoPE at read time to the reconstructed unrotated key, and force any point that would break the certificate onto a node. A needle whose value leaves the chord becomes a node by geometry. Any open hybrid with a minority of full-attention layers can use it. On `Qwen4-35B-A3B` the GDN state stays as it is; only QSA K and V are shock-fit.

**Exact math.** Work in unrotated `(k_t, v_t)`. For a candidate chord from node `a` to node `b` and an interior token `t`:

`k̂_t = ((b-t) k_a + (t-a) k_b) / (b-a)`, same formula for `v̂_t`.

The chord is legal iff for every interior `t`,

`||k_t - k̂_t||_2 ≤ η` and `||v_t - v̂_t||_2 ≤ η`.

Shortest node set: classic linear-time convex-hull trick for polyline simplification is not valid under an L2 ball, so use divide-and-conquer on the first violating token (worst `O(N log N)` on this construction, fine offline). At read time, RoPE(`k̂_t`, position `t`) uses the true position, then attention proceeds as usual. `η` is chosen so the attention-output perturbation is `≤ 1e-3`:

`η_attn = 1e-3 / (||q||_2 * Lip_V)` per query is too query-specific to store; the offline `η` is a single scalar per layer, set by a 128-query calibration to the largest value that keeps output L2 `≤ 1e-3`.

VRAM at keep-rate `ρ`: `ρ * 61.0 GiB` for 8M. A `2 GiB` KV budget requires `ρ ≤ 0.033`.

**Expected gain and cost.** At `ρ=0.03`, 8M QSA KV is `1.83 GiB` instead of `61 GiB`, which fits a `12–24 GiB` card beside a sub-1.5 bpw MoE. Decode traffic for QSA falls by about `1/ρ` versus dense KV, which at 8M is the dominant term and dwarfs `B0`. `sm_120` and `sm_121` see the same VRAM; Spark's `273 GB/s` is where the KV-byte cut changes tok/s once context, not weights, is the roof. Build cost is offline `O(N log N)` and is not on the decode path. Node list is a CSR of positions plus packed FP16 `k,v`.

**30-minute kill test.** Fit one QSA layer on a 128k slice (the 8M rate is extrapolated only if the slice's `ρ` is stable across quarters of the slice). Pass: `ρ≤0.033` at the calibrated `η`; reconstruction identity on nodes (exact bytes); max attention-output L2 versus dense KV `≤ 1e-3` on 64 queries; a planted needle whose `v` is a random vector of norm equal to the layer's median `||v||` is kept as a node (assert) and retrieved with exact `v` at top-1 attention when the query is that key's match. Kill if the needle is omitted or if `ρ>0.033`. Repeat the needle with a key that lies on the chord between its neighbors and a `v` that does not: the value test must still keep the node. `|Δlogprob|` of the surrounding MoE at `rows=1` versus `rows=16` is logged and must stay `< 1e-3`, so a KV win is not credited during a kernel split.

---

### W5-EPS-SPAN — Composed total-variation budget for span deletion

**Hook.** Deleting a context span is a differential-privacy deletion: the neighboring dataset differs by that span, and the attention output's total variation is bounded by a RoPE-aware axis-aligned box. Compose the per-span bounds by summation, spend a global `ε` budget, and keep every span whose bound cannot be proved small. Needles survive because a matching query makes their mass bound large. Universal for long-context attention. On `Qwen4-35B-A3B` the boxes sit in front of QSA; GDN state is left intact.

**Exact math.** Spans of 256 tokens. Per span store an AABB of unrotated keys: `k^{min}, k^{max} ∈ R^{d_k}` in FP16 (`512` bytes), plus the exact token count. `8e6/256=31250` spans per QSA layer, `15.3 MiB`, times `L_q=4` is `61 MiB` of index.

RoPE acts in `d_k/2` planes. For a query plane `(q1,q2)` and a position range whose angles cover an interval `Θ`, the max of `<R_θ q_plane, k_plane>` over the rectangle and over `θ∈Θ` is computed by evaluating the support at the critical angles (the rectangle has 4 corners; the max over `θ` of a linear function on a compact set is attained at extreme `θ` or where the derivative vanishes, i.e. a 1D check). Sum over planes to get `s_max(S)`.

Anchor score `s_anchor` is the best already-kept key (start with the top-64 exact keys by a cheap first pass over span centers). Mass bound:

`μ(S) = |S| e^{s_max(S)} / (e^{s_anchor} + |S| e^{s_max(S)})`.

Drop spans in increasing `μ` while `Σ μ ≤ ε_budget`, and never drop a span with `μ>0.1` (split it or keep it). Set

`ε_budget = 0.01 / r_max`,

where `r_max` is the max FP16 row norm of `lm_head`, so the logit movement from the deleted mass is `≤ 0.01`. Composition is the sum because masses of disjoint spans upper-bound the mass of the union. Dropped spans contribute their AABB only. Kept spans contribute raw K and V.

**Expected gain and cost.** Index is `61 MiB`. Raw KV of kept spans at keep-rate `ρ` is `ρ*61 GiB` at 8M. The same `2 GiB` budget asks `ρ≤0.033` after the index. A question-conditional compile can go lower because the budget drops spans that are far from that query in every RoPE plane. Decode then attends only the kept raw tokens plus a center contribution for dropped spans if `μ` was charged (optional; the sound path is to drop their mass entirely and live inside `ε_budget`). `sm_120` versus `sm_121`: the index fits in both; the tok/s gain shows up when KV traffic, not `B0`, dominates, which is the long-context regime on `273 GB/s` first.

**30-minute kill test.** Build AABBs for one QSA layer on a 128k haystack. Pass: a planted needle span has `μ>0.1` under the needle question and remains kept; retrieved token is exact; measured attention-output TV versus the dense cache `≤ ε_budget` on 32 queries (this is the composition check); keep-rate `≤ 0.10` on that haystack or the test kills as too loose to matter at 8M. Falsifier: a control query that is the needle itself must not drop the needle, and a control that deletes the needle by hand must move TV by more than `ε_budget` (proves the meter can see a needle). Kill if the meter stays small when the needle is removed. Log packed-byte reads of the kept KV and confirm no expert-union path was touched by the span logic.

---

## Wave 5 kill order

Run the gates that can die in minutes before any kernel port: `W5-RM-BCH` hit-rate `h`, `W5-SECTOR-128` amplification `a`, `W5-PARAREAL-GDN` fraction `s`, `W5-VCYCLE-MOE` fraction `f`, `W5-ASSOC-LOCK` e-graph congruence. Then the numerical identities: radial renorm control, fiber false-certify count, zonotope mismatch count, polyline needle keep, `ε` meter on a deleted needle. Tok/s claims come last and always from a full-layer timer.