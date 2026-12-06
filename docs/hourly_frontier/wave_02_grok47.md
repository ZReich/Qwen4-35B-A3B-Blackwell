The panel brief is a deduped Wave 2 invention pass. I will check the workspace for prior idea catalogs so the 14 moonshots do not collide with the 211 already recorded.# Hourly Frontier Research Wave 2 (Moonshot Focus)

Class geometry for every byte count below. It is a Qwen3-30B-A3B stand-in for `Qwen4-35B-A3B`. Scale linearly if the real config differs.

- `L = 48`, `d = 2048`, `kv_heads = 4`, `head_dim = 128`, `E = 128`, top-8, expert intermediate `m = 768`.
- Active params per token `A = 3.0×10^9`. Total params `N = 3.5×10^10`.
- FP16 KV = `2 · L · kv_heads · head_dim · 2 = 98304 B/token ≈ 96.0 KiB/token`. At 4M tokens that is `366 GiB`.
- Weight store `GiB(r) = N · r / 8 / 2^30`. Active traffic `GB/token(r) = A · r / 8 / 10^9`.
- Decode roofline, attention ignored: `tok/s = BW / GB/token`. `sm_120 = 1792 GB/s` at `300 W`. `sm_121 = 273 GB/s`.
- Worked points: `2.0 bpw → 0.750 GB/token → 2389 tok/s` on `sm_120`, `364 tok/s` on `sm_121`. `1.50 bpw → 0.5625 GB/token → 3186` and `485 tok/s`.

Host-side ideas move zero GPU bytes. Byte-cutting ideas move `sm_121` more, because its bandwidth is `1792/273 = 6.56×` lower. FLOP-cutting ideas move the `300 W` cap on `sm_120`.

---

## 1. Universal wildcard moonshots

### W2-M1. ČECH-REPAIR

**Hook.** Independent samples are an open cover of one argument. The stalk of each sample is the deductive closure of its claims under a fixed Horn theory, and a global section can force an atom that plurality never picked. Works on any token generator, dense or MoE, because the input is text. The solver is the coboundary matrix of those closed stalks, not a vote, a verifier model, or another forward.

**Math.** Finite claim language: `eq(v, z)`, `lin(coeffs, b)`, `def(name, hash)`, `assert(id, bit)`. Horn rule set `R` is unit propagation plus the field axioms on the linear fragment (that fragment hands its rows to W2-M4). Sample `i` emits atom set `A_i`. Stalk `F(U_i) = cl_R(A_i)`.

Pairwise overlap language `L_{ij}` is the set of predicates mentioned by both stalks. Cocycle value `g_{ij} = F(U_i)|_{L_{ij}} Δ F(U_j)|_{L_{ij}}` (symmetric difference). Coboundary operator on 0-cochains `f = (S_i)` with `S_i ⊂ F(U_i)`:

```text
(δf)_{ij} = S_i|_{L_{ij}} Δ S_j|_{L_{ij}}
```

A global section is an atom set `S` with `cl_R(S) = S`, `S` agrees with every kept stalk on that stalk's overlap, and `δ` of the kept restrictions is `0`. Solver, exact at `N ≤ 8`: enumerate which subset of samples to drop (`2^8 = 256`), seed `S` with the equalizer of the kept stalks (atoms on which every keeper that mentions the variables agrees), close under `R`, reject the subset on contradiction. Among valid subsets pick the one that drops the fewest samples, tie-break by the largest closed `S`. The answer atom is read from `S` even when only a minority uttered it, and even when nobody uttered it if `R` derives it.

**Gain and cost.** Zero weights, zero KV, zero VRAM. Host work is `256` closures over a few dozen atoms, under `1 ms` per question. GPU cost is the `N = 4` samples you already pay for. Same on `sm_120` and `sm_121`. No power-cap effect. The win is accuracy at a fixed sample budget.

**30-minute kill.** `N = 4` samples, temperature `0.7`, 40 grade-school multi-step problems whose gold answer is a short integer, one GPU. Pass: accuracy `≥ plurality + 5` points, and on `≥ 5` problems the emitted answer differs from plurality and is correct. Kill otherwise. Negative control: permute atoms across samples before gluing. Repaired accuracy must fall to `≤ plurality`. If it does not, the closure is not load-bearing.

### W2-M2. PARISI-REMC

**Hook.** Concurrent requests are replicas of one Boltzmann problem. Swap their decode temperatures only inside a high-overlap pure state, using the Metropolis test of parallel tempering. Unrestricted swapping mixes unrelated tasks and is a different algorithm. Overlap is the Parisi `q` of last-layer residuals. Any architecture works. The replicas share no weights and no expert tables.

**Math.** Batch of `B = 8` live requests. After prefill, `h_a` is the L2-normalized last-layer residual at the last prompt token. Gram `G_{ab} = h_a · h_b`. Shared mode `u` is in `span{h_a}` and the coefficient vector is the top eigenvector of `G` (power iteration, `O(B^2 d)`). Overlap `q_{ab} = G_{ab}`.

Each replica carries inverse temperature `β_a` and running mean NLL `E_a`. Every `R = 16` tokens, pick the hottest edge with `q_{ab} ≥ 0.8` and propose swapping `β`. Accept with

```text
min(1, exp( (β_a − β_b) · (E_b − E_a) ))
```

This is the standard REMC ratio, restricted to the superlevel set of `q`. Replacement rule, separate from the swap: if a hot replica's prefix passes an exact checker (unit tests, or a determined variable from W2-M4), copy that prefix into the coldest replica and continue. Decode used for grading is the coldest replica only.

**Gain and cost.** Equal total token budget versus `B` independent temperatures. VRAM is `B` KV streams. At 8k tokens, one FP16 KV stream is `8×10^3 · 96 KiB = 750 MiB`. Eight streams are `6.0 GiB`, which fits `sm_120` (`96 GiB`) and `sm_121` (`128 GiB`) and does not fit a `16 GiB` card (`B ≤ 2` there, so the idea is a batch-slot trade, not a free lunch). Extra FLOPs scale as `B`. Under the `300 W` cap, wall-clock slows by about `B` unless replicas are sequential on one card. The thing being bought is pass rate per generated token, not tok/s.

**30-minute kill.** One GPU. Mixed batch: 4 replicas on coding task A, 4 on disjoint task B, same total tokens as 8 independent tempered runs. Pass: restricted exchange beats unrestricted exchange by `≥ 5` points of task success, and beats independent tempering by `≥ 5` points. Kill otherwise. Negative control: flip the sign inside the exponential. Success must drop. If the flipped test still wins, the accept step is not doing the work.

### W2-M3. E-TELEPORT

**Hook.** As code tokens arrive, congruence closure maintains the e-class of the expression under the cursor. When that class has a unique minimum-token representative that extends the committed prefix, the remaining tokens of that representative are appended with no forward pass. This is term rewriting on the decode cursor. It applies to every code-emitting model. The bytes saved are whole forced spans, not expert loads.

**Math.** Axioms, all Horn, applied online by Downey-Sethi-Tarjan congruence closure:

- `x + 0 → x`, `x * 1 → x`, `x * 0 → 0`, `x - x → 0`
- `(x + y) + z → x + (y + z)` when the parse already has both associations
- `x * 2 → x << 1` only inside a checked integer type and only when the shift is the cheaper spelling
- `x || true → true`, `x && false → false`, `!!x → x`

Each e-node stores token-cost `c(n)`, the length of its extract. Extract is the min-cost enode, memoized. Teleport fires when three conditions hold: the cursor node's e-class has a min-cost extract `t`, `t` extends the committed token prefix, and the unemitted suffix of `t` has length `≥ 2`. Those suffix tokens are appended and marked forced. The next model forward resumes after them. If a later forward's sampled token is incongruent to the class, roll back to the first forced token and forbid the teleport for that class (one rollback cap per span).

**Gain and cost.** A forced token costs `0` weight bytes and `0` attention bytes. If a fraction `φ` of code tokens is forced, decode tok/s on the code spans scales by `1/(1−φ)` and GPU energy on those spans scales by `(1−φ)`. At `φ = 0.12`, that is `1.136×` on the code span. Host cost is amortized near-constant per token for a few dozen axioms. VRAM unchanged. Identical on both chips. The `300 W` cap is relieved in proportion to skipped forwards.

**30-minute kill.** 50 short coding tasks, greedy, one GPU. Pass: `φ ≥ 0.12` of emitted tokens marked forced, and pass@1 drops by `≤ 1.0` point versus the same greedy decode with teleport off. Kill if `φ < 0.05` or pass@1 drops by `> 2` points. Negative control: delete the axiom table and keep the extractor. `φ` must fall to `0`. Any forced token without an axiom is a bug, and a bug kills the idea.

### W2-M4. SYZYGY-RREF

**Hook.** Linear constraints uttered by the model, or returned by tools, are rows of one matrix. The syzygy module is the integer kernel of that matrix, computed by exact rational RREF. A pivot `x_i = c` is emitted by the solver, and the model does not spend a forward on those digits. A row that reduces to `0 = 1` rewinds to the equation that wrote the bad pivot. Universal across models because the only interface is tokens plus tool text. No adapter weights.

**Math.** Variables are names seen so far. A row is `a · x = b` with `a ∈ Z^n`, `b ∈ Z`, stored in an augmented matrix over `Q`. Exact RREF by fraction-free Bareiss elimination (integer determinants, no float). Two row sources:

- a deterministic extractor for surface forms `a1*x1 + ... = b`, `offset + length <= size`, `numel = n0*n1` only after taking logs turns a product into a sum, and only when every factor is already an integer variable
- tool errors whose template is affine (`range`, `version mismatch`, `shape broadcast` when the broadcast equation is linear)

When a pivot becomes `x_i = c` and `c` is integral, the decoder, on entering the value span of `x_i`, appends the decimal tokens of `c` and skips forwards for those tokens. When a row reduces to `0 = 1`, the pivot journal names the source span that last updated the conflicting pivot. Rewind to the token before that span and mask the offending continuation once. Cap: one rewind per request in the kill test.

The nullspace basis is the syzygy module. If its dimension is `0` and a particular solution exists, every determined variable is filled. If dimension is `> 0`, no fill is emitted for free variables.

**Gain and cost.** Each filled integer of `d` digits skips `d` decode steps. Those steps move `0` of the `0.75 GB` active-bytes at `2 bpw`. VRAM unchanged. Host arithmetic is `O(n^3)` on `n ≤ 16` variables. Same on both GPUs. A wrong fill is worse than no fill, so the kill test treats one incorrect fill as fatal.

**30-minute kill.** 30 linear word problems with gold solutions in a `2×2` or `3×3` integer system, greedy, one GPU, plus 10 scripted tool traces that inject one affine contradiction. Pass: `≥ 90%` of determined variables are solver-filled, final-answer accuracy `≥ greedy + 10` points, zero incorrect fills, and on `≥ 8/10` traces the rewind lands within `±2` tokens of the injected bad argument. Kill on any incorrect fill, or if the accuracy gap is `< 5` points. Negative control: permute coefficients inside extracted rows before Bareiss. Accuracy must drop by `≥ 10` points. If it does not, the fills are not using the equations.

---

## 2. Ultra-small quant (`≤ 10–14 GiB`, sub-2 bpw)

### W2-Q1. HERMITIAN-A

**Hook.** Each length-64 tile is a coset of a Construction-A lattice built from a Hermitian algebraic-geometry code, not from a root lattice. The code is the evaluation code of the Hermitian curve, so the decoder is a curve decoder (Sakata / information-set), and the stored object is the message plus one scale. The same generator is a property of the curve, so one generator serves every open model and every expert of Qwen4. Sub-2 bpw comes from the code rate, not from a per-row scale cookbook.

**Math.** Hermitian curve over `F_{q^2}`, `q = 4`, affine model `y^4 + y = x^5` (the `q = 4` Hermitian function field). Length `n = 64` rational places. Genus `g = q(q−1)/2 = 6`. One-point code with pole order `m = 53`: dimension `k = m − g + 1 = 48`, designed distance `d ≥ n − m = 11`, unique-decode radius `5`. Alphabet `F_4`, so a symbol is `2` bits.

Construction A, prime-power form: identify `F_4` with `{0,1,2,3}` via a fixed table, and set `Λ = C + 4 Z^{64}`.

Quantize a tile `w ∈ R^{64}`:

```text
σ = rms(w)
z = round(α w / σ),   α = 2
c = information-set decode of (z mod 4) to C
λ = c + 4 · floor(z / 4) adjusted by the decoded coset
w_hat = (σ / α) · λ
```

Store the `k = 48` message symbols (`96` bits) and an FP8 scale shared by `32` tiles (`8/32` bits). Rate `= (96 + 0.25) / 64 = 1.504 bpw`.

Store: `GiB = 3.5e10 · 1.504 / 8 / 2^30 = 6.13 GiB` for all `35B` weights. The generator matrix is `k × n` over `F_4`, a few kilobytes, resident once. Active traffic `= 3.0e9 · 1.504 / 8 / 1e9 = 0.564 GB/token`. Roofline `3180 tok/s` on `sm_120`, `484 tok/s` on `sm_121`, versus `1195` and `182` at raw `4 bpw`.

Production decoder is Berlekamp-Massey-Sakata on the curve. The kill test does not need Sakata.

**30-minute kill.** Dump `500` real expert tiles of length `64` from one GPU forward. Decode each with `300` random information sets (solve the `48 × 48` system over `F_4`, re-encode, keep the closest lattice point). Pass: MSE `≤ 0.85 ×` the MSE of a uniform scalar quantizer at the same `1.504 bpw`, and a one-expert splice changes next-token KL by `≤ 0.02` nat on `32` prompts. Kill if either gate fails. Negative control: replace the Hermitian generator by a random `F_4` generator of the same `k` and run the same information-set decoder. Hermitian MSE must be `≤ 0.90 ×` the random-code MSE. If the random code matches it, the curve is not earning its keep.

### W2-Q2. COLD-SPAN

**Hook.** Inside one expert, the two highest-energy tiles of a stripe are rebuilt as quantized linear combinations of the other six, and those two tiles are not stored. Bits move onto the cold span. This is the opposite of spending the bit budget on the hottest rows. It uses only the expert matrix, so it applies to any MoE whose experts are stored as tiles, including Qwen4.

**Math.** Stripe `M ∈ R^{64 × 8}`, eight consecutive tiles of one expert, column `j` a tile. Let `a, b` be the two columns with largest `‖M_{:j}‖_2`. Those are frozen as the hot pair before the fit. Cold matrix `A ∈ R^{64 × 6}`. Least squares:

```text
λ* = argmin_λ ‖A λ − M_{:a}‖_2
μ* = argmin_μ ‖A μ − M_{:b}‖_2
```

Quantize each of the `6` coefficients to `16` levels (`4` bits), levels spaced on the max-norm of the unquantized coefficient vector. Reconstruct `A λ_q`, `A μ_q`.

Storage: `6/8` of the tiles at a base rate `r_0`, plus `2 · 6 · 4 = 48` bits of coefficients per stripe of `8 · 64 = 512` dims (`0.094 bpw`). Set `r_0 = 1.60`. Average rate `= (6/8)·1.60 + 0.094 = 1.294 bpw`.

Store: `GiB = 3.5e10 · 1.294 / 8 / 2^30 = 5.27 GiB`. Active traffic `0.485 GB/token`. Roofline `3695 tok/s` on `sm_120`, `563 tok/s` on `sm_121`.

If the cosine gate fails on a stripe, that stripe falls back to storing all `8` tiles at `r_0` (`1.60 bpw`). Fallback is per stripe, recorded by one bit. It does not hide the failure: the kill test counts fallbacks, and too many fail the idea.

**30-minute kill.** `200` stripes from real Qwen-class experts, one GPU dump. Hot pair fixed by energy, no search. Pass: mean cosine of the two rebuilt hot tiles `≥ 0.92`, and fallback rate `≤ 25%`. Kill otherwise. Then splice one fully quantized expert into a forward: `32` prompts, KL `≤ 0.02` nat versus the unquantized expert, else kill. Negative control: rebuild the hot tiles from a random `64 × 6` matrix with the same coefficient budget. Cosine must fall below `0.50`. If it does not, the measured cosine is an artifact of the scale.

---

## 3. Zero-drift

### W2-Z1. COSTATE-R1

**Hook.** Quantization drift at layer `l` is a vector `δ_l` sitting on the residual. The minimum-norm rank-1 control that cancels it, in the column space of the layer input, is the first singular component of the cross-covariance. One application per layer, two stored vectors. Any transformer with a residual stream can host it, dense or MoE. Calibration is a batch of FP16-versus-quant forwards. Inference adds a rank-1 update and does not run FP16.

**Math.** On calibration tokens `x`, let `h_l(x)` be the quantized residual entering the correction and `δ_l(x) = h_l^{fp}(x) − h_l^{q}(x)`. Matrices `H` (rows `h_l`) and `D` (rows `δ_l`). Cross-covariance solution:

```text
C_{hh} = H^T H + ε I,    ε = 10^{-3} tr(H^T H)/d
C_{δh} = D^T H
B = C_{δh} C_{hh}^{-1}
B ≈ σ u v^T     (rank-1 SVD, top component only)
```

Control `u_l(h) = (v^T h) · (σ u)`. Store `v` and `σ u`, two vectors in FP16. Bytes: `2 · 48 · 2048 · 2 = 393216 B = 384 KiB` for the whole model.

Apply after layer `l`, before the next RMSNorm: `h ← h + u_l(h)`. No per-token FP16 pass. The rank-1 form is token-conditional. A constant bias is the baseline the kill test has to beat, and beating it is the claim.

**Gain and cost.** `384 KiB` VRAM. Extra FLOPs per token `2 · L · d = 1.97×10^5`, which is `~10^{-4}` of one active MoE token (`~6×10^9` FLOPs). Invisible next to `0.75 GB` of weight traffic. Same cost on both chips. The target is `n_10 → 0` and `KLD_net → 0` on the calibrated distribution, with the kill threshold set at a hard fraction of the uncorrected gap.

**30-minute kill.** Quantize one block the way the current build already does. Calibrate `a, σu` on `32` prompts. Evaluate on `32` held-out prompts, one GPU. Let `K_0` be the KL of uncorrected quant versus FP16, `K_1` the KL with the rank-1 control, `K_b` the KL with the mean-`δ` bias instead. Pass: `K_1 ≤ 0.5 K_0` and `K_1 ≤ 0.7 K_b`, and the fraction of positions whose top-10 set differs from FP16 drops by `≥ 30%` relative. Kill otherwise. Negative control: flip the sign of `σ u`. `K` must rise above `K_0`. If the flipped control also reduces KL, the fit is noise.

### W2-Z2. LIL-STOP

**Hook.** The direction of the residual is treated as a trajectory whose martingale part obeys a self-normalized bound. Quantization adds a drift. The first time the self-normalized statistic crosses a threshold frozen from FP16 calibration, subtract the accumulated innovation once and never again on that token. One shot is the whole method. A per-layer projection would be a different algorithm and is out of spec. Any residual network can run it. The threshold is a property of the FP16 model, measured once.

**Math.** Direction `r_l = h_l / ‖h_l‖_2`. Innovation `ι_l = r_l − r_{l−1}`. Cumulative sum `S_L = Σ_{l=1}^{L} ι_l`. Self-normalized statistic

```text
Z_L = ‖S_L‖_2^2 / Σ_{l=1}^{L} ‖ι_l‖_2^2
```

Calibrate `τ` as the `0.99` quantile of `Z_L` on `50` FP16 prompts. Freeze `τ`. At inference, only the quantized model runs. Let `τ* = min{ L : Z_L > τ }`. If `τ*` exists, apply once

```text
h ← h − ‖h‖_2 · S_{τ*}
```

then stop accumulating for that token. If `τ*` never hits, apply nothing. Bound the subtraction so it cannot change the norm by more than the norm itself (if `‖S‖_2 > 1`, scale `S` to unit length before subtracting). That cap keeps one bad statistic from launching the residual.

**Gain and cost.** Stored state is `τ` (one float) plus the running sum (`d` floats, live, not a new weight). No VRAM weight. Compute is `O(L d)` per token, again `~10^{-4}` of the MoE FLOPs. Bandwidth unchanged, so this idea does not claim tok/s. It claims a cut in drift on the prompts where the statistic fires, and silence on prompts where it does not.

**30-minute kill.** Same quantized block as W2-Z1. Pass: the trigger fires on `≥ 30%` of `50` quantized math prompts, on those prompts KL versus FP16 falls by `≥ 40%` relative, top-10 mismatch falls by `≥ 20%` relative, and the trigger fires on `≤ 5%` of the FP16 prompts used as a check set (the check set is not the calibration set). Kill if the FP16 fire rate exceeds `5%`, or if the KL drop on fired prompts is `< 20%`. Negative control: apply the subtraction on every layer, ignoring `τ`. That per-layer version must lose at least `10%` relative KL to the one-shot rule on the fired set. If the per-layer version wins, this idea has collapsed into a clamp and is killed.

---

## 4. Decode speed

### W2-S1. PH-CHAIN

**Hook.** Expert blobs are basic blocks. Pettis-Hansen chain clustering lays them out in address order of the hottest layer-to-layer transitions, so a token that follows the modal path streams one contiguous span. The win is burst efficiency and fewer row activations, not a change in which experts run. Any MoE with a stable transition graph qualifies, Qwen4 included. Dense models have no expert graph, so this idea does not claim a dense-model speedup.

**Math.** From a router trace, `c_l(i, j)` counts tokens whose expert at layer `l` is `i` and at layer `l+1` is `j`. Blobs start as singleton chains. Score of merging the chain ending at `i` with the chain starting at `j` is `Σ_l c_l(i, j)`. Repeatedly merge the maximum-score pair. Stop when the best score is `< 0.01` of all transitions. Emit the chains as contiguous HBM spans. One `uint16` table per layer maps expert id to `(span_id, offset)`.

Bytes per expert at `2 bpw`: three matrices, `3 · m · d · 2 / 8 = 3 · 768 · 2048 · 0.25 = 1.18 MB`. A top-8 step that stays inside one chain reads `8 · 1.18 MB = 9.44 MB` sequentially per layer.

Traffic model used only to size the hypothesis, not as a result: expert loads are about `60%` of active bytes (attention and shared projections are the rest). If the sequential layout delivers `ρ = 1.35×` the effective GB/s of the gather layout on that `60%`, end-to-end multiplier is

```text
1 / (0.40 + 0.60/ρ) = 1 / (0.40 + 0.444) = 1.185×
```

At the `2 bpw` roofline that is `2389 → 2830 tok/s` on `sm_120` and `364 → 431 tok/s` on `sm_121`, and only if the measured `ρ` is real. Random gathers tax `sm_121` harder. The idea is allowed to pass on one chip and fail on the other.

**30-minute kill.** Capture router ids for `20k` tokens (one GPU, batched prefill is fine). Build the chains offline in seconds. Kernel: read the recorded expert-id sequence two ways, gather from the old layout versus stream from the chain layout, same byte count. Pass on a chip if effective GB/s rises by `≥ 1.35×`. Kill the chip if the ratio is `< 1.15×`. Kill the idea if both chips are `< 1.15×`. Negative control: shuffle the chain order and keep contiguity. The shuffled contiguous layout must lose at least half the gain. If shuffle matches the clustered chains, clustering is not the cause (plain contiguity is), and the idea is killed in favor of "allocate experts in one arena," which is a smaller change.

### W2-S2. MARGIN-ABORT

**Hook.** A GEMV suffix that cannot flip the next greedy decision is not loaded. The bound is suffix-L1 of the unread weights times a Lipschitz constant of the downstream stack, compared with a causal margin taken from the previous token. Fail closed: a suffix that fails the test is loaded in full. This applies to every GEMV, so dense models and MoE experts both qualify. The decision being protected is the next greedy token or the next router top-k, and the certificate is checked by shadowing.

**Math.** Static tile order per row-block: tiles sorted by descending L1 mass, permutation stored once per row-block (`n_tiles` bytes of index). After finishing tile `t`, for each row `i` in the block the exact suffix mass `B_i(t) = Σ_{j > t} |W_{ij}|` is replaced by the stored scalar `b_t = max_i B_i(t)` at tile boundaries only (one FP16 per tile per row-block, not per row). Remainder:

```text
R = b_t · ‖x_{future}‖_∞
```

Downstream Lipschitz under RMSNorm, calibrated once: each SwiGLU block is Lipschitz on the ball the RMS ball actually hits. Per layer, `L_l = max|SiLU'| · ‖W‖_∞` on that ball, one FP16. Downstream of layer `l` is `L_{>l} = Π_{p>l} L_p`.

Previous-token margin `m_{prev}` is the gap between the decision logit and the first logit outside the chosen set (top-1 gap, or the gap between k-th and (k+1)-th router logit). Abort the unread tiles when

```text
R · L_{>l} < m_{prev} / 2
```

If `m_{prev}` is `0`, do not abort. Shadow rule during the kill test: also run the full GEMV and compare greedy tokens. Production drops the shadow only after the kill test passes. One mismatch kills the idea. There is no softened match.

**Gain and cost.** Extra stored scalars: tile suffix bounds. For `64`-wide tiles and `~3×10^9` active params, tile count is about `3×10^9 / 64 ≈ 4.7×10^7` if applied to every active weight, which at `2` bytes is `94 MB`. Apply only to expert `W_down` (one of the three expert matrices, `~1/3` of expert bytes, and expert bytes are `~60%` of active): about `19 MB`. Fits. The comparison itself is a few FLOPs per tile.

If a fraction `ψ` of expert `W_down` bytes is skipped, expert traffic drops by `ψ/3`. With experts at `60%` of active bytes, the multiplier is

```text
1 / (1 − 0.60 · ψ/3) = 1 / (1 − 0.20 ψ)
```

At `ψ = 0.20`, multiplier `1.042×` (`2389 → 2489 tok/s` on `sm_120`, `364 → 379` on `sm_121`). Small, and only worth taking if the certificate is exact. A larger `ψ` scales the same formula. The `300 W` cap moves down with the skipped FLOPs.

**30-minute kill.** Instrument one expert layer, `128` decode tokens, shadow on, one GPU. Pass: greedy tokens identical including router top-8, and `ψ ≥ 0.20` on `W_down`. Kill on any token mismatch, or if `ψ < 0.20`. Negative control: replace `m_{prev}/2` by `m_{prev} · 2` (abort four times more eagerly). A mismatch must appear. If the looser bound still matches every token, the test is not stressing the certificate.

---

## 5. Prefill speed

Prefill reads each active weight once and reuses it across the token batch, so the `273 GB/s` wall is not the first-order limit. Attention score FLOPs and KV reads are. `sm_120` is power-limited at `300 W`, so a FLOP cut raises tokens per joule. `sm_121` feels the KV-byte cut more.

### W2-P1. HULL-KILL

**Hook.** A key block is wrapped in a convex outer approximation. The max dot product of a query against the block is `≤` the max against the wrapper. If that upper bound cannot move softmax mass by more than `ε`, the block's score GEMM is skipped and the error on the attention output is bounded. Blocks that fail the test are computed in full. Any attention block, dense or MoE, uses the same wrapper. Nothing is approximated inside a block that is actually computed.

**Math.** Key block `K ∈ R^{B × d_h}`, `B = 128`, `d_h = 128`. Outer approximation, computed once per block and reused across the query batch:

- axis-aligned box: `ℓ_c = min_i K_{ic}`, `u_c = max_i K_{ic}`
- one slab from a single power iteration on the centered block: center `c`, unit vector `p`, half-width `ρ = max_i |p · (k_i − c)|`

For a query `q`,

```text
U_box(q)  = Σ_c max(q_c ℓ_c, q_c u_c)
U_slab(q) = q·c + |q·p| ρ + Σ_c max(q_c, 0)(u_c − c_c)   [box residual kept]
U(q) = min(U_box(q), q·c + ‖q‖_2 R)
```

with `R` the radius of a bounding sphere (one extra scalar, cheap and valid). `U(q)` is a true upper bound on `max_i q·k_i`.

Let `m` be the running max logit of blocks already accepted, `Z` their exp-sum, `B` the block length. The block's total exp-mass is `≤ B exp(U − m)`. Skip when

```text
B exp(U − m) ≤ ε Z
```

Then the skipped mass over the kept mass is `≤ ε`, and the total-variation distance between the full softmax and the truncated softmax is `≤ ε/(1+ε) ≤ ε`. With `‖v‖_2 ≤ R_v` on the block values,

```text
‖attn_full − attn_trunc‖_2 ≤ 2 ε R_v
```

`ε = 2^{-8}` for the kill test. Wrapper cost is `O(B d_h)` per key block, about `1/128` of one query-block GEMM of the same shape, paid once.

**Gain and cost.** If a fraction `f` of key blocks is skipped, score-GEMM FLOPs and the KV bytes of those blocks scale by `(1−f)`. At long context, where the score GEMM is at least half of prefill time, end-to-end is at best

```text
1 / (0.5 + 0.5(1−f)) = 1 / (1 − 0.5 f)
```

At `f = 0.30`, that is `1.176×`. This is a contribution toward `25k–50k` on `sm_120` and `8k–15k` on `sm_121`, not a claim that the baseline already sits just below those bands. KV-byte savings matter more on `sm_121`. FLOP savings matter more under `300 W`. Wrapper storage: per key block, `2 d_h + a few` FP16 scalars. At `128`-token blocks and `4M` context, block count per layer per KV head is `4×10^6 / 128 = 31250`, times `4` heads times `48` layers times `~260` FP16 values `≈ 48 · 4 · 31250 · 520 B ≈ 3.1 GiB` if materialized for the whole `4M`. At the `128k` kill length it is `1/32` of that, `~100 MiB`. Build wrappers for the blocks you actually test. Do not prebuild `4M` of them unless that block survived W2-C1.

**30-minute kill.** One prefill, `8192` tokens, one layer, greedy decode of `32` continuation tokens with and without skips, one GPU. Pass: `f ≥ 0.25` of key-block GEMMs skipped and the `32` greedy tokens identical. Kill on any token mismatch, or if `f < 0.25`. Negative control: set `ε = 1`. The token mismatch count must become nonzero, or `f` must jump above `0.90` while KL of the attention output exceeds `10^{-2}`. If `ε = 1` still matches every token and barely skips, the bound is not active and the idea is killed.

### W2-P2. MAXVOL-ID

**Hook.** The token batch at a layer is a matrix. An interpolative decomposition keeps the `r` rows of maximum volume and expresses every other row as a coefficient vector against them. The expert (or dense) GEMM runs on `r` rows, then a thin multiply scatters the result. If the reconstruction error on a holdout exceeds the gate, that layer runs the full GEMM. Fail closed. Any batched linear map qualifies, so dense MLP and MoE experts both qualify. The router is unchanged.

**Math.** Activation `X ∈ R^{n × d}` at the MLP input of one layer. Cheap pretest: project with a fixed `8 × d` Gaussian, row-hash the `8`-vectors to `16` bits, let `u` be the number of unique hashes. If `u/n > 0.85`, skip the decomposition and run the full GEMM.

Otherwise row-ID via maxvol (Goreinov-Tyrtyshnikov): index set `J`, `|J| = r`, submatrix maximum volume, coefficient matrix `T ∈ R^{n × r}` with entries bounded by `1` in exact arithmetic, and

```text
X ≈ T X_{J,:}
X W ≈ T (X_{J,:} W)
```

The fat GEMM is `r × d` by `d × m` instead of `n × d` by `d × m`. Holdout: `32` rows not in `J`. Accept the layer only if `r/n ≤ 0.70` and `‖X_{hold} − T_{hold} X_J‖_F / ‖X_{hold}‖_F ≤ 10^{-2}`.

FLOP scale on an accepted layer is `r/n` for the GEMM, plus `n · r · m` for the scatter, which is smaller than the saved `(n−r) · d · m` term when `r/n ≤ 0.70` and `d` is the contracted dimension (`d = 2048`, `m = 768` for an expert; the inequality holds).

**Gain and cost.** Let `α` be the fraction of layers accepted and `ρ_bar` their average `r/n`. MLP FLOPs scale by `(1−α) + α ρ_bar`. At `α = 0.25`, `ρ_bar = 0.60`, MLP FLOPs scale by `0.90`. If MLP is half of prefill, end-to-end is about `1.05×`, and the kill test therefore demands a larger `α` before this is interesting: pass requires `≥ 15%` fewer MLP FLOPs, i.e. `α(1−ρ_bar) ≥ 0.15`. Example that passes: `α = 0.40`, `ρ_bar = 0.60`. Tokens per joule on the `300 W` cap move with that FLOP cut. `sm_121` also saves the activation bytes of the dropped rows. VRAM: `T` is `n × r` and lives for one layer, then dies. At `n = 8192`, `r = 0.6 n`, `T` in FP16 is `8192 · 4915 · 2 ≈ 80 MB`, transient.

This does not by itself deliver `25k–50k tok/s`. It delivers the measured FLOP fraction, and the tok/s delta is what the kill test records.

**30-minute kill.** One real `4096`-token prefill, all layers, one GPU, greedy continuation `32` tokens. Pass: MLP FLOP proxy down by `≥ 15%`, holdout gate respected on every accepted layer, greedy tokens identical to the full prefill. Kill if the FLOP cut is `< 15%` or any greedy token differs. Negative control: force-accept every layer with `r = ⌊0.3 n⌋` and the holdout gate ignored. A token mismatch must appear. If `30%` rank still matches every greedy token on this prompt, the prompt is too easy and the test is rerun on a code prompt before any pass is counted. A pass on only the easy prompt is a kill.

---

## 6. Extreme long context

### W2-C1. BWT-CONE

**Hook.** The `4M` context is stored as an FM-index of its token ids. A needle question is answered by backward search for the rarest n-gram of the question, then a normal forward on the located window only. The KV that is materialized is that window plus the question, not the `4M`. This is exact on lexical needles and is not a semantic retriever. Any tokenizer works. Paraphrase needles are out of scope for this idea.

**Math.** Token stream `s[0..n)`, `n = 4×10^6`, alphabet size `σ ≈ 1.5×10^5`. FM-index: Burrows-Wheeler `L`, `C` array, wavelet tree for `rank`, suffix-array samples every `32` positions for `locate`. Backward search for pattern `P` of length `m` returns an SA-interval in `O(m log σ)` rank queries. Frequency of `P` is the interval width.

At question time, over n-grams of the question with `m = 8` (fall back to `6`, then `4` if every interval is empty):

```text
probe = argmin frequency(P)
hits  = locate(probe), capped at 4
window = 128 tokens on each side of each hit
```

Rebuild a prompt that is the concatenation of those windows and the question. Run the ordinary model on it. No second index, no key vectors, no hash of `K`.

Storage, worst case with weak compression: wavelet tree `≤ n · 18` bits `≈ 9 MB` at `4M` tokens, plus SA samples `n/32 · 4 B = 0.5 MB`. Call it `< 32 MB` with overhead. Materialized KV: `4` windows `· 256` tokens `· 96 KiB = 96 MiB`, plus the question. Peak extra VRAM `< 0.5 GiB` versus `366 GiB` for full FP16 KV at `4M`.

Ingest cost is the BWT build, linear in `n`, host-side, a few seconds at `4M` with a standard suffix-array library. It is not a GPU prefill. Recompute cost is a prefill of `≤ 1024` tokens.

**Gain and cost.** `4M` lexical context in `< 0.5 GiB` on both chips and on a `16 GiB` card (weights at `1.50 bpw` are `6.1 GiB` from W2-Q1, plus this index, plus the small window). `sm_120` and `sm_121` see the same VRAM number. The `300 W` cap is only touched during the short recompute. The idea does not accelerate a `4M` attention pass. It deletes that pass for lexical needles.

**30-minute kill.** Build the index on a `128k` context (the `4M` byte formula is the same test at `32×` the length; `128k` fits a 30-minute forward). Plant `20` exact lexical needles. Pass: `≥ 19/20` answers match a full-context forward of the same model, and peak KV bytes `≤ 2%` of the full-context KV. Kill if fewer than `19/20` match, or if the located window does not contain the needle (locate bug). Negative control: reverse the probe n-gram before search. Accuracy must fall below `50%`. If it does not, the model is answering from the question text alone and the index is not in the loop.

### W2-C2. LIFT-KV

**Hook.** After a uniform per-channel quantization to int16, K and V are integer signals along the context axis. The LeGall `5/3` lifting scheme is an exact bijection on those integers. Store the coarse band plus the nonzero detail coefficients. Invert only the dependency cone of the window you need. Any KV cache can be lifted this way. The only loss is the initial int16 quant, and the lifting step itself has zero error on that integer stream.

**Math.** Per channel, per head, per layer, after dividing by a per-channel FP16 scale and rounding to int16:

```text
split even/odd
d_i = odd_i − floor((even_i + even_{i+1}) / 2)
s_i = even_i + floor((d_{i−1} + d_i) / 4)
```

Recurse on `s` for `L = ⌊log2 n⌋` levels. Inverse is the same steps reversed and is exact in integer arithmetic: max abs error versus the int16 stream is `0`.

Encode `d` as `(position, value)` pairs wherever `d ≠ 0`, plus the coarsest `s`. Random access to a window `[t, t+W)`: the `5/3` stencil reaches `2` samples past each end per level, so the cone width is `W + 2^{ℓ+1}` at a level that still has dense coefficients, and it collapses toward `W + O(ℓ)` when fine levels are sparse. Bytes touched are the bytes of that cone, which the kill test measures. Do not claim `O(log n)` until the measurement says so.

Fit sketch, FP16 KV at `4M` is `366 GiB`. Int16 is the same `366 GiB` before sparsity (int16 equals FP16 in width). An `8×` detail sparsity plus a coarse band of `n/2^L` brings the store to about `366/8 ≈ 46 GiB`, which fits `sm_120` and `sm_121` and misses a `24 GiB` card. A `16×` sparsity hits `~23 GiB`. Consumer `16 GiB` needs `≥ 24×` or a shorter context. The kill test exists to measure the real sparsity instead of assuming it. `512k` FP16 KV is `366/8 = 45.8 GiB`, so `8×` lifting puts `512k` near `6 GiB`, which fits next to a `6 GiB` weight store.

On-the-fly inverse is integer ALU, not tensor-core work. It trades ALU for KV bytes. That trade favors `sm_121` (`273 GB/s`). On `sm_120` it is worth doing only while the KV stream would have been a measurable share of `1792 GB/s`. At batch-1 decode the weight stream dominates, so LIFT-KV's decode win shows up when the context, not the weights, is the byte hog (long context, small active model, or a consumer card that cannot hold the cache).

**30-minute kill.** Dump one layer's K from a real `32k` prefill, one GPU. Quantize to int16 with a per-channel scale, lift, invert. Pass: max abs error versus the int16 stream is `0`, stored bytes `≤ 1/8` of the int16 bytes, and reconstructing a random `128`-token window reads `≤ 1/20` of the full lifted store. Kill if the byte ratio is `> 1/2` (details are dense) or if inversion error is nonzero. Negative control: shuffle the time axis before lifting, then restore positions after. The shuffled stream must store at least `4×` more detail bytes than the real stream. If shuffle compresses as well, the context axis is not smooth and the idea is killed.

---

## Stack note

These fourteen do not have to ship together. Two compositions are well-defined and the rest are independent.

- Weights: W2-Q1 at `1.504 bpw` is `6.13 GiB`. W2-Q2 at `1.294 bpw` is `5.27 GiB`. Pick one. Both sit inside `10–14 GiB` with a `512k` cache only if W2-C2 actually clears its `8×` gate (`~6 GiB` at `512k`).
- `4M` lexical needles: W2-C1, `< 0.5 GiB`, plus whichever weight store, fits a `16 GiB` card. W2-C1 does not cover paraphrase needles.
- Drift controls W2-Z1 and W2-Z2 stack on top of either quant. Z1 is a stored rank-1. Z2 is one optional subtraction. Neither changes the byte roofline.
- Decode layout W2-S1 and abort W2-S2 stack. Their multipliers multiply only on the byte regions each one touches. They do not multiply as `1.185 × 1.042` on the whole token unless the kill tests showed those regions are disjoint, which they are (layout is address order, abort is a suffix of `W_down`).
- Moonshots W2-M1 through W2-M4 add no VRAM and do not change a roofline number.