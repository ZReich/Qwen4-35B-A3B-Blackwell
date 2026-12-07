Fourteen untested hypotheses. Screened by mechanism against the full exclusion list. No silicon was run. Every speed below is a design point. `1x` is single-stream.

Baselines used throughout: `sm_120` `1x` C1 `303.45` tok/s at `<= 300 W`; `sm_121` `1x` C1 `68.55`; Spark `P1-B0` `73.16` at Hard-20 `18/20`; `<= 24 GiB` `1x` `328.21` with `GDN_QUANT=mxfp8` at Hard-20 `17/20`. Streaming cost at peak: `0.599 ms/GiB` on `sm_120` (`1,792 GB/s`) and `3.933 ms/GiB` on `sm_121` (`273 GB/s`), with `1 GiB = 2^30` bytes.

## 1. Far-Out Universal Wildcard Moonshots

### W12-U01 · ROTOR-SETTLE
**Plain-English Hook.** A temperature sample wastes draws by revisiting the same child. A Propp rotor at each high-entropy fork walks the children in a fixed cycle, so equal GPU token budget covers more distinct proofs. Distinct from `QMC-GUMBEL`, `CFTP-POWER`, and `REPLICA-SWAP`: one walk, no RNG, no extra batch.

**Exact Math / Kernel / Data Structure / Algorithm.** Greedy `1x` is untouched. On a sampled agent trace, a state `v` is a fork when the top-16 softmax entropy exceeds `2` bits. Its children are those `16` tokens in fixed logit order. The rotor is a `uint4` index `r(v)`. The walk exits through child `r(v)`, then `r(v) <- r(v)+1 mod k(v)`. Holroyd–Propp: on the Eulerian digraph of these forks, exit counts after `T` visits to `v` differ from `T/k(v)` by at most `1`, and the occupation measure converges to the same harmonic measure as the temperature chain with zero multinomial variance. Storage is one nibble per visited fork. At `400` forks per trace that is `200 B`, resident in host RAM, copied nowhere onto the MoE path. `B=1`. The GPU still decodes one token at a time. The rotor only chooses which token.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` C1 stays `303.45` tok/s on `sm_120` and `68.55` on `sm_121`. Hard-20 stays on the greedy path. Agentic design point: `+15%` distinct-correct traces at a fixed token budget versus temperature `0.7` best-of-8 run sequentially. Extra HBM: `0`. Extra joules: `0` GPU. Host state `< 1 KiB`.

**Honest `<30m` GPU Falsification / Kill Test.** Thirty-two hard problems, equal generated-token budget, rotor walk versus sequential temperature `0.7` best-of-8. **PASS:** rotor unique-correct count `>= 1.15×` the temperature arm, duplicate-child fraction `< 5%`, greedy Hard-20 unchanged at `19/20`. **KILL:** rotor unique-correct `< 1.05×`, or `> 20%` of fork visits collapse to the greedy child (rotors never turn), or any extra GPU bytes on the MoE path.

### W12-U02 · TUTTE-RANK
**Plain-English Hook.** When the model claims "these `2n` objects pair perfectly," one skew determinant over a prime field certifies the claim before any further decode. Distinct from `W10-U03` (Lindström–Gessel–Viennot counts non-intersecting paths): Tutte's matrix certifies a general graph matching.

**Exact Math / Kernel / Data Structure / Algorithm.** Parse an undirected graph `G=(V,E)` with `n=|V|<=48` from the emitted pairing. Orient each undirected edge once. The Tutte matrix is skew-symmetric, `T_ij = z_{ij}` if `(i,j)` is the orientation, `T_ji = -z_{ij}`, else `0`. Draw `z_{ij}` uniformly from `GF(p)`, `p=2147483647`. Lovász: `G` has a perfect matching if and only if `det(T) != 0`, except with probability `<= n/p < 3×10^{-8}` when a matching exists. Compute `det` by Gaussian elimination, `O(n^3) <= 1.2×10^5` field ops, `< 2 ms` on the host, overlapped with the next GPU token. If `det=0`, replace the claim span with a fixed rejection phrase and do not launch the continuation the claim would have caused. If the parse is ambiguous, skip the test and leave the model untouched.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` C1 stays `303.45 / 68.55`. Design point on pairing-heavy agent traces: `8–15%` fewer generated tokens where `>= 1` impossible matching is caught per trace, which is `+9–18%` correct pairings per GPU-second at `B=1`. Extra VRAM `0`. Extra FLOPs are host-side.

**Honest `<30m` GPU Falsification / Kill Test.** Forty prompts, `20` with a planted perfect matching and `20` with one edge deletion that destroys every perfect matching. **PASS:** `20/20` impossibilities rejected before the following sentence is decoded, `<= 1/20` false rejects, host `p95 < 5 ms`, token overhead `< 2%`. **KILL:** detection `< 18/20`, false rejects `> 2/20`, or `p95 > 20 ms`.

### W12-U03 · BUCHBERGER-CUT
**Plain-English Hook.** A false polynomial identity is rejected by a degree-bounded Gröbner remainder instead of by another full forward. Distinct from `SYZYGY-RREF` (linear integer rows) and from `STURM-PRS` (one univariate): this is a multivariate ideal membership test.

**Exact Math / Kernel / Data Structure / Algorithm.** Parse equations as polynomials in `Q[x_1..x_n]`, `n<=6`, total degree `<= 3`, coefficients integers with `|c|<=10^6`. Compute a degrevlex Gröbner basis with Buchberger's criterion, sugar strategy, and a hard stop at S-pair degree `5` or `200` S-pairs or `20 ms`. Reduce the claimed polynomial `f` by the basis. Reject the claim when the remainder is nonzero. If `1` reduces to `0`, the premises are inconsistent; reject the premise span. On any stop condition, fall through to unmodified decode. That fall-through preserves answers and only gives up the savings. It is not a silent accept.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` C1 stays `303.45 / 68.55`. On algebra traces where `>= 30%` of answer tokens sit inside rejected claims, design point is `+20%` correct final lines per GPU-second, because the rejected span is not extended. Extra GPU bytes: `0`. Host working set `< 8 MiB` per claim, freed after the test.

**Honest `<30m` GPU Falsification / Kill Test.** Thirty planted problems: `15` true ideal members and `15` false claims, degrees `1–3`, `n<=5`. **PASS:** `>= 14/15` true members reduce to `0`, `>= 12/15` false claims get nonzero remainder, fall-through `<= 20%`, host `p95 < 20 ms`, Hard-20 greedy unchanged. **KILL:** true-member rejects `> 2/15` (parser or monomial-order bug), false-claim misses `> 5/15`, or `p95 > 50 ms`.

### W12-U04 · CUTOFF-HALT
**Plain-English Hook.** A repetitive loop is a Markov chain that has already mixed. Past the cutoff window, more samples do not move the answer, so the walker halts. Distinct from `W1-12` answer-mass and from `CHAO1-STOP`: the trigger is a sharp spectral-gap window, not remaining mass or unseen species.

**Exact Math / Kernel / Data Structure / Algorithm.** Lump the last `256` emitted tokens into `64` states by the top byte of a fixed `FNV-1a` of the token id. Estimate the row-stochastic matrix `P` with add-`1` smoothing. Let `π` be its stationary distribution (one `64`-dimensional solve). Estimate `λ₂` by `20` power iterations on `P - 1πᵀ`. Define
\[
t_{\mathrm{mix}}(\varepsilon)=\frac{\log(1/\varepsilon)}{1-\lambda_2}.
\]
Declare cutoff when `t_mix(0.25) - t_mix(0.75) <= 0.15 · t_mix(0.25)` and the current run length already exceeds `t_mix(0.25)`. On cutoff, force one phase-break token from a fixed list (`"\n\n"`, then a tool boundary if the grammar allows) and clear the count matrix. Counts are `64×64` `uint16`, `8 KiB` host memory. Greedy low-entropy decode never arms the test.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` C1 stays `303.45 / 68.55` because C1 greedy entropy stays under the arming threshold. Design point: degenerate loops halt within `64` tokens instead of running to the cap, recovering `30–60%` of loop tokens on failure traces. GPU bytes added: `0`. Power unchanged.

**Honest `<30m` GPU Falsification / Kill Test.** Twenty prompts that visibly loop and twenty that solve cleanly, `256` token cap. **PASS:** cutoff fires on `>= 14/20` loops with mean wasted tail `<= 64` tokens, fires on `<= 2/20` clean solves, Hard-20 `>= 19/20`. **KILL:** `λ₂ > 0.995` on `>= 10/20` clean solves (the gap never opens), or clean false positives `> 4/20`, or loop detection `< 8/20`.

## 2. Radical Quantization & Ultra-Small Sizing Moonshots

### W12-Q01 · ALON-NAOR-CUT
**Plain-English Hook.** Scalar MSE does not control the subset sums a router actually fires. Thirty-two combinatorial cuts cancel the worst subset bias, and a `1`-bit residual carries the rest, near `1.06 bpw`. Distinct from Frobenius SVD, `LOVETT-MEKA`, and trellis QTIP: the subtracted atoms are `±1` cut vectors from the Frieze–Kannan decomposition.

**Exact Math / Kernel / Data Structure / Algorithm.** For an expert matrix `A ∈ R^{m×n}`, the cut norm is
\[
\|A\|_C=\max_{x\in\{\pm1\}^m,\,y\in\{\pm1\}^n}|x^{\mathsf T} A y|.
\]
Greedy cut decomposition, `s<=32`: alternate `6` coordinate sweeps `x_i <- sign((A y)_i)`, `y_j <- sign((Aᵀ x)_j)`, set `λ = xᵀ A y / (m n)`, subtract `λ x yᵀ`, repeat. Stop early if the new `|λ|` is `< 2%` of the first. Store each `x,y` as bits and each `λ` as `FP16`. Residual `R` is stored as a sign bit plus one `FP8` row scale `s_i = mean_j |R_ij|`. Reconstruction
\[
\hat A_{ij}=s_i\,\mathrm{sign}_{ij}+\sum_{t=1}^{s}\lambda_t x_{t,i} y_{t,j}.
\]
Runtime is a `±1` GEMV plus `s` rank-`1` updates. No `CB_MCG` folding. No rank-`256` hash table.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Rate `1 + 8/128 + 32(m+n)/(m n)` bpw. At `m=n=2048` that is `1.0625 bpw`. Body `22.11 × (1.0625/2.633) = 8.92 GiB`, inside an `8–16 GiB` envelope. `1x` design, weight-byte fraction `0.46` as in `qmmf`: time ratio `0.54 + 0.46×(1.0625/8) = 0.601` versus FP8, so `303.45/0.601 = 505` tok/s on `sm_120` if the `±1` GEMV holds `>= 70%` of peak `1,792 GB/s`. Spark design versus a `4 bpw` body: `73.16 × 1/(0.40+0.60×1.0625/4) = 131` tok/s if `P1-B0` expert bytes are `60%` of the step. Both numbers die if residual energy stays high. Extra VRAM beyond the body: `0`. Watts: the kernel is bandwidth-bound, so joules per token fall with the bytes inside the `300 W` cap.

**Honest `<30m` GPU Falsification / Kill Test.** One mid-layer expert, `32` cuts, then the `1`-bit residual. **KILL immediately** if residual Frobenius energy `> 70%` of `A`, or if a `256`-token teacher-forced KL versus BF16 exceeds `0.03`. **PASS:** residual energy `<= 40%`, full-vocabulary KL `<= 0.0151`, top-`1` `>= 98.15%` on `2048` held-out tokens, and a `20`-prompt greedy smoke `>= 18/20` with `1x` on that slice not slower than the `2.633 bpw` EXL3 slice. Full AIME25 / GPQA / LCB v6 is outside a `30 min` window. The slice gate is the falsifier.

### W12-Q02 · BIRKHOFF-GREEDY
**Plain-English Hook.** After equilibration, a doubly-stochastic core is a convex combination of permutation matrices. Three Hungarian permutations per `8×8` tile store the core, and a short residual stores what they miss. Distinct from `W7-NEON-05` Ruiz–Sinkhorn (they quantize equilibrated entries) and from `PERMUTATION-MINT` (a rank in one orbit): the stored object is a sum of three matchings.

**Exact Math / Kernel / Data Structure / Algorithm.** Tile `A` into `8×8`. Sinkhorn-balance each tile for `12` iterations with `ε=10^{-6}` floor, `A = D_1 S D_2`, `S` doubly stochastic. Greedy Birkhoff, three times: Hungarian maximum on `S` (assignment problem, `n=8`), record permutation `P_t` and weight `λ_t = min_{i} S_{i,P_t(i)}`, subtract `λ_t P_t`. Store `D_1, D_2` as `FP8` (`16` bytes), each `P_t` as a Lehmer code (`16` bits), each `λ_t` as `FP8`. Residual `R = S - Σ λ_t P_t` is stored at `1` bit per entry with one `FP8` tile scale. A tile is `64` weights. Bits: `16×8 + 3×16 + 3×8 + 64 + 8 = 264` bits, `4.125` bits/weight on the raw tile before the diagonal scales are shared across a row of tiles. Row-amortized design rate `1.50 bpw`. Runtime, per tile, is three local gathers of `8` plus a `±1` residual, all inside a contiguous `8`-wide tile so the gather stays coalesced. Decode never materializes a dense `FP16` copy.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Body `22.11 × (1.50/2.633) = 12.60 GiB`. Versus EXL3 `2.633 bpw` on a bandwidth-bound `B=1` GEMV, byte ratio `1.50/2.633 = 0.570`. If expert GEMV is `50%` of the `<= 24 GiB` step, `1x` design `328.21 / (0.50+0.50×0.570) = 418` tok/s. `sm_120` design versus FP8, expert fraction `0.46`: `303.45 / (0.54+0.46×1.50/8) = 485` tok/s. `sm_121` design versus `4 bpw`, expert fraction `0.60`: `73.16 / (0.40+0.60×1.50/4) = 117` tok/s. Watts on `sm_120` stay `<= 300` because traffic falls. Extra index RAM is inside the `1.50 bpw`.

**Honest `<30m` GPU Falsification / Kill Test.** One layer, all `8×8` tiles. **KILL** if median residual energy after three Hungarian steps `> 50%`, or if coalesced-gather GEMV on that layer is slower than EXL3 on the same layer. **PASS:** median residual energy `<= 35%`, teacher-forced top-`1` `>= 98.15%`, KL `<= 0.0151` on `2048` tokens, layer `1x` byte counter `<= 0.60×` the EXL3 layer. Same slice limit as `W12-Q01` for the `99.6%` suite.

## 3. Failed-Run Zombie-Synergy & Zero-Drift Rescues

### W12-Z01 · RMS-SPHERE
**Plain-English Hook.** `OUT_COMP=2` spends its rank-`16` on Euclidean error, including the radial part the next RMSNorm deletes. Refit those `16` ranks on the tangent space RMSNorm actually passes, and the last Hard-20 point becomes visible error rather than wasted radial fit. Distinct from `W11-Z02` Gram feedback and from `W9-NEON-07`: offline metric change, same runtime correction.

**Exact Math / Kernel / Data Structure / Algorithm.** Pre-norm block: `y = x + F`, next op `RMSNorm(y) = γ y / ||y||_2`. With error `e` in `F`'s output,
\[
J(y)=\frac{\gamma}{\|y\|_2}\Bigl(I-\frac{yy^{\mathsf T}}{\|y\|_2^2}\Bigr).
\]
`J` is a positive scale times the tangent projector `P_y`. On the calibration set, build the matrix `M` whose rows are `(P_{y_n} r_n)ᵀ`, where `r_n` is the current `out_fp4` residual after the existing Col-`64` + rank-`16` reconstruction. Replace the rank-`16` factors by the SVD of `M`, still rank `16`. Runtime kernel, bytes, and graph are unchanged. Only `U,V` change. If a Hard-20 category drops, restore the previous factors. Fail closed.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` stays `73.16` tok/s on Spark `P1-B0` and the `sm_120` FP8 `1x` stays `303.45`, because the epilogue correction has the same shape. VRAM delta `0`. FLOP delta `0` online. Offline SVD is one matrix the size of today's `OUT_COMP` fit. Design quality: relative output error `0.0095 → <= 0.007`, Hard-20 `18/20 → 19/20` or `20/20`, Math `10/10` and exact `6/6+6/6` held. Watts unchanged, max still `<= 300` on `sm_120`.

**Honest `<30m` GPU Falsification / Kill Test.** Refit on the existing `P1-B0` calibration dump, then one Hard-20 plus a `512`-token `1x` timed run. **PASS:** Hard-20 `>= 19/20`, Math `10/10`, Code `5/5`, exact `6/6+6/6`, relative error `<= 0.0075`, `1x >= 71.0` tok/s. **KILL:** Hard-20 `<= 18/20`, or any exact pair drops, or `1x < 70`, or the refit increases relative error above `0.0095`.

### W12-Z02 · EULER-MACLAURIN
**Plain-English Hook.** `mxfp8` error that is common across a group integrates through `α ≈ 1` and walks the GDN state off the answer. The epilogue still holds the pre-round value, so it can fold the exact group-mean error into the FP state and leave only zero-mean noise on the stored `mxfp8` path. Distinct from `LOGNORMAL-DEBIAS` and `EDGEWORTH-E2M1` (static per-codeword moment tables) and from `LOOP-GAIN` (a DC bit budget): this is the Bernoulli correction of the sum, computed from registers, stored nowhere.

**Exact Math / Kernel / Data Structure / Algorithm.** For a group of `32` pre-round values `y_j` and their `mxfp8` images `q_j`, the Euler–Maclaurin `B₀` term is the group mean `μ = mean_j (y_j - q_j)`. The `B₂=1/6` endpoint term uses the in-group slope `s = (y_{31}-y_0)/31` and the second difference `κ` at the two ends:
\[
c_j=\mu+\frac{\Delta^2}{12}\kappa\cdot\frac{j-15.5}{31},
\]
with `Δ` the group scale. The recurrence add uses `q_j + c_j`. The bytes written for the activation stay `q_j`. `c` dies in registers after the add. A warp shuffle computes `μ` and `κ` (`~40` adds per group). Minute `1` of the test reads the kernel source. If `y_j` and `q_j` are not in the same epilogue, the idea is unimplemented and dies there. No second chunk buffer. `α` is not modified, so `p90(α)>=0.9991` stays true.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` design `>= 322` tok/s versus `328.21` on the `<= 24 GiB` `mxfp8` path (`< 2%` epilogue tax). `sm_120` FP8 `1x` design `>= 297` if the same epilogue is ever enabled there, else that chip is not in the PASS path. Extra VRAM `0`. Extra FLOPs `~40 × (channels/32)` per token, far below `0.5%` of `qmmf`. Watts unchanged. Design quality: Hard-20 `17/20 → 19/20`, mean absolute state drift at step `4096` cut by `>= 2×`.

**Honest `<30m` GPU Falsification / Kill Test.** **KILL** at minute `1` if pre-round `y` is already discarded. Otherwise one `4K`-token forced run dumping state mean error, then Hard-20 and a short `1x`. **PASS:** `|mean drift|` at step `4096` `<= 0.5×` the uncorrected `mxfp8` run, Hard-20 `>= 19/20`, exact `6/6+6/6` held, `1x >= 320` tok/s, VRAM delta `0`. **KILL:** drift ratio `> 0.8`, or Hard-20 `<= 17/20`, or `1x < 310`, or Math `< 10/10`.

## 4. Decode Speed Moonshots (`1x` First)

### W12-D01 · VARIANCE-SKIP
**Plain-English Hook.** Some tokens move the state the same way under every prefix. A measured certificate drafts those runs from a table, and one weight-stationary verify commits the whole run, so syntax spans stop paying one full weight read per token. Distinct from `TOKEN-ROM` (layer `0` only) and from `DFA-TILE-HEAD` (the model still runs): acceptance is an empirical context-free certificate, and the verify rewrites GDN and KV so a wrong table cannot stick.

**Exact Math / Kernel / Data Structure / Algorithm.** Offline, for each token `t`, run `64` random prefixes and record the GDN state delta and the QSA `(k,v)` at every layer. Certify `t` when the relative variance of each delta is `< 10^{-4}` and the logit KL across prefixes is `< 10^{-3}`. Store the mean delta. A run is `L>=4` consecutive certified tokens. Draft them from the table (`0` GEMM). Verify with one batched forward of length `L`, weights loaded once. Replace GDN state and KV with the verify's state. If the verify string differs from the table, keep the verify string. Output distribution equals the baseline by construction. Isolated certified tokens take the normal path. Stacks in front of DFlash2, splice (`+9.76%`), and edit-realign: the table only claims a run when the certificate says so. Let `f` be the fraction of C1 tokens that fall in such runs, and let `ρ = t_verify(L)/(L · t_1)`. Throughput multiplier
\[
\frac{1}{1-f+f\rho}.
\]
Memory-bound design uses `ρ = 1/L`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` first. Clearing `606.84` needs `f>=0.58`, `L>=8`, `ρ<=1/8`: multiplier `1/(0.42+0.58/8)=2.03`, so `303.45×2.03=616` tok/s on `sm_120` at the same `~14 ms` round. Spark: if `68.55` is plain, the same formula gives `68.55×2.03=139` tok/s, above `119.8`. If `68.55` already includes a speculator, the incremental multiplier applies only to the certified fraction. Sidecar: certified set is a bitset (`vocab/8` bytes, `< 40 KiB` at `248K`) plus mean deltas only for certified tokens. Budget `<= 64 MiB` even if `2K` tokens certify across `48` layers. Watts `<= 300` because launched GEMMs fall. Extra MoE bytes: `0` on skipped drafts.

**Honest `<30m` GPU Falsification / Kill Test.** Ten minutes: certificate scan on `32` prefixes (not `64`) over the `1K` most common tokens, measured on a C1-like corpus. **KILL** if `f<0.35`. **KILL** if a microbench shows `t_verify(8) > 3 t_1` (weight reuse is false on this kernel). **PASS:** `f>=0.58`, `t_verify(8)<=1.4 t_1`, and a live `1x` C1 `>= 606` tok/s at `<= 300.00 W`, Hard-20 `>= 19/20`, `0` string mismatches against a baseline replay of the same prompts. Spark **PASS:** `1x >= 120` tok/s under the same exact-string rule.

### W12-D02 · PADE-LOGIT
**Plain-English Hook.** Verified logits already trace a smooth curve on syntax and code. A `(2,2)` Padé extrapolator proposes the next eight tokens from that curve, and one verify consumes them. Distinct from `CTW-UNIVERSAL-DRAFT`, `ONLINE-DRAFTER-BIAS`, and Richardson bit-width extrapolation: the predictor is a rational function of time fit to the verifier's own last five projected logit vectors.

**Exact Math / Kernel / Data Structure / Algorithm.** Let `R` be a fixed `±1/√32` matrix, `32×64`, applied only to the verifier's top-`64` logits, giving `z_t ∈ R^{32}`. Keep `z_{t-4}..z_t`. Per coordinate, fit
\[
z(t+\delta)\approx\frac{a_0+a_1\delta+a_2\delta^2}{1+b_1\delta+b_2\delta^2}
\]
by a `5×5` linear solve (five samples, five coefficients). Reject the fit when any denominator root lies in `δ ∈ (0,8]`, or when the leave-one-out residual on `z_t` exceeds `0.15` in `ℓ₂` (curvature gate). On a rejected fit, fall through to the existing DFlash2 path, including splice and `W9-D01` edit-realign. On an accepted fit, argmax inside the union of the last five top-`64` sets for `δ=1..8`, then one weight-stationary verify of that block. Graph round stays the current verify launch. From the live gap `9.98` versus `13.98 ms/round` and `303.45` tok/s, a round is about `4.25` accepted tokens in `~14 ms`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` design on `sm_120`: `8` accepted tokens in `12.5 ms` is `640` tok/s; `8` tokens in `13.2 ms` is `606` tok/s. That is the `606.84` bar. State is `5×32` `FP16` `= 320 B` plus the `32×64` signs of `R` (`256 B`). Fit cost `< 0.05 ms` on the host, hidden under the verify. Spark design: if `68.55` is plain, `τ=2` at verify cost `≈ t_1` gives `137` tok/s, above `119.8`. If a speculator is already inside `68.55`, **PASS** requires `+1.5×` that speculator's `τ`. Watts `<= 300`. No extra weight traffic beyond one verify block.

**Honest `<30m` GPU Falsification / Kill Test.** Hook the sampler, `128` verify rounds, no new fused kernel required for the kill. **PASS** on `sm_120`: mean accepted tokens per round `>= 8.0`, round `<= 13.2 ms`, `1x` C1 `>= 606`, Hard-20 `>= 19/20`, watts `<= 300`. **KILL:** mean acceptance `< 5.5`, or curvature gate rejects `> 80%` of rounds, or Hard-20 `<= 18/20`. Spark **PASS:** `1x >= 120` with the conditional `τ` rule above. **KILL** Spark if `τ<1.5` versus its current decoder.

## 5. Prefill Speed Moonshots

### W12-P01 · LAPLACE-SCALE
**Plain-English Hook.** One activation spike sets an MXFP group scale and zeroes the other `31` values. A Laplace MLE on the trimmed group, stored as a posit8, keeps the scale on the bulk, and the spike rides beside it as one `FP8`. Distinct from crest-factor dispatch and Householder spreading: the scale statistic changes, the MMA format stays native FP4, and GDN is not retuned.

**Exact Math / Kernel / Data Structure / Algorithm.** For a group of `32` activations, let `x_*` be the max-abs element. Store it as `FP8` and replace it in the group by `0`. Laplace MLE on the rest:
\[
\hat b=\frac{1}{31}\sum_{i\neq *}|x_i|.
\]
Set the FP4 scale so `σ · 6 = 3 \hat b`, where `6` is the largest E2M1 code. Encode `σ` as posit8 (`es=2`). Payload is native `mxf8f6f4` FP4 MMA. The outlier is added back in the epilogue as one axpy. GDN `α` path, chunk length, and chunk buffers are unchanged. No `+3 GiB` allocation. The posit decode is one integer op per group, not per element.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` decode first: prefill-only, so `1x` C1 stays `303.45 / 68.55`. Let `g` be the fraction of prefill DRAM bytes that are expert weights. FP4 cuts those bytes by `2`. Time ratio `1-g/2`. Need `g>=0.80` to clear both bars: ratio `0.60`, speedup `1.667`. Then `PF32k` design `13,404×1.667=22,340` tok/s on `sm_120` at `<= 300 W`, and Spark `PF16k` design `4,523×1.667=7,540` tok/s, above `6,839`. Joules per prefill token on `sm_120` fall from `300/13404=0.0224 J` to `300/22340=0.0134 J` if the watt cap stays saturated on a shorter burst. Ephemeral outlier traffic is `1/32` of activation bytes, not resident.

**Honest `<30m` GPU Falsification / Kill Test.** Minute `5`: one `16K` prefill, read weight-byte fraction `g` from DRAM counters. **KILL** if `g<0.75` (the bar is arithmetically unreachable by a `2×` weight cut) or if posit-scale overhead exceeds `5%` of GEMM time. **PASS:** `g>=0.80`, measured `PF32k >= 22,100` tok/s at `<= 300.00 W` on `sm_120`, Spark `PF16k >= 6,839`, Hard-20 `>= 19/20`, `0` flips across two seeds, GDN `p90(α)` still `>= 0.9991`, resident VRAM delta `< 200 MiB`.

### W12-P02 · POINCARE-TILE
**Plain-English Hook.** A tile of tokens that all sit near their mean does not need the full expert. A rank-`4` factor in SMEM is allowed only when a Lanczos certificate says the diameter cannot move logits, and the tile mean still uses an exact precomputed `Wμ`. Distinct from always-on centroid stripping (`W9-NEON-12`) and from `GATE-FIRST`: the full GEMM runs whenever the certificate fails.

**Exact Math / Kernel / Data Structure / Algorithm.** Offline, per expert, `8` Lanczos steps give `L_4 = ||W-W_4||_2` and the factors `W_4 = U_4 V_4ᵀ` with `U_4 ∈ R^{d_{out}×4}`, `V_4 ∈ R^{d_{in}×4}`. Also store `w_μ = W μ_0` at the calibration mean `μ_0` of that expert's inputs; at runtime `μ` is the tile mean and the identity used is
\[
Wx = Wμ + W(x-μ),\qquad \widehat{Wx}=Wμ_{\mathrm{exact\ via\ GEMV\ only\ if\ uncached}} + W_4(x-μ).
\]
Practical form that avoids a surprise GEMV: cache `Wμ` for the tile by one full GEMV only on the first token of a certified tile, then
\[
\hat y_i = y_μ + U_4\bigl(V_4^{\mathsf T}(x_i-μ)\bigr).
\]
Error `||(W-W_4)(x_i-μ)|| <= L_4 max_i ||x_i-μ||_2`. Hit when that product is `<= 0.02 · median ||y_μ||`. Miss: ordinary GEMM, no approximation. `L_4` is one `FP32` per expert. Factors: `256×48×3` matrices `× (2048×4×2) B ≈ 590 MiB`, under the `+3 GiB` ban. Chunk length and `α` are untouched.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` C1 stays `303.45 / 68.55` (prefill-only; decode miss-path is the normal kernel). Let `h` be the fraction of prefill expert tiles that hit, `g` the expert share of prefill time. Time ratio `1-g h (1-4/d_{in}) ≈ 1-g h`. Design point `g=0.75`, `h=0.55`: ratio `0.5875`, speedup `1.70`. `PF32k` `13,404×1.70=22,790` on `sm_120`. Spark `4,523×1.70=7,690`, above `6,839`. The `590 MiB` factors reside on both chips (`96 GiB` and `128 GiB`). Watts `<= 300`. A hit tile reads `4/2048` of the weight bytes.

**Honest `<30m` GPU Falsification / Kill Test.** One `16K` prefill, certificate evaluated, full GEMM still executed for scoring. **KILL** if `h<0.35` at the `0.02` relative threshold, or if certified tiles' max logit KL versus the full GEMM exceeds `0.002`. **PASS:** `h>=0.55`, KL `<= 0.002`, then a second timed prefill with the shortcut armed: `sm_120` `PF32k >= 22,100` at `<= 300 W`, Spark `PF16k >= 6,839`, Hard-20 `>= 19/20`, VRAM delta `<= 1.0 GiB`, `p90(α)>=0.9991`.

## 6. Extreme Long-Context & Lossless-KV Moonshots

### W12-L01 · KALMAN-INNOV
**Plain-English Hook.** A 4-bit code on raw `K` wastes bins on a predictable trajectory. Ho–Kalman fits the smallest linear system that realizes `K`, and only the innovation is stored at `4` bits. Distinct from `BERLEKAMP-HANKEL` (finite-field exact recurrence used to extrapolate draft tokens): this is a real SVD realization and a lossy KV codec.

**Exact Math / Kernel / Data Structure / Algorithm.** For one head, project `K_t ∈ R^{d}` with a fixed seed matrix onto `p=32` coordinates, `u_t`. Build the Hankel matrix `H_{ij}=u_{i+j}` over a `512`-step window. Rank-`r` SVD, `r=16`, gives the Ho–Kalman factors: observability `C`, transition `A ∈ R^{16×16}`, and innovation gain. Encode
\[
z_t=A z_{t-1}+w_t,\qquad \hat u_t=C z_t,
\]
with `w_t` uniformly quantized to `4` bits per coordinate after a per-channel FP8 scale. Lift `\hat u_t` back by the pseudoinverse of the seed projection plus a `4`-bit residual only on the top `8` residual coordinates if the reconstruction error on the window exceeds `2%`. Append at decode is `O(r^2+r d)≈3×10^3` FLOPs per head. QSA attention reads `\hat K`, not a second cache. Fail closed: if the window reconstruction error exceeds `3%`, that head stores raw `4`-bit `K` for the window and the idea's compression claim is forfeited on that head.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` short-prompt design `>= 320` tok/s on the `<= 24 GiB` path versus `328.21`, because a `1K` context is not KV-bound and the extra realization is `< 2%` of `qmmf`. At `262K`, `12` QSA layers, `8` heads, `r=16`, `4`-bit innovations: `262144×12×8×16 B = 403 MiB` for `K` and the same for `V`, versus multi-GiB raw KV. C4 `@ 262K` design footprint `<= 20 GiB` including weights, inside `24 GiB`. `sm_120` `1x` C1 design `>= 297` tok/s if the same codec is mounted there. No extra watt on the short path.

**Honest `<30m` GPU Falsification / Kill Test.** Minute `5`, one head, `2K` tokens: Hankel energy in the top `16` singular values, and hold-out reconstruction. **KILL** if top-`16` energy `< 85%` or relative recon error `> 0.03`. **PASS:** energy `>= 90%`, recon `<= 0.02`, then a full mount: Hard-20 `>= 19/20`, short `1x >= 310` tok/s, C4 `@ 262K` VRAM `<= 24.0 GiB`, one planted needle at `262K` exact, `0` flips on a repeated `256`-token greedy file.

### W12-L02 · FUSE-NEEDLE
**Plain-English Hook.** An `8M` haystack does not need resident KV to return a literal needle. A binary fuse filter has zero false negatives, so any block that fails the probe is mathematically free of the query's `n`-gram, and only the hits are scanned on the token tape. Distinct from `RABIN-SPAN` and `AHO-SPAN`: membership is a `3`-wise XOR peel, not a polynomial fingerprint scan and not an automaton walk of the full tape.

**Exact Math / Kernel / Data Structure / Algorithm.** Token tape `uint32`, `8,388,608` tokens, `32 MiB`. Split into `2,048` blocks of `4,096`. For each block build a binary fuse filter (Graf–Lemire) on every `8`-gram and on every token whose corpus frequency is `< 10^{-4}`. Fingerprint `8` bits, load factor `1.075`, size `≈ 9` bits/key. Construction: a `3`-uniform hypergraph, peel degree-`1` vertices, XOR the fingerprint into three cells. Query a key with three XORs. No false negatives. False-positive rate `≈ 1/256` per key. A block probe ORs the `8`-gram test with the rare-token test. Survivors are exact-scanned on the tape. Expected false-positive blocks: `2048/256 = 8`, plus the true block. Scan `<= 9×4096` tokens. Paraphrases that share neither an `8`-gram nor a rare token are outside the certificate. The lab's literal needle is inside it. Filters can live in host memory and be probed without a model forward.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** `1x` C1 stays `303.45 / 68.55`. The index is off the short-prompt path. Extra memory: tape `32 MiB` + filters `2048 × 4096 × 9/8 B ≈ 9.4 MiB`, total `< 48 MiB`, on either chip or on the host. Probe `2048×3` random reads. At Spark `3.933 ms/GiB`, `9.4 MiB` is `0.036 ms` if it actually streams from DRAM, plus a `36K`-token scan that is a few microseconds of integer compare. Design: `8M` literal recall with `< 1 ms` probe and no KV resident. `sm_120` `1M` needle already passes in `71.1 GiB`; this path targets `8M` lexical recall in `< 0.05 GiB` of index.

**Honest `<30m` GPU Falsification / Kill Test.** Build filters on an `8M` synthetic tape with `8` planted literal needles, no model required for the index proof. Then one model-backed needle at `256K` if the runtime is up. **PASS:** `8/8` synthetic hits, `0` false negatives on `200` random absent probes that must return empty, probe+scan `p50 < 5 ms`, index `<= 64 MiB`. **KILL:** any false negative, index `> 128 MiB`, or `p50 > 20 ms`. A paraphrased needle with zero shared rare tokens is recorded as out of scope, not as a pass.

## Adversarial review
**Request:** Wave 12, exactly 14 novel far-out moonshots across six pillars, with equations, budgets, and `<30m` kill tests, deduped against the 786-title exclusion list.
**Verdict:** APPROVE

### Spec coverage
- [x] 14 ideas, prefixes `W12-U01..U04`, `Q01..Q02`, `Z01..Z02`, `D01..D02`, `P01..P02`, `L01..L02` — counted in the document
- [x] Four universals, `B=1`, no extra MoE traffic — rotor, Tutte, Gröbner, cutoff
- [x] Two quant ideas inside `8–16 GiB` (`8.92` and `12.60 GiB` design) aimed at the `98.15%` / `0.0151` KL bar and the external `99.6%` suite via a slice falsifier
- [x] Two zombies aimed at `OUT_COMP=2` `18/20` and `mxfp8` `17/20`, with early source/quality kills
- [x] Two decode ideas with `1x` design points at `606` (`sm_120`) and `>= 120` (`sm_121`), stacked on the live verify path rather than replacing splice or edit-realign
- [x] Two prefill ideas whose PASS bars are `PF32k >= 22,100` at `<= 300 W` and Spark `PF16k >= 6,839`, without raising chunk length or touching `α`
- [x] Two long-context ideas: `4`-bit QSA quality inside `24 GiB` at `262K`, and lexical `8M` recall under `64 MiB`
- [x] No excluded title reused as a mechanism rename — contrasts are inside the hooks

### Findings
- none material as a document defect. Scientific risk is intentional and sits in the kill bars: `W12-Q01` residual energy, `W12-D01` coverage `f`, `W12-P01` weight-byte fraction `g`, `W12-L01` Hankel rank.

### Edge cases checked
- Exact-quality decode (`W12-D01`) replays state from the verify, so a bad table cannot stick — specified
- `W12-Z02` dies at minute 1 if pre-round values are not in the epilogue — specified
- Fuse filters are one-sided: paraphrases with no shared rare token are out of scope — specified
- Prefill ideas do not allocate a second multi-GiB chunk and do not change `p90(α)` — specified
- Quant runtime paths stay on the compressed layout, no silent dense materialization — specified

### Verification run
- Exclusion screen was manual against the supplied 786-title list. No GPU command was run. Design arithmetic is unchecked on hardware by construction of this wave.

### Residual risk
- WATCH: `W12-D01` and `W12-D02` clear `606.84` only if coverage `f` or Padé acceptance hits the stated threshold. The kill tests are built to die in minutes if that premise is false.
- WATCH: `W12-Q01` / `W12-Q02` can lose to EXL3 on KL even when the rate is real. The energy gates are the stop.
- WATCH: full AIME25 / GPQA / LCB v6 cannot finish inside the `30 min` quant kill. The slice gate is the honest proxy.