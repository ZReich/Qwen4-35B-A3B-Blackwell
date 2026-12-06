Wave 6 is 14 ideas, `W6-U01` through `W6-C02`. None of them reuse a prior name, a killed method, or an uncoupled `B=4` paraphrase. Every kernel that dequantizes uses one function for `rows=1` and `rows>=16`, and publishes shared fragments on an `mbarrier` (the `exl3_mxfp8.cu` race stays closed).

Power protocol for every GPU test: A-B-B-A, 60 s per leg, `sm_120` mean board power `<= 300.00 W` on every leg. `sm_121` has no added rail; energy is `joules/token` if a meter is present, else DRAM bytes/token at `273 GB/s`. MoE traffic below uses active experts `= 10.04 GiB × 8/256 = 322 MiB` per serial token. That expert size is a hypothesis checked in the first profiler pass of `W6-D01`.

## 1. Universal wildcard moonshots

### W6-U01 · FORMAN-COLLAPSE

**Plain-English Hook.** A long trace is a cell complex: sentences are vertices, adjacent steps are edges, and a sentence the model marks as a consequence of two earlier ones is a triangle. Forman's discrete Morse collapse deletes redundant pairs and leaves the critical steps. The answer is then regenerated from that smaller complex, one trajectory, no extra experts.

**Exact Math / Kernel / Data Structure / Algorithm.** One `B=1` trace. Split it on sentence boundaries into 0-cells. A 1-cell joins consecutive sentences. A 2-cell is added only when the same model, in a second short call, names two earlier sentences as the premises of a later one. An acyclic matching pairs a cell with a free face whenever the pairing adds no directed cycle in Forman's Hasse graph (greedy left-to-right). Unmatched cells are critical. Homotopy equivalence of this complex is a redundancy heuristic, not a proof that the prose answer is unchanged, so the keep/kill rule is the logprob test below. The host collapse is `O(number of sentences)`. The GPU sees two forwards (trace, then answer-from-critical-cells). `|U|` stays 8 because nothing is batched. Nearest excluded neighbor is Vietoris-Rips persistent homology, which returns barcodes. This returns an acyclic matching and a shorter prompt.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Target: delete `>= 25%` of trace tokens before the final answer. Extra VRAM is the sentence graph, under `2 MiB`. Extra FLOPs are one short premise-labeling pass, about `0.15×` the original trace, then a shorter answer pass. Net tokens on a 40-problem set: `0.70–0.85×` the uncollapsed trace if the collapse holds. `sm_120`: the two forwards stay inside the `300.00 W` cap; joules/problem fall with the deleted tokens. `sm_121`: same graph, same token cut, bytes move on the `273 GB/s` bus only for the two forwards. No MoE union growth.

**Honest 30-Minute GPU Falsification / Kill Test.** Forty short proofs or repo-level bugs, teacher-forced logprob of the known final answer given the full trace and given the critical cells only. **PASS:** mean token cut `>= 25%` and mean `|Δ logprob| <= 0.10` nats, with zero extra experts in the profiler. **KILL:** token cut `< 10%`, or mean `|Δ logprob| > 0.10` nats, or any problem whose collapsed context raises the wrong-answer logprob above the right one.

### W6-U02 · GALE-PLAN

**Plain-English Hook.** The model writes two preference lists: obligations it must discharge, and lemmas it can actually show. Gale-Shapley deferred acceptance returns the unique stable matching for that proposer side. The model then writes only the matched pairs.

**Exact Math / Kernel / Data Structure / Algorithm.** Cap both sides at `n <= 16`, including an explicit null partner so unequal lists are legal. The model emits two total orders as permutations of `{0..n-1}`. Host loop, the classical deferred-acceptance algorithm: while an obligation is free and has someone left to propose to, it proposes to its next lemma; the lemma keeps the proposal it ranks higher and rejects the other. `O(n²)` integer work, under a microsecond at `n=16`. The matching is the only plan the next forward is allowed to condition on. One stream, `B=1`, `|U|=8`. Nearest excluded neighbors are VCG and Myerson, which clear markets with prices. This has no prices and no bids. It is also not Dual Bid.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Target: plan tokens `<= 70%` of a chain-of-thought baseline at equal or better task accuracy. Host cost is noise. GPU cost is two short forwards in place of one long search. VRAM overhead is the two permutations, `2 × 16` bytes. `sm_120` and `sm_121`: joules/task track the token cut. No second branch, so the 256-expert union law is untouched.

**Honest 30-Minute GPU Falsification / Kill Test.** Thirty planning or patch-planning tasks with a known feasible pairing, scored by unit tests or an exact checker. **PASS:** stable match is feasible on `>= 80%` of tasks, task accuracy `>=` the chain-of-thought baseline, plan tokens `<= 70%` of that baseline. **KILL:** accuracy drops more than 3 points, or feasibility `< 60%`, or the model emits a cycle or a duplicate preference (the parser must reject the sample, not repair it).

### W6-U03 · HARA-NULL

**Plain-English Hook.** Quantization bias that repeats every few layers is a periodic disturbance. A repetitive controller with internal model `(1 - λ z^{-p})` cancels that disturbance with one probe direction, instead of storing a bias per layer.

**Exact Math / Kernel / Data Structure / Algorithm.** Offline, on 128 teacher-forced prompts, record the per-layer mean residual error `e_ℓ = E[x^clean_ℓ - x^quant_ℓ] ∈ R^d`. Let `p ∈ {2..8}` maximize the lag-`p` autocorrelation of the scalar series `‖e_ℓ‖`. Let `v` be the top right singular vector of the matrix with rows `e_ℓ`, and set the probe `π = v`. Runtime state is `p` vectors `s_ℓ ∈ R^d`, about `32 KiB` at `p=4`, `d=2048`, separate from the GDN state:

`s_ℓ = λ s_{ℓ-p} + g (π · x_ℓ) v`

`x_ℓ ← x_ℓ + s_ℓ`

Small-gain gate: install the controller only if the least-squares fit gives `|λ| <= 0.5` and lag-`p` autocorrelation `>= 0.30`. If either fails, do not install. Do not clamp and continue. Storage is `v`, `π`, `g`, `λ`, and `p`: two `d`-vectors plus three scalars. Nearest excluded neighbors: lag-24 Bode (killed), DC loop-gain inside GDN heads, and per-expert mean-field bias. This is Hara's internal model on the residual, with period at most 8, and it does not retune `β` or allocate bits.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** If a real period exists, the controller should remove the component of `e_ℓ` along `v`. Design target: `>= 20%` relative drop in teacher-forced KL at `+0` bytes of weight traffic. FLOPs: one dot, one saxpy, and one scale per layer, `~0.25 MFLOP/token`. Runtime state `32 KiB`. Coefficient storage `< 20 KiB`. `sm_120`: far under `300.00 W`. `sm_121`: the extra state is one `32 KiB` read/write per token, `0.03%` of one expert pass (`322 MiB`).

**Honest 30-Minute GPU Falsification / Kill Test.** Identify `p, λ, g, v` on 128 prompts. **KILL immediately** if best autocorrelation `< 0.30` or fitted `|λ| > 0.5` (controller not installed). Otherwise run the same 32-prompt teacher-forced harness and a `32,768`-token state walk. **PASS:** KL `<= KL_control - 15%` relative, top-1 not down more than `0.15` points, and `‖h_hara - h_control‖ / ‖h_control‖ <= 0.05` at token `32,768`. **KILL:** KL does not fall, top-1 falls more than `0.15` points, or the `32k` state ratio exceeds `0.05`.

### W6-U04 · PATH-SANDPILE

**Plain-English Hook.** A quantization spike is a chip that should topple. On a path, abelian sandpile stabilization redistributes that spike in one left-to-right sweep whose result does not depend on order. Clean activations are calibrated to never topple, so an in-distribution BF16 token is bit-identical.

**Exact Math / Kernel / Data Structure / Algorithm.** Fix a channel order `ρ` once, stored as `uint16[d]` (`4 KiB` at `d=2048`): argsort of mean `|activation|` on the calibration set. Threshold `τ` is the max clean activation on that calibration set, so a clean token fires nowhere. Chips on a quant token: `c_i = floor((h_{ρ(i)} - τ)_+ / σ)` with `σ` chosen so a typical spike is 1 or 2 chips. Path threshold is 2 for interior nodes and 1 at the endpoints. Fire the leftmost unstable site until stable. Total work is `O(d + total chips)`. If total chips `> 4d`, leave that token unchanged and count a skip. That cap is the baseline path, not a second numeric mode: the spike stays as the quantizer wrote it. Inverse-permute and add `σ` times received chips back. Do this on the residual entering each MoE block, `B=1`. This is not weight-space error diffusion (no Floyd/LDLQ transfer of weight error) and not row/column sum circulation.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Bytes: read and write one residual, `2 × d × 2 ≈ 8 KiB/layer`, plus `4 KiB` of permutation. FLOPs: a few integer adds per channel, under `0.1%` of one expert GEMM. `sm_120` and `sm_121`: no measurable power change. Quality target, only when quant spikes clear `τ`: relative KL down `>= 15%` with clean top-1 unchanged within `0.05` points. If quant never clears `τ`, the method is a correct no-op and the test kills it for usefulness.

**Honest 30-Minute GPU Falsification / Kill Test.** One clean BF16 run and one EXL3 run, 32 prompts. **PASS:** zero chips on every clean token, skip rate `< 1%` of quant tokens, KL `<= 0.85 × KL_control`, top-1 not down more than `0.05` points, tok/s loss `< 1%`. **KILL:** any clean token fires, or skip rate `>= 1%`, or KL rises, or tok/s drops `>= 1%`.

## 2. Ultra-small quant sizing

### W6-Q01 · KERNEL-HEX

**Plain-English Hook.** Most of a trained expert is invisible to teacher-forced KL. A 30-minute bisect drops those tiles, encodes the weak remainder on the hexagonal lattice, and leaves the sensitive minority in the existing EXL3 trellis. The file is smaller because the KL functional has a kernel, not because a denser lattice beat the trellis on MSE.

**Exact Math / Kernel / Data Structure / Algorithm.** Atoms are the current EXL3 groups. Three tags per group, 2 bits of mask (`0.016 bpw` at 128 weights/group):

- Drop: the group is absent and decodes as exact `0`.
- Keep: the original EXL3 bytes.
- Hex: 64 weights = 32 pairs, `14` bytes, `1.75 bpw`. Byte 0 is an `E4M3` scale `s`. Byte 1 is an `E4M3` zero `z`. The next 12 bytes are 32×3-bit indices. Decode is axial hex, same function for `rows=1` and `rows>=16`, constants in registers, no shared staging. The eight axial pairs `(q,r)` are `(0,0), (1,0), (0,1), (-1,1), (-1,0), (0,-1), (1,-1), (2,-1)`. Cartesian reconstruction, with the fixed `Q15` constant `√3/2 ≈ 28378/32768` (relative error `2.4e-6`, identical on every path):

`w0 = s · (q + r/2) + z`

`w1 = s · (r · 28378/32768) + z`

Admission is a bisect, not a water-fill. `Admit(S)` requantizes only set `S`, scores 32 prompts × 256 teacher-forced tokens, and accepts the set only when `KL <= KL_control + 0.001` and top-1 `>= top1_control - 0.15` points and DFlash2 acceptance `α >= α_control - 0.01`. Start from the bottom quintile of experts by activation energy as the drop proposal and the next half as the hex proposal. Bisect each set independently until both pass or hit empty. Tier-0 tensors (`hc_*`, `in_proj_a/b`, `ple_conv1d`, `self_attn.indexer.*`, `mlp.gate`, `shared_expert_gate`) are not candidates. No Hessian, no Lagrange multiplier, no speculative-KL water-fill.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Design mix, confirmed only if `Admit` says so: `30%` keep at `2.633 bpw`, `50%` hex at `1.75 bpw`, `20%` drop. Average `0.30×2.633 + 0.50×1.75 = 1.665 bpw`. MoE disk `1.665/2.633 × 10.04 GiB = 6.35 GiB`, about `3.7 GiB` under the EXL3 MoE checkpoint. Hex dequant is a handful of integer ops per pair, done in registers. Dropped groups are not read. `sm_120`: expert-byte energy scales with the keep fraction; the `300.00 W` cap is unchanged. `sm_121`: a serial token that used to read `322 MiB` of experts reads about `322 × (1.665/2.633) = 204 MiB` if the mix is uniform across hot experts. Live `128K` footprint on the 24 GiB card falls by roughly the disk delta, into the low teens of GiB if KV is unchanged. DFlash2 block verify is unchanged apart from the dequant function.

**Honest 30-Minute GPU Falsification / Kill Test.** Run the bisect inside the half hour on the 32×256 teacher-forced harness, plus one `rows=1` vs `rows=16` ulp check on 1024 hex tiles. **PASS:** average `<= 2.20 bpw`, backbone checkpoint `<= 12.0 GiB`, `KL <= KL_control + 0.001`, top-1 within `0.15` points, `α` within `0.01`, and `0` ulp mismatches. **KILL:** the bisect empties both aggressive sets, or any ulp mismatch, or the checkpoint exceeds `12.0 GiB`.

### W6-Q02 · TERNARY-GDN

**Plain-English Hook.** The F32 GDN state is a contractive accumulator, so expert weights in the 30 GDN layers can be stored as balanced ternary while the 10 QSA layers stay on EXL3. The state either averages that noise away or the `32k` walk kills the idea.

**Exact Math / Kernel / Data Structure / Algorithm.** Domain: `mlp.experts` in GDN layers only. QSA-layer experts and every tier-0 tensor stay EXL3 or better. Offline, per 64 weights: an `E4M3` scale and a 4-bit deadzone `z`. A weight becomes `-1`, `0`, or `+1` if it is below `-zσ`, inside the deadzone, or above `+zσ`, with `σ` the row RMS. Pack 5 trits per byte: `byte = t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4`, `3^5 = 243 < 256`. Unpack through a `243×5` `int8` LUT (`1215` bytes, constant memory). Stored rate on this domain: `8/5 = 1.60 bpw` plus `8/64 + 4/64 = 0.1875 bpw` of scale and deadzone, so `1.79 bpw`. Dot: `y = s · Σ trit_i x_i` with `trit ∈ {-1,0,1}`. One unpack function for `rows=1` and `rows>=16`. No noise-shaping filter and no lag-4 error feedback, which is what separates this from NST. If experts are `85%` of the `10.04 GiB` and GDN layers are `30/40` of them, ternary covers `63.7%` of MoE bytes at `1.79/2.633 = 0.680×` their old size. Overall MoE disk `= 10.04 × (1 - 0.637 × 0.320) = 8.00 GiB`, average `2.10 bpw`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** MoE disk `8.00 GiB` versus `10.04 GiB`. Active GDN-expert traffic per token `×0.680` on that subset: about `322 × 0.637 × 0.320 ≈ 66 MiB` less DRAM per serial token. ALU unpack is hidden if the expert GEMM is bandwidth-bound. `sm_120`: fewer HBM joules, still capped at `300.00 W`. `sm_121`: the same `66 MiB` is `0.24 ms` at `273 GB/s` before kernel efficiency. DFlash2 verify uses the same unpack. GDN state stays F32 or BFP15; only the expert write-in is ternary.

**Honest 30-Minute GPU Falsification / Kill Test.** Same 32×256 teacher-forced harness, one DFlash2 block-acceptance pass, and one `32,768`-token state walk against the EXL3 control. **PASS:** average `<= 2.20 bpw`, `KL <= KL_control + 0.003`, top-1 within `0.15` points, `α >= α_control - 0.01`, and `‖h - h_control‖ / ‖h_control‖ <= 0.05` at token `32,768`, with `0` ulp mismatches between row paths. **KILL:** state ratio `> 0.05`, or KL above the gate, or `α` drops more than `0.01`.

## 3. Zero-drift / anti-intelligence-loss

### W6-Z01 · SLOT-TILT

**Plain-English Hook.** DFlash2's seven proposal slots do not miss the quantized target equally. A 448-byte table tilts the drafter per slot. The target accept/reject test is the ordinary exact speculative-sampling ratio, so the output law stays the target law.

**Exact Math / Kernel / Data Structure / Algorithm.** Draft distribution `q`. Tilted draft `q̃(x) ∝ q(x) exp(b[s, bucket(x)])` for slot `s ∈ {1..7}`. `bucket` is a `uint8` table of vocab entries, `~152 KiB`, built so the 64 buckets have equal target mass on the calibration set. `b` is `int8[7][64]`, interpreted as `b/16` nats: `448` bytes. Fit `b` by one Newton step on slot-conditional log ratios over 256 calibration sequences. At verify time, accept `x` with the standard test `min(1, p(x)/q̃(x))` and the standard residual correction against `p`, the flashnext target. Rejects resample from `norm(max(p-q̃, 0))`. Because `p` is untouched, the output marginal is `p` for any finite `b`. Nearest excluded neighbor is a temperature or bias on the target sampler. This bias is on the draft only.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Example only, replaced by the measured `α`: at `n=7`, expected generated tokens per target forward are `(1-α^8)/(1-α)`. Moving `α` from `0.75` to `0.85` moves that from `3.60` to `4.85`, a `1.35×` factor when the target forward dominates. Honest expected range once the EXL3 race is already fixed: `+0.03` to `+0.08` absolute `α`, about `+8%` to `+20%` tokens per verify. Extra bytes per step: the `448`-byte table plus one add into each draft logit. `sm_120` and `sm_121`: no extra weight traffic. Power unchanged.

**Honest 30-Minute GPU Falsification / Kill Test.** Fit on 256 sequences. Score 2048 block positions against a reference that uses full target logits and the same random draws. **PASS:** `0` accept/reject mismatches versus that reference, and measured `α >= α_control + 0.05`. **KILL:** any mismatch, or `α` gain `< 0.02`.

### W6-Z02 · CUBIC-AGREE

**Plain-English Hook.** A cubic polynomial per residual channel, fit in closed form, pulls the quantized residual toward the teacher before both the logit and the next layer see it. Logits and GDN state therefore stay in agreement. Coordinates that do not fit are left at the identity.

**Exact Math / Kernel / Data Structure / Algorithm.** For each layer and channel, features `(x, x³, 1)`, target the matched clean residual `y`. Collect six sums and solve the `3×3` normal equation with ridge `λ = 10^{-3}` on the diagonal:

`Σ [x, x³, 1]ᵀ [x, x³, 1] · (a,b,c)ᵀ = Σ y [x, x³, 1]ᵀ`

Store `a,b,c` as fp16. Cost `40 × 2048 × 3 × 2 = 480 KiB`. Apply `x ← a x + b x³ + c` on the residual that is both scored and passed forward. Identity fallback for that channel if `a ∉ [0.5, 1.5]` or the `3×3` condition number exceeds `10^6`. Report the identity fraction. If it exceeds `50%`, the map failed and must not ship. This is not Richardson extrapolation across bit widths, not a sampler temperature, and not a one-offset repair of a single stored activation.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** FLOPs: two FMAs and a multiply per channel per layer, `~0.5 MFLOP/token`. DRAM: `480 KiB` of coefficients, resident. Target: relative teacher-forced KL down `>= 15%` and DFlash2 `α` not down. `sm_120`: coefficient traffic is invisible beside `322 MiB` of experts; power stays under `300.00 W`. `sm_121`: `480 KiB` is one-thousandth of an expert pass.

**Honest 30-Minute GPU Falsification / Kill Test.** One calibration pass builds the sums; the `3×3` solves are host-side and immediate. **PASS:** identity fraction `<= 50%`, `KL <= 0.85 × KL_control`, top-1 not down more than `0.15` points, `α >= α_control - 0.01`, and `32k` state ratio versus the EXL3 control `<= 0.05`. **KILL:** identity fraction `> 50%`, KL rises, or the `32k` state ratio exceeds `0.05`.

## 4. Decode speed

### W6-D01 · RATIO-BOUND

**Plain-English Hook.** Speculative accept/reject only needs the proposed token's target probability, not a naive truncation of the vocabulary. A rank-32 singular sketch bounds every uncomputed logit. The kernel exact-loads a row only while the accept bit, or the residual resample, is still ambiguous, and it loads the whole `lm_head` if the bound does not separate.

**Exact Math / Kernel / Data Structure / Algorithm.** Offline, randomized SVD of `lm_head`: keep the top `32` right singular vectors (`32 × d × 2` bytes, `128 KiB` at `d=2048`) and the `int8` coordinates of every vocab row in that basis (`vocab × 32` bytes, `≈ 4.6 MiB` at vocab `152,000`) plus an fp16 tail `σ_i` (`≈ 0.3 MiB`). Let `η` be the fraction of `‖lm_head‖_F²` in those 32 components. At runtime, for residual `h`, the sketch logit is the 32-dimensional dot, and the error interval is `± σ_i ‖h_⊥‖`. Exact-load the DFlash2 proposal, the drafter's top-16, and any row whose interval still straddles the running max. `Z` is bracketed by summing `exp` of the exact logits and of the remaining lower and upper bounds. The accept bit versus `q̃` is settled only when the whole interval of `p(x*)` lies on one side of the threshold. On reject, exact-load rows in descending upper-bound order until the residual sample is certified. If the uncertain set ever exceeds `35%` of the vocab, load all remaining rows (fail closed to the ordinary head). Output matches full-softmax speculative sampling on every certified position. This is not a dropped-tail shortlist and not a Gumbel A* walk.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Sketch traffic is `4.6 MiB` per block, read once and reused across the 8 positions. Full fp16 `lm_head` at `d=2048` and vocab `152,000` is `622 MiB` per position, `4.98 GiB` per block if naively recomputed. If the measured average row fraction is `f <= 0.10`, head traffic falls to about `4.6 + 0.10 × 622 × (rejects only)` MiB; at `α=0.85` a pessimistic full-head-on-every-reject model is still about `750 MiB/block` versus `4.98 GiB`. Expert bytes stay `322 MiB` per block if the block loads each unique expert once. `sm_120` ceiling moves by that head delta; watts stay `<= 300.00 W` because the kernel reads less. `sm_121`: `4.98 GiB` at `273 GB/s` is `18 ms` per block of head traffic; cutting it to `0.75 GiB` removes about `15 ms` per block, which is the difference between a `~110 tok/s` solo regime and a solo number past `150` if the head is actually on the critical path. If the profiler shows the head is already small, the idea has nothing to eat.

**Honest 30-Minute GPU Falsification / Kill Test.** Minute 0–10: randomized SVD and `η`. **KILL** if `η < 0.60`. Otherwise run 2048 block positions. **PASS:** `0` mismatches versus full-logit speculative sampling, mean row fraction `<= 0.10`, and measured tok/s `>= 1.25×` the flashnext control at `<= 300.00 W` on `sm_120`. On `sm_121`, **PASS** if solo tok/s `>= 130` under the same exactness rule. **KILL:** any mismatch, mean row fraction `> 0.35`, or speedup `< 1.10×` the control.

### W6-D02 · CLUSTER-MCAST

**Plain-English Hook.** A DFlash2 block is eight tokens that often share experts. A thread-block cluster loads each expert tile once, through one TMA into distributed shared memory, and the eight CTAs consume that copy. This does not reorder the layer loop and it does not depend on uncoupled streams.

**Exact Math / Kernel / Data Structure / Algorithm.** Cluster size 8, one CTA per token in the block. The leader issues `cp.async.bulk.tensor` for the EXL3 or hex or ternary tile. Peers read it through the cluster shared-memory map and wait on a cluster `mbarrier`. Followers do not issue a second DRAM read of that tile. Unique-expert bytes are the minimum: `N_unique × expert_bytes`. A grouped GEMM that already hits this minimum is a kill, not a fallback. Four user streams, if benchmarked, must obey a hard admission cap `|U| <= 24` experts per layer by delaying a stream one step. That cap is a gate, not an auction and not a set-cover. If two streams would exceed it, the second waits. No paraphrase branch is created. Probe `cudaDevAttrClusterLaunch` first; a zero result kills the idea on that chip.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Let `R` be measured expert DRAM bytes divided by unique-expert bytes. The mechanism cuts expert DRAM by `R/1.15` when it works. At `R=2`, expert traffic halves, from `322 MiB` toward `161 MiB` per wave of tokens that share a route. `sm_120`: a `1.2×` end-to-end tok/s target at `<= 300.00 W`, which is what a halving of the expert term is worth when experts are about a third of the byte mix after `W6-D01`. `sm_121`: same `R`, and the `|U|<=24` cap is what keeps a 4-stream run from paying the `+269%` union latency. Headline goal under that cap: solo `>= 130 tok/s` and 4-stream aggregate `>= 180 tok/s`. Those headlines are reported from the meter; the kill line below is the mechanism.

**Honest 30-Minute GPU Falsification / Kill Test.** Five-minute cluster probe, then one DFlash2 block benchmark with DRAM byte counters. **PASS:** cluster launch works, expert DRAM bytes `<= 1.15×` unique-expert bytes, tok/s `>= 1.20×` the flashnext control, `sm_120` power `<= 300.00 W`, and a 4-stream run never exceeds `|U|=24`. **KILL:** clusters unavailable, or baseline `R` already `<= 1.15` (nothing to multicast), or the byte ratio stays above `1.15`, or tok/s gain `< 10%`.

## 5. Prefill speed

### W6-P01 · FLAT-DECAY

**Plain-English Hook.** Where a GDN channel's decay is bitwise constant across a run, the recurrence is a prefix sum, not a WY chunk. Where it is not bitwise constant, the existing flashnext scan runs unchanged. The fast path is an algebra identity, so the state matches bit for bit.

**Exact Math / Kernel / Data Structure / Algorithm.** On a run `[L, R)` where `α_t` is the same bit pattern for every `t`, and `h_t = α h_{t-1} + u_t`:

`h_t = α^{t-L+1} h_{L-1} + Σ_{j=L}^{t} α^{t-j} u_j`

Compute `p_t = Σ_{j=L}^{t} α^{-j} u_j` as a prefix sum and set `h_t = α^{t} p_t`. Powers of the constant `α` are a 16-wide unroll in registers. Runs shorter than 16 stay on the WY kernel. The epilogue stores `h` with streaming stores so a full overwrite does not read-for-ownership the line. State values are the same F32 or BFP15 bits the WY path would have written. This is not parareal, not a Blelloch rewrite of the variable-`α` scan, and not a lazy-`β` approximation.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Let `f` be the fraction of tokens inside bitwise-constant runs of length `>= 16`, and let `g` be GDN's share of prefill time. Flat tokens cost a streaming prefix (`~2` FLOPs/channel plus the load of `u`) instead of the chunk WY. Taking the flat kernel at `0.4×` the WY kernel's time, GDN time scales by `(1-f) + 0.4 f` and prefill time by `1 - g f (0.6)`. At `f=0.40` and `g=0.25`, end-to-end is `1.06×`. At `f=0.70` and `g=0.35`, end-to-end is `1.15×`. `sm_120` byte ceiling for a 4096-token chunk that touches every expert is about `10.04 GiB / 4096 = 2.51 MiB/token`, or `~700k tok/s` at `1792 GB/s`, so 25k–40k is not an HBM-ceiling problem. The watt cap stays `300.00 W`. `sm_121` ceiling of that same MoE read is `~109k tok/s` at `273 GB/s`; a `1.15×` GDN cut is worth about `0.7k tok/s` on a `~4.6k` baseline.

**Honest 30-Minute GPU Falsification / Kill Test.** One 128K prefill, count bitwise-constant runs. **KILL** if `f < 0.20`. If `f >= 0.20`, run the full 40-layer prefill against the flashnext control. **PASS:** state bits identical to WY on 1024 sampled channels, prefill tok/s `>= 1.10×` the control, `sm_120 >= 25,000 tok/s` at `<= 300.00 W`, `sm_121 >= 6,000 tok/s`. **KILL:** any state mismatch, or speedup `< 1.05×`. The `40k` and `10k` figures are stretch readings, not the kill line.

### W6-P02 · MBARRIER-DEQUANT

**Plain-English Hook.** EXL3, hex, and ternary dequant currently sit on the critical path in front of MMA, and a full barrier makes the next tile wait. A warp-specialized pipeline overlaps copy, dequant, and MMA on `mbarrier` phases, and both row paths call the same dequant function.

**Exact Math / Kernel / Data Structure / Algorithm.** Four stages, pipeline depth 3. Producer warp: `cp.async.bulk.tensor` of the next tile and its scales, `mbarrier.arrive.expect_tx`. Dequant warps: wait for that phase, run `dequant_tile()` in registers, write fragments, arrive. MMA warp: `tcgen05` MMA from the published fragments. Epilogue warp: wait for MMA complete, apply the output scale, streaming-store the stripe. `dequant_tile()` is the only numeric definition for hex, ternary, and EXL3, and the `rows=1` entry point calls it too. No bare `__syncthreads` as the publish edge. Serial time per tile is `t_copy + t_dequant + t_mma`. Steady pipelined time is `max(t_copy, t_dequant, t_mma)` plus drain. If the kernel is already bandwidth-bound, the realistic case, ALU dequant hides behind DRAM and the speedup is `(t_dram + t_alu) / t_dram`.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** If `t_alu ≈ 0.30 t_dram`, MoE time falls by about `1.3×` and a prefill that spends `60%` of its time in MoE gains about `1.16×` end to end. From a `~22k` class prefill that is `1.16× ≈ 25.5k` on `sm_120`, inside `300.00 W` because the SMs are already busy and HBM traffic does not rise. `sm_121`: the same overlap is worth less when the bus is the whole story; expected `1.08–1.15×` on the MoE portion, about `+0.4k` to `+0.8k tok/s` on a `~4.6k` full-model baseline. Combined with a passing `W6-P01` at `1.10×`, the stack is the thing aimed at `6k` on the Spark. Each idea still has to pass alone.

**Honest 30-Minute GPU Falsification / Kill Test.** One MoE microbench, chunk `4096`, and one ulp comparison of 10,000 tiles against the serial dequant reference, both row widths. **PASS:** `0` ulp mismatches, MoE microbench `>= 1.25×` at `sm_120` power `<= 300.00 W`, full 40-layer prefill `>= 1.15×` the control and `>= 25,000 tok/s`. On `sm_121`, **PASS** at full-model `>= 6,000 tok/s` and `>= 1.10×` the control. **KILL:** any ulp mismatch, or MoE speedup `< 1.08×`.

## 6. Extreme long context

### W6-C01 · RABIN-SPAN

**Plain-English Hook.** An 8M-token needle that is an exact substring is a fingerprint lookup plus a token compare. The index is about `128 MiB`. It does not replace FP8 QSA KV or the F32/BFP15 GDN state; it finds the span so those caches can be rebuilt there.

**Exact Math / Kernel / Data Structure / Algorithm.** Token tape `uint32[N]`, `32 MiB` at `N = 8,388,608`. Polynomial hash `h_t = h_{t-1} · 131 + (token_t + 1)` in `uint64` wraparound. For every end position `t >= 16`, store `(hash of [t-16, t), t)` and sort by hash: `8M × 12 = 96 MiB`. A needle shorter than 16 tokens is a GPU rolling scan of the tape (`8M` steps, about a millisecond). A needle of length `L >= 16` looks up the hash of its first 16 tokens and verifies every candidate against the tape for all `L` tokens. A 64-bit hit that fails the compare is a collision, not an answer. Expected false hits per query: `N / 2^64`, which is zero in practice. The structure is not a suffix array, not a BWT, and not an attention-page bigram pin. DFlash2's 2048-token window stays on ordinary FP8 KV. A hit outside that window is the address a restore reads; this idea does not itself invent the KV codec.

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Index build: one prefix-hash kernel plus a radix sort of `8M` keys, well under a second on either chip, a few GiB of scratch freed after the sort. Resident extra VRAM: `128 MiB` (tape + sorted fingerprints), constant out to `8M`. Query: `O(log N)` plus a compare of the matches. `sm_120` and `sm_121`: the query moves `96 MiB` through a binary search working set far smaller than that, joules are a single kernel, and the `300.00 W` cap is irrelevant beside prefill. Versus an `8M × FP8` QSA KV that does not fit, the index is the difference between "resident" and "not".

**Honest 30-Minute GPU Falsification / Kill Test.** Plant 200 exact needles at known offsets spread over `1M`, `4M`, and `8M`, lengths `{4, 16, 64, 256}`, including needles that differ from a decoy by one token. **PASS:** `200/200` exact spans, `0` false spans, p99 query `< 5 ms` after the index is built, index bytes `<= 160 MiB`. **KILL:** any miss, any false span, or p99 `>= 5 ms`.

### W6-C02 · LIVE-STAB

**Plain-English Hook.** For code and definitions, the needle is not a substring. It is whichever write of a name was live at a position. An interval tree answers that stabbing query, and a BFP15 GDN checkpoint makes the restore exact without a multi-scale state pyramid.

**Exact Math / Kernel / Data Structure / Algorithm.** As tokens stream, a DFA records assignments (`NAME =`, `NAME :=`), function bindings, and quoted literals. Each record is `(start, end, name_hash, value_pos, value_len)`, 20 bytes, in an interval tree keyed by token position. Expected density on code: one record per `~40` tokens, so `8M/40 × 20 ≈ 4.0 MiB`. A query `(name, p)` returns the interval containing `p` with that `name_hash` and the latest `start`. The value span is re-read from the token tape and compared. Restore: BFP15 GDN checkpoints every `262,144` tokens. At `30 MiB` each and `8M/262144 = 32` checkpoints, that is `960 MiB`. Replay from the nearest checkpoint through the QSA layers into a 4-page exact FP8 KV buffer covering the stabbed span and the DFlash2 2048 window. Checkpoints are uniform, not a dyadic wavelet pyramid. The query is not "the k-th occurrence", not "the event every history passed through", and not "what changed between two files".

**Exact Expected Gain & Byte/FLOP/VRAM/Watt Budget.** Extra resident memory: `4 MiB` tree + `32 MiB` tape (shared with `W6-C01`) + `960 MiB` of BFP15 checkpoints. That fits a 96 GiB Blackwell and a 128 GiB Spark beside an FP8 KV of the recent window. It does not fit the 24 GiB crown jewel at this spacing. On that card the spacing doubles until the checkpoint set is `<= 240 MiB` (`8 × 30 MiB`, spacing `1M` tokens), and the test must say so. Replay of `262K` tokens at `25k tok/s` is about `10 s` on `sm_120` and about `40 s` at `6k tok/s` on `sm_121`, once per cold needle, not per generated token. Watts: replay is a normal prefill under the same `300.00 W` cap. DFlash2 is unchanged inside its 2048 window.

**Honest 30-Minute GPU Falsification / Kill Test.** Twenty code needles of the form "value of `x` at position `p`", answers computed by a full forward. **PASS:** `20/20` exact value spans, replay KL versus the full forward `<= 0.002` on the restored window, extra VRAM `<= 1.2 GiB` on `sm_120`/`sm_121` (or `<= 280 MiB` of checkpoints on the 24 GiB card with the wider spacing), and GDN bits at the checkpoint equal to a full F32 run cast through the same BFP15 format. **KILL:** any wrong live value, replay KL `> 0.002`, or a checkpoint that does not round-trip.

## Portfolio reading

The sizing pair attacks expert disk (`6.3 GiB` if the hex kernel is real, `8.0 GiB` for ternary-on-GDN). `W6-Z01` and `W6-Z02` attack acceptance and residual shape without a second forward. `W6-D01` and `W6-D02` attack `lm_head` rows and expert reloads, which are different bytes from the quantizer's bits-per-weight. `W6-P01` and `W6-P02` attack GDN scan time and dequant bubbles, which are the plausible reasons full-model prefill sits near `22k` when the MoE byte ceiling is hundreds of thousands of tokens per second. `W6-C01` and `W6-C02` add `128 MiB` and about `1 GiB` so an `8M` needle has an exact address and a BFP15 place to restart. The four wildcards stay at `B=1` and do not widen the expert union.