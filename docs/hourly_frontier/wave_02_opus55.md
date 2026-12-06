# Hourly Frontier Research Wave 2 (Moonshot Focus)

Fourteen new ideas follow. Each one was checked against the 211-idea dedup list. Wherever an idea sits near a prior entry, the text states the difference.

## Assumed `Qwen4-35B-A3B` shape (replace with the measured config before running any kill test)

| Field | Assumed value | Derived quantity |
|---|---|---|
| `d_model` | 2048 | |
| Layers | 40 (30 GDN + 10 full attention, 3:1) | |
| MoE | 256 routed experts, top-8, plus 1 shared; `moe_inter` = 512 | 3.146 M params per expert; 32.2 B routed params in total |
| Full-attention KV | 2 KV heads × 256 dims, FP8 | 10,240 B/token, so 41 GB at 4 M tokens |
| GDN | 32 heads, `d_k` = `d_v` = 128 | 31.5 MB per full-model state snapshot (bf16) |
| Active weights/token | ~3.0 B params | 0.94 GB/token at 2.5 bpw |
| Decode ceiling at 2.5 bpw | | `sm_120` 1,900 tok/s; `sm_121` 290 tok/s (bytes only) |

---

## 1. Universal Wildcard Moonshots

### W2-U1 · ZIPPEL-STEP: exact algebraic step verification inside the sampler

**Hook.** Most hard-math failures in quantized open models are local slips: a wrong expansion, a dropped sign, a bad simplification. A single derivation step `E_i = E_{i+1}` is a polynomial identity test. Schwartz–Zippel decides it with one-sided error by evaluating both sides at random points over a large prime field. This check costs microseconds, needs no tool round trip and no verifier model, and works for every LLM. Calculator tools exist, but they check arithmetic the model chooses to send them. Here the sampler checks the model's own symbolic rewrites mid-generation and rolls back exactly.

**Math / algorithm.**
1. **Segmenter.** In math mode, a step boundary is `\n`, `=`, `\\`, or `$$`. A Pratt parser over a LaTeX subset (`+ − · / ^int \frac \cdot` plus variables) builds rational-expression ASTs. If parsing fails, the step is unchecked, and coverage is recorded.
2. **Test.** For consecutive chain members `E_i`, `E_{i+1}` over variables `x ∈ F_p^n` with `p = 2^61 − 1`, draw `r = 2` points. Evaluate both sides; if any denominator is zero, redraw. Reject the step if `E_i(x) ≠ E_{i+1}(x)` at any point. The false-accept probability is at most `(deg/p)^r ≈ 10^-34`. Steps with no variables use exact big-rational arithmetic. Claims of the form `x = c is a root` are checked by substitution.
3. **Rollback.** At each checked step start, store `(kv_len, gdn_state_ptr)`. The GDN snapshot is a 31.5 MB device memcpy. The KV cache is append-only, so rollback truncates `kv_len`.
4. **Resample.** Regenerate the step at `T = 0.7` with the rejected step's token string blocked by a trie ban. Allow at most 3 retries. After that, accept the step and mark it `unverified` in the trace.

**Expected gain and cost.**
- Gain: +3 to +8 points on MATH-500 L4–5 and AIME-style algebra for 2–3 bpw quants, where slips dominate `n_10`. Smaller gains on BF16 models.
- `sm_120`: about 35 µs per snapshot. `sm_121`: about 0.23 ms per snapshot at 273 GB/s. With roughly one step per 30 tokens, overhead is under 1% on both.
- VRAM: last 4 snapshots, 126 MB. CPU: 5–50 µs per parse.

**30-minute kill test.** Take 200 MATH-500 L4–5 problems at greedy with a 4K-token cap and batch 32 through the server, with and without ZIPPEL. Hand-audit 50 rejected steps.
- **PASS:** at least +2.5 points absolute, token overhead at most 1.20×, checker coverage at least 25% of steps, and 0 false rejects in the audit.
- **KILL:** gain under +1.0 point, or any false reject. A false reject means a checker bug, so the idea is dead until it is fixed.

### W2-U2 · REPLICA-SWAP: parallel tempering over power distributions with KV-forked replicas

**Hook.** Sampling from `p(y)^α` with `α > 1` sharpens reasoning, and MCMC on power distributions is known to beat plain sampling. But single-chain MCMC mixes badly on multimodal solution spaces. Statistical physics solved this decades ago with replica exchange. Nobody has run parallel tempering over `α` on an LLM with zero-copy replica swaps, where swapping two replicas exchanges block-table pointers. It works for any model with paged KV.

**Math / algorithm.**
- Ladder: `α ∈ {1.0, 1.4, 2.0, 2.8, 4.0}` (M = 5 replicas). The target is `π_α(y) ∝ p(y|x)^α` over complete responses.
- Bookkeeping: at every generated position, store `log p(token)` and `Z_α = logsumexp(α · logits)` for all 5 ladder values (5 floats per position). Then `log q_α(t) = α log p(t) − Z_α` is exact for any replica, including after swaps.
- **Move A (suffix MH).** Pick a cut `c` uniformly over step boundaries. Propose `y' = y_<c ⊕ z` with `z ~ q_{α_m}`. Accept with probability `min{1, exp(α_m[ℓ(z) − ℓ(z_old)] + log q(z_old) − log q(z))}`, where `ℓ` sums stored `log p` values. All terms come from stored arrays, so no forward pass is needed for the old suffix.
- **Move B (swap).** For adjacent replicas `m, m+1`, accept with probability `min{1, exp((α_m − α_{m+1})(ℓ(y_{m+1}) − ℓ(y_m)))}`. On accept, swap the KV block tables and GDN snapshot pointers.
- Output: majority answer over the `α ∈ {2.8, 4.0}` replicas across the last 3 sweeps.

**Expected gain and cost.**
- Gain: +3 to +6 points on AIME-class problems over budget-matched self-consistency. The win comes from escaping wrong modes that self-consistency keeps re-sampling.
- Tokens: about `M(1 + 0.4·I)`, so roughly 17× baseline at `I = 6` sweeps. Compare only at matched budget.
- VRAM: CoW-shared prefix KV plus GDN snapshots every 256 tokens: 504 MB per replica for 4K responses, 2.5 GB total. Use a 1024-token stride (630 MB) on 24 GiB cards.
- `sm_120` absorbs the 5-way batch at near-zero marginal decode cost on the shared weights. `sm_121` pays for the expert union across the 5 streams (see U3).

**30-minute kill test.** 64 AIME/MATH-hard problems with a 4K cap. Compare REPLICA-SWAP against SC@16 and against single-chain power MCMC, all at an identical total-token budget.
- **PASS:** at least +3 points over SC@16 and at least +1.5 points over single-chain.
- **KILL:** at most +1 point over SC@16, or swap acceptance below 5% (the ladder is too wide).

### W2-U3 · GAUGE-ORBIT: self-consistency over symmetry orbits instead of temperature

**Hook.** Self-consistency gets diversity from temperature, and temperature raises each sample's error rate. Many greedy failures are deterministic surface artifacts: tokenization of digits, a memorized wrong pattern triggered by specific numbers, variable-name priming. Physics fixes gauge artifacts by averaging over the symmetry group. Here the model sees `g(P)` for transforms `g` with known answer maps `φ_g`, runs greedy decoding on each, maps answers back, and votes. Errors decorrelate while per-sample quality stays at greedy level. This works on every model and needs zero weights.

**Math / algorithm.**
- Transform group `G`. Deterministic code applies every transform; the model never applies them.
  - **Code:** α-renaming of identifiers, reordering of independent definitions, whitespace and comment canonicalization. `φ = id` on behavior.
  - **Math:** variable relabeling (`φ = id`). Uniform length scaling by `k ∈ {2, 3, 5, 7}`, with dimension tags so that area maps by `k^2` and volume by `k^3` (`φ^-1` divides). Permuting the order of givens. Applied only when a dimensional-analysis table certifies the answer map.
  - **Tokenization gauge:** digit-split numerals and an alternate non-canonical BPE segmentation of the statement (`φ = id`).
- Run `K = 6` members at `T = 0`. Map each answer back with `a_i' = φ_{g_i}^-1(a_i)`. Take the plurality; break ties with the identity member.
- Diagnostic: the pairwise error correlation `ρ = corr(1[a_i wrong], 1[a_j wrong])`. The idea is valid only if `ρ_orbit < ρ_temperature`.

**Expected gain and cost.**
- Gain: +2 to +5 points over SC@6 at equal tokens on GSM-Hard, MATH-500, and HumanEval+. Larger gains for heavily quantized models, whose errors are more surface-sensitive.
- `K = 6` batched decode. Dense models are nearly free on both GPUs because decode is bandwidth-bound. For Qwen4 MoE, the per-layer expert union over 6 near-identical prompts should be about 2.5–3.5× a single stream. Wall clock is then about 2.6× for 6 answers, not 6×.
- `sm_121` pays this fully because it is bandwidth-bound. `sm_120` pays about 60% of it.

**30-minute kill test.** 200 MATH-500 problems plus 164 HumanEval+ problems: orbit@6 greedy against SC@6 at `T = 0.7` with matched tokens. Log `ρ` for both.
- **PASS:** at least +1.5 points and `ρ_orbit ≤ ρ_temp − 0.10`.
- **KILL:** gain under +0.5 points, or `ρ_orbit ≥ ρ_temp`.

### W2-U4 · HOMOTOPY-TRACK: predictor–corrector continuation from verifiable small instances

**Hook.** Algebraic geometry solves a hard polynomial system by starting from an easy system and tracking roots along `H(x, λ) = (1 − λ)G + λF`. Most hard counting, number-theory, and algorithmic problems belong to a family `P(n)` whose small instances can be brute-forced exactly. The model tracks the family from verified small `n` toward the target `n*`. Each small-`n` step is corrected against ground truth, and when the oracle answers satisfy a short linear recurrence, Berlekamp–Massey extrapolates exactly. Least-to-most prompting and analogical prompting have no exact corrector and no recurrence extrapolation. This works for any model with a Python sandbox.

**Math / algorithm.**
1. The model writes `make(n)`, which regenerates the statement for parameter `n`, and `oracle(n)`, an exhaustive brute force. Gate: the numbers in `make(n*)` must equal the original statement's numbers exactly; otherwise abort to the baseline.
2. Compute `oracle(n)` for `n = n_0 … n_k` under a 2 s budget each.
3. **Predictor:** the model solves `P(n_{j+1})` with the verified solutions for `n_0 … n_j` in context. **Corrector:** compare against the oracle. On a mismatch, halve the step (`Δn ← Δn/2`), add the failure plus the true answer as feedback, and retry. This is adaptive path tracking.
4. **Exact extrapolation:** run Berlekamp–Massey over `Q` (or over `F_p` with CRT lifting) on the oracle sequence. Accept a recurrence of order `L` only if `2L + 3` terms fit and 2 held-out terms are predicted correctly. Evaluate at `n*` by matrix power in `O(L^3 log n*)`.
5. **Final answer:** if the extrapolated value and the model's tracked solution agree, emit it. If they disagree, prefer the BM result when it passed held-out verification; otherwise prefer the model's answer.

**Expected gain and cost.**
- Gain: +6 to +12 points on the counting, recurrence, and algorithmic subset (about 40% of AIME and many Codeforces Div 2 C–E problems). Zero gain elsewhere; the gate abstains.
- Tokens 3–8×. CPU sandbox only. Identical on `sm_120` and `sm_121`. No VRAM cost beyond normal decoding.

**30-minute kill test.** 60 AIME-style counting and recurrence problems: HOMOTOPY-TRACK against greedy and against SC@8 at matched tokens.
- **PASS:** at least +6 points over greedy, at least +3 over SC@8, and `make`/`oracle` generation succeeding on at least 60% of problems.
- **KILL:** under +2 points over greedy, or `oracle` success below 50%.

---

## 2. Ultra-Small Quant Sizing (≤ 10–14 GiB, sub-2-bpw)

### W2-Q1 · CO-ROUTE LDLQ: cross-expert quantization error cancellation

**Hook.** Every MoE quantizer treats each expert's Hessian alone. The MoE output is a router-weighted sum, so the true loss has cross terms between experts that fire together. Lifting GPTQ/LDLQ's OBS update from "columns within a matrix" to "experts within the co-routing graph" lets a co-routed expert absorb another expert's rounding error. This applies to DeepSeek, Qwen, GLM, and MiniMax MoEs. It is not the killed two-pass LDLQ, which re-runs LDLQ inside one matrix; this one compensates across experts.

**Math / algorithm.**
- Down-projection output: `y = Σ_{e∈S(x)} g_e W_e h_e`. Errors `Δ_e` give `L = Σ_e tr(Δ_e H_ee Δ_e^T) + Σ_{a≠b} tr(Δ_a H_ab Δ_b^T)`, where `H_ab = E[g_a g_b h_a h_b^T · 1{a,b ∈ S}]`.
- Order experts by usage (descending). After quantizing expert `a`, update every unquantized co-routed `b`: `W_b ← W_b − Δ_a H_ab H_bb^{-1}`. This is the least-squares minimizer of the co-routed residual.
- Keep `H_ab` only for pairs with co-route frequency above 0.5%. Cap at 2,048 pairs per layer, at 1 MB each in fp32, offline only. Apply to `down_proj` exactly. Gate and up are nonlinear; a Fisher-linearized extension is a later step.

**Expected gain and cost.**
- Target: at least 12% lower `down_proj` output MSE at equal bpw. That is worth about 0.3–0.5 bpw on `down_proj`, which is one third of expert bytes, so about −0.35 GiB at fixed quality. Alternatively, `down_proj` at 1.5 bpw with 2.0-bpw quality.
- Runtime cost: zero on `sm_120` and `sm_121`, because the change is converter-only. Converter: about 2 GB of extra host RAM per layer.

**30-minute kill test.**
- Step 0: histogram co-route frequency on 2 M tokens. **KILL** immediately if the top-2,048 pair frequency mass is under 0.2%.
- Step 1: on layers 12 and 24, quantize `down_proj` with QTIP at 2.0 bpw, independent versus CO-ROUTE, and measure held-out MoE-output relative MSE.
- **PASS:** at least 12% MSE reduction. **KILL:** under 5%.

### W2-Q2 · SANDWICH: shared per-layer input and output subspaces for all experts

**Hook.** All 256 experts in a layer read the same post-norm residual and write into the same residual stream. If either side has a Hessian-weighted effective rank below `d_model`, one shared projection pair per layer shrinks every expert at once. The overhead is amortized across 256 experts, so the trick scales with expert count, which is the regime of modern open MoEs. Known shared-basis MoE work factors expert weights. This uses activation and output covariance subspaces shared across experts, with bits reinvested into the remaining weights.

**Math / algorithm.**
- `C_in = Σ_e E[g_e x x^T | e ∈ S]`, with `U_r` its top-`r` eigenvectors. `C_out = E[y_moe y_moe^T]`, with `V_s` its top-`s` eigenvectors.
- `W̃_e^{g,u} = W_e^{g,u} U_r` (512 × r). `W̃_e^d = V_s^T W_e^d` (s × 512). At runtime, `x̃ = U_r^T x` once per token-layer, then `y = V_s Σ_e g_e W̃_e^d h_e(x̃)`.
- Pick `r` and `s` at 99.5% Hessian-weighted energy. Then refit each `W̃_e` by a short output-matching least-squares pass. Store `U` and `V` at 4-bit QTIP.

**Expected gain and cost.**
- With `r = s = 1536`: routed params 32.2 B → 24.2 B, plus 0.25 B shared at 4 bpw (126 MB). At a fixed 10 GiB budget, the average bpw rises from 2.45 to about 3.16, a large KLD headroom gain.
- Decode bytes are roughly neutral (±3%): 8 smaller experts plus 2 shared matrices per layer on both `sm_120` and `sm_121`. Prefill pays two extra 2048 × 1536 GEMMs per layer, about +4% FLOPs.

**30-minute kill test.**
- Step 0: eigen-spectra on layers 8, 16, 24, and 32. **KILL** if `r_99.5 > 1800` or `s_99.5 > 1800`.
- Step 1: replace layers 10–13 at equal total bytes and compare KLD on 2K tokens each of code, math, and chat.
- **PASS:** KLD(SANDWICH at about 2.6 bpw) at least 20% below KLD(plain at 2.0 bpw). **KILL:** under 8%.

---

## 3. Zero-Drift / Anti-Intelligence-Loss

### W2-Z1 · MINIMAX-H: game-theoretic calibration Hessians with flip-weighted tokens

**Hook.** Quantizers minimize average error on one calibration mix, so the worst domain absorbs the damage. Math chain-of-thought, tool JSON, and long context are exactly where `n_10` explodes. Make calibration a two-player zero-sum game: the quantizer minimizes and nature reweights domains by multiplicative weights (Hedge). Inside each domain, up-weight decision-critical tokens whose FP top-2 logit gap is small. This works for any GPTQ, LDLQ, or QTIP pipeline.

**Math / algorithm.**
- Domains `D = {math-CoT, code, tool-JSON, CJK, long-ctx >32K, chat}`.
- Per-domain Hessian with flip weighting: `H_d = Σ_t ω_t x_t x_t^T`, where `ω_t = 1 + γ·1{gap_t^FP < τ}` (`γ = 8`, `τ = 1.0` nat).
- Round `k`: `H^(k) = Σ_d w_d^(k) H_d`. Quantize, then measure the normalized `κ_d = KLD_d / KLD_d^{4bpw-ref}`.
- Hedge update: `w_d^(k+1) ∝ w_d^(k) exp(η κ_d)` with `η = 1.0`. Run 3–4 rounds. This converges to the minimax point of the convexified game.

**Expected gain and cost.**
- Gain: worst-domain KLD −20% to −35%, and math `n_10` about −25% at fixed bpw.
- Runtime cost: zero on `sm_120` and `sm_121`. Converter time ×3–4, or ×1.5 with the slab proxy below.

**30-minute kill test.** On a 6-layer slab (layers 16–21) at 2.25 bpw QTIP, measure per-domain relative output MSE for round 0 (uniform weights) against round 3.
- **PASS:** the maximum domain MSE falls at least 20% while the mean MSE rises at most 5%, and flip-token MSE falls at least 15%.
- **KILL:** maximum domain MSE falls under 8%.

### W2-Z2 · LOOP-GAIN: DC-gain bit allocation and DC-error nulling for recurrent heads

**Hook.** In hybrid linear-attention models, quantization error in the `q/k/v` projections is injected into a recurrence, and the recurrence integrates it. Control theory says the steady-state error scales with the loop's DC gain `1/(1 − α)`. A head with `ᾱ = 0.999` amplifies systematic error about 1000×, while a fast-forgetting head barely notices it. So allocate bits by DC gain, and null the DC (mean) component of injected error with a per-head bias, as integral action does. This covers GDN, Mamba2, RWKV7, Kimi-Linear, and MiniMax-style hybrids. PR #33685 keeps the `α/β/conv1d` gates exact; this targets the `q/k/v` rows by recurrence gain. NEON-22 changes the state storage format, which is a different problem.

**Math / algorithm.**
- Recurrence: `S_t = α_t S_{t−1}(I − β_t k_t k_t^T) + β_t v_t k_t^T`.
- The error recurrence to first order is `E_t = α_t E_{t−1}(I − β k k^T) + β(δv k^T + v δk^T)`. Off the written subspace, the contraction is only `α`, so a bias `b` accumulates to `b/(1 − ᾱ_h)` and noise to `σ/√(1 − ᾱ_h^2)`.
- Allocation (reverse water-filling): `b_h = b̄ + ½ log2(G_h s_h / geomean(G s))`, where `G_h = 1/(1 − ᾱ_h)` and `s_h = ‖W_o[:, h]‖_F`.
- DC nulling: `bias_h^v = −E_cal[(Ŵ_v − W_v)x]` and the same for `k`. This removes the linearly accumulating term.

**Expected gain and cost.**
- Gain: late-position KLD (beyond 16K) −25% to −40% at equal in-projection bits. Long-context reasoning drift collapses.
- Cost: bits move within the GDN in-projections (about 0.75 B params), so the net size change is zero. Bias vectors are under 1 MB. Runtime is identical on `sm_120` and `sm_121`.

**30-minute kill test.**
- Step 0: measure the `ᾱ_h` distribution on 32K-token documents. **KILL** if fewer than 10% of heads have `G_h > 50`.
- Step 1: in-projections at a uniform 2.5 bpw against LOOP-GAIN at the same total bits. Measure `‖E_t‖_F / ‖S_t‖_F` at t = 1K, 8K, and 32K, and KLD over positions 16K–32K.
- **PASS:** late KLD −25% and state error at 32K −30%. **KILL:** under −10%.

---

## 4. Decode Speed

### W2-D1 · CHANNEL-COLOR: memory-channel-hash-aware expert layout

**Hook.** MoE decode issues many small concurrent reads, about 320 KB per expert matrix at 2.5 bpw and 24 matrices per layer. GDDR7 and LPDDR5X controllers map physical addresses to channels and banks through undocumented XOR hashes. If co-active expert blocks start at addresses that land on the same channels, the step runs at the slowest channel's bandwidth (partition camping). Reverse-engineer the hash, then place experts to balance channel load over the empirical co-activation distribution. This applies to any MoE on any GPU. It is not the killed Jaccard tile-packing, which grouped co-used tiles contiguously; here placement is driven by the channel hash.

**Math / algorithm.**
1. **Hash probe:** latency and bandwidth microbenchmarks over address pairs recover channel-bit masks `c(a) = ⊕_i (a & m_i)`.
2. **Layout:** choose a start offset `o_e` for each expert block, in multiples of the interleave granule (256 B–4 KB, measured), to minimize `E_{S ~ routing}[max_c load_c(S)]`, the expected busiest-channel load. Solve with greedy plus local search over the top-10K co-active 8-sets per layer. Padding stays at or below 1%.
3. **Kernel:** swizzle CTA-to-block order so concurrently scheduled CTAs hit distinct channels.

**Expected gain and cost.**
- If the baseline expert-gather bandwidth is 70–80% of streaming peak and colored layout reaches 85–90%, decode improves +8% to +15%.
- `sm_121` should gain more: a 256-bit LPDDR5X bus with fewer, narrower channels camps sooner. `sm_120` has a 512-bit GDDR7 bus.
- Zero VRAM cost apart from at most 1% padding. Offline only.

**30-minute kill test.** Microbenchmark: 1000 trials of 24 concurrent 320 KB reads from random expert sets, original layout against colored. Then end-to-end decode at 2K context.
- **PASS:** at least 6% gather-bandwidth gain and at least 4% decode tok/s on either `sm_120` or `sm_121`.
- **KILL:** baseline gather already at 92% or more of streaming bandwidth, or gain under 2%.

### W2-D2 · ABFT-UNECC: swap hardware ECC for free algorithm-based checksums

**Hook.** Pro cards can run system ECC on GDDR7, and ECC costs capacity and bandwidth. LLM decode is a stream of GEMVs over read-only weights. Huang–Abraham ABFT detects any corrupted weight by checking whether `1^T y = c^T x`, where `c = 1^T W` is precomputed. That is one extra 2048-length dot product per matrix, essentially free in a memory-bound kernel. Disable ECC, keep integrity through coding theory, and recover the bandwidth. This works on any model and any GPU with an ECC toggle. Nobody ships it because no inference stack treats ECC as a tunable bandwidth tax.

**Math / algorithm.**
- Per matrix `W` (out × in), store `c = 1^T Ŵ` (length `in`, fp16) computed over dequantized weights.
- Kernel epilogue: compare `s_y = Σ_i y_i` against `s_c = c^T x`. Flag the tile if `|s_y − s_c| > κ ε_fp32 Σ|Ŵ||x|` with `κ = 64`.
- On a flag: reload the matrix from a pinned host master copy, recompute, and log the event.
- KV and recurrent state, which are long-lived writable data, get per-page CRC32C computed on write and verified on read every 64th step.

**Expected gain and cost.**
- Gain equals the measured ECC bandwidth tax, plausibly 3–8% decode tok/s on `sm_120` and possibly 6% more usable VRAM.
- Checksum storage: 94 MB in fp16 for all experts. Read traffic: about 0.3% per token.
- `sm_121`: applies only if GB10 exposes an ECC toggle (check `nvidia-smi -q -d ECC`); otherwise N/A.

**30-minute kill test.** Decode tok/s and the memory-bandwidth microbenchmark with ECC on versus off (each requires a reboot). Then confirm ABFT overhead and detection by flipping 1,000 random weight bits in a scratch copy.
- **PASS:** ECC tax at least 3%, ABFT overhead at most 0.5%, and detection at least 99.9%.
- **KILL:** ECC tax under 3%, or ECC not exposed on the target.

---

## 5. Prefill Speed

### W2-P1 · TOGGLE-TSP: switching-activity-minimizing channel permutation for power-capped tensor cores

**Hook.** At 300 W (Max-Q) and roughly 140 W (GB10), prefill is power-limited, not FLOP-limited. Dynamic power is `α C V^2 f`, and the toggle rate `α` depends on operand bit patterns entering the MMA pipes; GPU power varies measurably with input data. Permuting the K dimension jointly in the weights and the producing layer is an exact network equivalence, a free relabeling. Solve a TSP over channels with Hamming-distance cost so consecutive K-slices toggle fewer bits. Lower power then sustains higher clocks under the same cap. This works for any model.

**Math / algorithm.**
- For each GEMM input dimension, find a permutation `π` that minimizes `Σ_k [λ_W HD(bits(Ŵ_{:,π(k)}), bits(Ŵ_{:,π(k+1)})) + λ_X E_cal HD(bits(x_{π(k)}), bits(x_{π(k+1)}))]`, computed over the decoded FP8/FP4 values actually fed to the MMA, in the kernel's K-tile order.
- Exactness: intermediate dimensions permute `gate/up` rows and `down` columns together. Residual dimensions use one global permutation applied to the embedding, every norm weight, every input and output projection, and `lm_head`.
- Solver: LKH or Or-opt on 512- and 2048-node instances, under a minute per layer.

**Expected gain and cost.**
- Gain: 20–40% fewer operand toggles, giving about 5–10% power at a fixed clock, or +4% to +8% prefill throughput under the cap. The two GPUs should gain similarly, with `sm_121` possibly more because GB10 is more power-starved.
- Runtime cost: zero. One-time converter step.

**30-minute kill test.**
- Step 0: run the same GEMM with sorted versus random data under a 300 W lock. **KILL** immediately if power differs by less than 3%; there is then no data dependence to exploit.
- Step 1: 60 s sustained `[8192 × 2048] · [2048 × 1536]` in FP8 and FP4 with real permuted calibration activations, original versus TSP order.
- **PASS:** at least 4% sustained TFLOP/s gain under the cap, or at least 6% power drop at a locked clock. **KILL:** under 2%.

### W2-P2 · HALF-GATE: dynamic 2:4 activation sparsity on gated-product GEMM inputs

**Hook.** Blackwell sparse MMA doubles throughput for 2:4-structured A operands, and everyone tries it on weights, where it destroys quality. Several GEMMs take a gated product as input: the SwiGLU output feeding `down_proj`, the gated-norm output `o ⊙ σ(z)` feeding the GDN `out_proj`, and gated-attention outputs feeding `o_proj`. Gated products are heavy-tailed, so the top 2 of every 4 values hold most of the energy. An offline anti-clustering permutation, which puts at most one heavy channel in each group of 4, raises that further. The sparse form is produced in the previous kernel's epilogue, so it costs no extra memory pass. This applies to prefill on any gated-FFN model.

**Math / algorithm.**
- Offline: from calibration energy `e_j = E[h_j^2]`, assign channels to 4-groups by balanced partitioning so each group holds at most one top-quartile channel. Fold the permutation into the producer rows and consumer columns exactly.
- Epilogue: per row and per group of 4, keep the top 2 by `|h|` and emit FP8/FP4 values plus 2-bit metadata (`mma.sp` ordered-metadata layout).
- Fallback: the dropped-energy ratio `ρ_row = Σ_drop h^2 / Σ h^2`. If `ρ_row > 2%`, route the row to a dense GEMM on gathered rows.
- Speedup model: `1/(1 − f_g/2)`, where `f_g` is the FLOP share of gated-input GEMMs (about 25% under the assumed shape), giving +14%.

**Expected gain and cost.**
- Gain: +10% to +15% prefill on `sm_120` and `sm_121`, if sparse FP8/FP4 MMA is available on both.
- VRAM: compressed A plus metadata, smaller than the dense form.
- Risk: prefill KV changes slightly, so the KLD gate is mandatory, and layers can be selected individually.

**30-minute kill test.**
- Step 0: microkernel on both GPUs. **KILL** if sparse MMA is below 1.7× dense throughput, or the PTX path is unavailable.
- Step 1: median kept-energy per row with and without the permutation must be at least 97%.
- Step 2: 8K-token prefill, then 512 decode tokens, measuring decode-distribution KLD against a dense prefill.
- **PASS:** KLD at most 0.004 and prefill +8%. **KILL:** either condition missed.

---

## 6. Extreme Long Context

### W2-L1 · STATE-DIFF INDEX: the GDN write matrices are a free semantic retrieval index

**Hook.** A gated-delta layer is an associative memory: each span writes `Σ β v k^T` into the state. The write matrix of a span, compressed to rank 8, answers "did this span store something that matches query `q`?" as the readout magnitude `‖D_j q‖`. The chunked GDN prefill kernel already forms these matrices. That gives a 188 MB retrieval index for 4 M tokens with zero new parameters and model-native semantics; exact attention over the retrieved spans then finds the needle. This applies to every hybrid linear-attention model. Prior indexes (CERT-PAGE, ORTHO-HASH-INDEX, Surprisal Arena, ECPKV) are built from keys or surprisal. None reads the recurrence's own writes.

**Math / algorithm.**
- Span `j` covers `B = 2048` tokens. `D_j = Σ_{t∈j} β_t v_t k_t^T` per head (undecayed and unerased, so it is local). Store `R_j Σ_j` from a truncated SVD at rank `r = 8`. Because `P_j` is orthonormal, `‖D_j q‖ = ‖Σ_j R_j^T q‖`.
- Index layers: the 3 GDN layers immediately preceding the 3 deepest full-attention layers.
- Score: `score_j = Σ_{heads, idx-layers} ‖Σ_j R_j^T q_t^{GDN}‖`. If recall falls short, add a ridge-fitted linear map from full-attention `q` into GDN key space (offline).
- Attention set = sinks + 8K local window + top-`m = 8` spans, all with exact KV.

**Expected gain and cost.**
- Index: 192 KB per span, 188 MB at 4 M tokens. Scoring: about 96 M MACs per token (under 0.05 ms on `sm_120`).
- Attended KV per token: (8 × 2048 + 8192) × 10 KB = 251 MB, about +27% decode time at 2.5-bpw weights on both GPUs.
- KV storage at 4 M tokens (41 GB): resident on `sm_120` (96 GiB) and in unified memory on `sm_121` (128 GiB). On 24 GiB cards, a 4 GB VRAM LRU over host RAM, at about 1 new span per token (21 MB, 0.8 ms on PCIe 4).

**30-minute kill test.** RULER NIAH multikey-3 and multivalue at 512K and 1M on `sm_120`, where 10 GB of full KV fits as ground truth. Compare against Quest-style min/max page bounds at equal index memory.
- **PASS:** needle-span recall@8 at least 99% and accuracy within 1 point of full attention.
- **KILL:** recall below 95%, or worse than Quest at equal memory.

### W2-L2 · SLP-KV: grammar-compressed KV for repetitive million-token agent traces

**Hook.** Real 1–4 M-token contexts are agent trajectories, and they are massively repetitive: the same file re-read, the same test log, the same tool schema. A straight-line-program grammar compressor (Re-Pair) finds repeated substrings. RoPE is an exact rotation, so a repeated occurrence's keys can be rebuilt from a canonical pre-RoPE copy by rotating to the new position. Only the context-induced deviation needs storage, and it is often negligible, especially in lower layers. Compression theory meets positional algebra. This is distinct from INDUCTION-PIN, which pins attention targets: SLP-KV deduplicates storage. It applies to any RoPE model; MLA's decoupled RoPE dimensions work the same way.

**Math / algorithm.**
- Repeats: build a suffix array plus LCP over token IDs (SA-IS, about 1 s for 4 M tokens). Keep maximal repeats of at least 64 tokens. The canonical copy is the first occurrence.
- Per occurrence `i`, layer `ℓ`, and offset `u`: `K_{t_i+u}^ℓ = R(t_i + u) k̃^ℓ_{canon,u} + R(t_i + u) δ^ℓ_{i,u}`, and `V` is the same without rotation.
- Per (occurrence, layer) decision on cosine `c = cos(k̃_i, k̃_canon)` and the same for `v`:
  - `c ≥ 0.995`: pointer only.
  - `0.95 ≤ c < 0.995`: store `δ` at 2-bit with a per-head scale.
  - Otherwise: store full KV.
- Attention kernel: a page table of `(canonical page, rotation offset, optional δ page)` entries. The rotation is applied on load, which is free in register.

**Expected gain and cost.**
- On agentic coding traces with 50–80% token repetition, KV shrinks 2.5–5×. 4 M tokens drop from 41 GB to roughly 8–16 GB, which fits on 24 GiB cards with W2-L1 paging and stays fully resident on `sm_121`.
- Extra cost: one rotation and an optional δ add per loaded key, which is ALU in a bandwidth-bound kernel, so effectively 0%. Decode attention bytes fall in proportion on both GPUs.

**30-minute kill test.** Concatenate 20 SWE-agent trajectories to 512K–1M tokens. Measure the repeated fraction, per-layer `c` distributions, and the dedup ratio. Then measure attention-output relative error on 1,000 probe queries, and RULER NIAH with needles placed in repeated and non-repeated regions.
- **PASS:** at least 2.5× KV compression, at most 1% attention relative error, and NIAH within 1 point.
- **KILL:** under 1.5× compression, or more than 2% error.

---

## Run order (cheapest decisive kill first)

| Order | ID | Kill-test cost | Upside if it passes | Scope |
|---|---|---|---|---|
| 1 | W2-D2 ABFT-UNECC | 2 reboots plus a microbenchmark | +3–8% decode, +6% VRAM | `sm_120` |
| 2 | W2-P1 TOGGLE-TSP | Step-0 data-dependence probe | +4–8% prefill under the TDP cap | Universal |
| 3 | W2-Q2 SANDWICH | Eigen-spectra only | 2.45 → 3.16 bpw at 10 GiB | Universal MoE |
| 4 | W2-Z2 LOOP-GAIN | `ᾱ_h` histogram | −25–40% late-context KLD | Hybrid models |
| 5 | W2-D1 CHANNEL-COLOR | Gather microbenchmark | +8–15% decode | Universal MoE |
| 6 | W2-L1 STATE-DIFF INDEX | RULER at 512K / 1M | 4 M ctx with a 188 MB index | Hybrid models |
| 7 | W2-U1 ZIPPEL-STEP | 200 problems, 2 arms | +3–8 math points | Universal |
| 8 | W2-U3 GAUGE-ORBIT | 364 problems, 2 arms | +2–5 points, zero weights | Universal |
| 9 | W2-P2 HALF-GATE | Sparse-MMA availability probe | +10–15% prefill | Universal gated FFN |
| 10 | W2-Z1 MINIMAX-H | 6-layer slab | −20–35% worst-domain KLD | Universal |
| 11 | W2-L2 SLP-KV | Trace repetition statistics | 2.5–5× KV on agent traces | Universal RoPE |
| 12 | W2-Q1 CO-ROUTE LDLQ | Co-route histogram | −0.35 GiB at fixed quality | Universal MoE |
| 13 | W2-U4 HOMOTOPY-TRACK | 60 problems | +6–12 points on the counting subset | Universal |
| 14 | W2-U2 REPLICA-SWAP | 64 problems at matched budget | +3–6 points on AIME-class | Universal |