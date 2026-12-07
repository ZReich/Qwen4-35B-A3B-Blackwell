# Wave 10: 14 far-out moonshots (W10-U01 … W10-L02)

**What this is.** These are 14 untested proposals. No GPU results are claimed. I checked each one against the 643 excluded titles, by name and by mechanism. Where a nearby prior idea exists, the entry says what is different. Every gain is a design estimate that a `<30m` kill test confirms or rejects. Each entry reports `1x` single-stream first.

**Shared notation.** `V = 248K` vocabulary, `d = 4096`. `lm_head` is about `0.95 GiB` at FP8, which matches the measured `-970 MiB` host-rerank saving. Peak bandwidth is `1,792 / 273 GB/s` (`sm_120 / sm_121`). `τ` is the DFlash2 mean accepted length per verify cycle. `η0` is the chip-local two-load noise floor.

**First GPU slots.** Run **W10-Q01** first (decode-free ternary GEMV, which serves quality and speed together). Then **W10-Z01** (an `R²` check that runs on CPU in about 5 minutes and decides the P1-B0 rescue), then **W10-D02** (exact offline replay, no live risk).

---

## 1. Universal wildcard moonshots

### W10-U01 · `DFA-TILE-HEAD`: read only the `lm_head` tiles the grammar can emit

**Hook.** Constrained JSON and tool-call decoding computes all 248K logits and then masks most of them. If the vocabulary is permuted offline so each grammar state's legal tokens sit in a few contiguous 128-row tiles, the kernel can stream only those tiles. The output stays bit-identical.

**Math / kernel.**
- The grammar automaton has states `q` with legal sets `M_q ⊆ V`. Collect the 512 most-visited states `Q'` from 10K logged tool-call traces.
- Give each token a signature `σ(v) ∈ {0,1}^{|Q'|}` with `σ(v)_q = [v ∈ M_q]`.
- Choose the permutation `π` by a lexicographic sort on `(σ(v), freq(v))`. This greedily minimizes `J(π) = E_q[#tiles(π(M_q))]`.
- Store `lm_head` rows in `π` order. A 1 MiB id map translates indices.
- At verify time, advance the automaton over the drafted tokens to get states `q_1…q_B`. Read the tile union `T = ∪_p tiles(M_{q_p})`. If `|T| > 0.6·N_tiles`, run the dense kernel instead.
- Each legal row keeps the same per-tile dot product and reduction order. The logits are bit-identical, and illegal logits are `−∞` exactly as in the existing mask.
- Forced states (`|M_q| = 1`) skip `lm_head` entirely.

**Expected gain (`1x` first) and budget.**
- `lm_head` costs `0.53 ms` per cycle on `sm_120` and `3.5 ms` on `sm_121`.
- Let `φ` be the fraction of verify cycles whose union is at most 5% of tiles, and `s` the `lm_head` share of cycle time. Then gain `= 1/(1 − 0.95·φ·s)`.
- Design point `φ = 0.35`:
  - `sm_120` (`s ≈ 0.10`): `1x` JSON `+3.4%` (`696.5 → ~720`).
  - `sm_121` (`s ≈ 0.14`): `+4.9%` (`164.1 → ~172`).
- Extra VRAM is 0. DRAM energy drops. This is modest, but it is exact and works on any model.

**`<30m` kill test.**
- First 10 minutes: dump automaton states for 200 tool-call prompts, then compute `φ` and `s` from the timeline. **KILL** if `φ·s < 0.02`.
- Otherwise run A-B-B-A on JSON `1x`. **PASS** at `≥ +2.5%` on `sm_120` and `≥ +3.5%` on `sm_121`, with token SHAs identical on all 200 prompts.

### W10-U02 · `PAM3-SHAPED-WEIGHTS`: encode weights so the memory bus spends fewer joules

**Hook.** GDDR7 signals in PAM3, and per-burst I/O energy depends on the data pattern. Choose one of 16 XOR masks per 128 B tile offline so the stored bits favor low-energy symbols. The decoder undoes the mask with a single `LOP3`. Under a hard 300 W cap, the watts saved become SM clock.

**Math / kernel.**
- GDDR7 maps 3 bits to 2 PAM3 symbols, `s ∈ {−1, 0, +1}`.
- Measure a per-symbol and per-transition energy table `E(s), E(s→s')` using the kill test below.
- For each tile `b`, choose `m* = argmin_{m ∈ M16} Σ_bursts E(enc(b ⊕ m))`, where `M16` is a fixed set of 16 periodic masks. The 4-bit mask index costs 0.39% of bytes.
- Dequant becomes `w = LOP3(load, mask[tile])`: one instruction, bit-exact.
- `sm_121` uses LPDDR5x, which is NRZ with DBI. The same search runs with a DBI-aware toggle-count objective instead.

**Expected gain and budget.**
- Only power-capped phases benefit. Prefill on `sm_120` holds 300 W, while decode sits around 250–259 W and is not capped.
- If the board-power gap between best-pattern and random streaming at full bandwidth is `ΔP ≥ 15 W`, shaping recovers 30–50% of it, about 5–8 W.
- At the cap that is roughly `+2–3%` SM clock, so **PF16k `13.1K → ~13.4K`** and `1x` is unchanged (energy per token `−2–3%`).
- On `sm_121`, PF gains are only a power-cap effect. Expect `≤ +1%`.

**`<30m` kill test.**
- Stream 8 GiB buffers at fixed bandwidth with locked clocks. Fill them with all-zero, alternating, random, and mask-shaped random data. Read board power from NVML at 10 Hz over 60 s.
- **KILL** if `max ΔP < 6 W` between patterns. That result also covers the case where the controller scrambles data, which makes patterns invisible.
- **PASS** gate for a full trial: `ΔP ≥ 15 W`, then shaped weights reach PF16k `≥ +1.5%` under strict A-B-B-A at `≤ 300.00 W`.

### W10-U03 · `LUBY-RESTART-AGENT`: provably near-optimal restarts for heavy-tailed attempts

**Hook.** Hard verifiable tasks have heavy-tailed solve times: a run either finishes quickly or wanders off. Restart from the cached prompt state on the Luby schedule. That schedule is provably within `O(log)` of the best possible restart policy when the distribution is unknown.

**Math / algorithm.**
- Treat each attempt as a Las Vegas run. `T` is tokens until the verifier (tests or a checker) passes, with CDF `F`.
- A fixed cutoff `t` has expected total cost `ℓ(t) = (Σ_{j<t} (1 − F(j))) / F(t)`. The best fixed cutoff is `ℓ* = min_t ℓ(t)`.
- The Luby sequence `L = 1,1,2,1,1,2,4,1,1,2,1,1,2,4,8,…`, times a unit `u = 512` tokens, has expected cost `O(ℓ* log ℓ*)`. No universal strategy beats this order (Luby, Sinclair and Zuckerman, 1993).
- Run attempt `i` for at most `L_i·u` tokens, then restart with a fresh seed.
- A restart costs no prefill: restore the prompt-end KV prefix and GDN state snapshot. On Qwen4 with 30 GDN layers, 32 heads and `128×128` FP32 state, that is about 61 MiB.
- Once 20 or more episodes are logged for a task family, switch from Luby to the empirical `t*`.

**Expected gain and budget.**
- This is a quality-per-token gain at `B = 1`. Plain `1x` tok/s is unchanged (`300.1` / `65.85`). Bytes are zero beyond the 61 MiB snapshot.
- Example: if 30% of attempts solve within 4K tokens and the rest tail to 32K or more, a 32K budget with `t* = 4K` succeeds about `1 − 0.7^8 = 94%` of the time. A single long attempt gets about 30% plus its tail.

**`<30m` kill test.**
- Zero extra GPU. Replay logged traces offline: 40 LCB-hard and agentic tasks, 8 attempts each, 32K budget.
- Estimate `F`, then compute counterfactual pass rates for Luby and `t*` at equal tokens.
- **PASS** at `≥ +5` points absolute over both a single long attempt and equal-budget best-of-4. **KILL** if `F` is not heavy-tailed (`P(T > 4·median) < 15%`).

### W10-U04 · `BISIM-TABU`: never revisit an agent state that is behaviorally equivalent to one that failed

**Hook.** Agents loop by re-running a failing command, re-opening the same file, or retrying the same edit. Partition refinement on the episode's observed transition system finds behaviorally equivalent states exactly. Tool calls that lead back into a failed class then get penalized during constrained decoding.

**Math / algorithm.**
- An observation `o_t` is a normalized tool output: timestamps, paths and hex addresses stripped, then a multiset hash taken. The state is `s_t = (h(o_t), class(a_{t−1}))`.
- Build the labeled transition system `(S, A, →)` over the episode.
- Run Paige–Tarjan refinement each turn, in `O(m log n)` with `n < 10³`, which is microseconds of CPU.
- Call a class `C` *dead* if it was entered at least twice with no change in the progress predicate (test count, diff hash).
- If a proposed tool-call prefix maps by recorded transitions from a bisimilar state into a dead class, subtract `Δ = 4` nats from the tool-name and argument-prefix tokens. This reuses the U01 mask path, so it adds no kernel.

**Dedup.** `ANGLUIN-LSTAR` learns an environment automaton by queries, and `PERSIST-HOMOLOGY-LOOP` detects semantic loops geometrically. This idea does no learning or embedding: it is exact bisimulation over observed transitions plus tabu masking.

**Expected gain and budget.** Zero bytes and zero `1x` cost. Projected `−10%` agent tokens and `+3` points pass rate on loop-prone tasks.

**`<30m` kill test.**
- Replay 200 logged agent episodes and measure `ρ`, the fraction with two or more dead-class revisits. **KILL** if `ρ < 8%`.
- Then run 30 live SWE-style tasks. **PASS** at `≥ +3` points pass rate or `≥ −10%` tokens at equal pass rate.

---

## 2. Radical quantization and ultra-small sizing

### W10-Q01 · `TERNARY-GENERATOR-GEMV`: fold the codebook into the activation, then decode-free ternary GEMV

**Hook.** Store each 16-weight column block as `w = s·G·z`, where `G` is a small learned real matrix and `z` is a ternary vector. Since `yⱼ = sⱼ zⱼᵀ(Gᵀx)`, one tiny `Gᵀx` per 16-row chunk turns the whole expert GEMV into adds and subtracts. There is no trellis decode and no SMEM codebook. `CB_MCG` is not involved: the codebook is replaced at requant time.

**Math / kernel.**
- Per expert: `G ∈ R^{16×15}` in BF16 (480 B), `z ∈ {−1,0,1}^{15}`.
- 15 trits pack into exactly 3 bytes because `3^5 = 243 ≤ 256`, so each byte holds 5 trits. That gives **1.5 bpw**, plus one FP8 scale per column per 256 rows (`+0.03 bpw`). The 2.0 bpw variant uses `G ∈ R^{16×20}` with 20 trits in 4 bytes.
- **Search.** Minimize `(w − sGz)ᵀ H_b (w − sGz)` over trits. This is a constrained closest-vector problem, solved with Schnorr–Euchner K-best sphere decoding (`K = 64`) on the QR factor of `H_b^{1/2} sG`.
- **Fit `G`.** Alternate: fix `z` and solve the H-weighted least squares for `G` and `s`, 20 rounds.
- **Kernel at `B = 1`.** Compute `u = Gᵀx_chunk` (15 FMAs × 16 per chunk). Unpack `z` with a 512 B broadcast LUT (256 entries, 5 trits each). Accumulate `yⱼ += Σ_{i∈P_j} uᵢ − Σ_{i∈N_j} uᵢ`.
- **Verify block (`B_v = 16`).** `U = GᵀX` is `15×16`, and `Y += ZᵀU` runs as an FP4 MMA. `{−1,0,1}` is exact in E2M1, so `Z` introduces zero extra error.

**Expected gain (`1x` first) and budget.**
- Expert ALU per weight drops from about 5–8 ops (EXL3 trellis) to about 1 FADD, roughly `5×`.
- `sm_120`: EXL3 and FP8 decode run at about the same speed (`~300`), so qmmf is ALU- or latency-bound there, and qmmf is 46.2% of decode. If qmmf time halves, `1x` gains `~1/(1−0.23) = +30%`, so DFlash2 code `310 → ~400`.
- `sm_121`, which is bandwidth-bound: 1.5 bpw versus 2.633 bpw cuts expert bytes 43%.
- VRAM at 1.5 bpw, if experts dominate: `22.11·1.5/2.633 ≈ 12.6 GiB`. At 2.0 bpw: about 16.8 GiB. Watts follow the ALU drop.
- **Honest quality ceiling.** A learned ternary-coordinate code is probably 0.5–1 dB short of QTIP-class trellis at equal rate. The quality target is therefore set at 2.0 bpw: **Top-1 `≥ 98.0%`** against EXL3's `98.15%` at 2.633.

**`<30m` kill test.**
- Use one MoE layer with its 8 hottest experts. Calibrate on 4,096 tokens.
- Measure H-weighted relative MSE at 1.5 and 2.0 bpw against EXL3 at 2.0 (requant) and at 2.633.
- Microbenchmark the ternary GEMV against qmmf at equal output shape.
- **PASS:** MSE at 2.0 bpw `≤ 1.25×` EXL3-2.633, and kernel throughput `≥ 1.5×` qmmf. **KILL** if MSE at 2.0 bpw is above `1.6×` EXL3 at 2.0 bpw, or kernel speedup is below `1.2×`.

### W10-Q02 · `TRIT-LADDER`: one file that serves 10.5, 14 or 19 GiB by dropping ternary stages per expert

**Hook.** Stack Q01 codes as a residual ladder: a coarse ternary stage, then a refinement stage. Every prefix decodes on its own, and each stage costs one more add-only pass. At load time, a knapsack over gate mass × Fisher picks how many stages each expert gets, so one checkpoint fits any VRAM target.

**Math / kernel.**
- Stage 0 works on 32-weight blocks: `G₀ ∈ R^{32×25}`, 25 trits in 5 bytes, **1.25 bpw**.
- Stage 1 codes the residual `r = w − s₀G₀z₀` on 16-weight blocks: `G₁ ∈ R^{16×10}`, 10 trits in 2 bytes, **+1.0 bpw**.
- Output: `y = Σ_stages zₖ·(Gₖᵀx)` per stage. A skipped stage costs exactly 0 bytes and 0 FLOPs.
- **Load-time allocation.** `max Σₑ ΔKLₑ·xₑ` subject to `Σₑ bytesₑ·xₑ ≤ VRAM − fixed`, with `xₑ ∈ {0,1}` for stage 1. `ΔKLₑ` comes from a per-expert table measured as `gate_mass_e · tr(H_e Δ_e)`.
- Both stages are fitted jointly, so stage 0 is optimal standalone, not merely as a residual base. The loss is `L = λ·D₀ + D₀₁`, with `λ` swept.

**Expected gain and budget.**
- **1.25 bpw floor ≈ 10.5 GiB**, full ladder 2.25 bpw ≈ 18.9 GiB, and a 14 GiB mid point at about 1.67 average.
- `1x` speed follows Q01: stage-1 experts add about 0.67× of stage-0 ALU.
- **Honest limit.** A true 8 GiB target needs experts at or below about 0.9 bpw, plus shrunken dense and `lm_head`. That is out of reach for this design.

**`<30m` kill test.**
- Fit both stages on one layer's 8 hottest experts. Allocate under a 14 GiB-equivalent budget and measure KL at the layer output on 512 held-out tokens.
- **PASS:** KL (mixed 1.67 avg) `≤ 1.3×` KL (uniform EXL3 at 2.0 bpw), and stage-0-only KL `≤ 1.15×` a stage-0 code fitted alone (the ladder does not hurt the floor).
- **KILL** otherwise.

---

## 3. Failed-run zombie-synergy and zero-drift rescues

### W10-Z01 · `SHARED-EXPERT-ABSORB`: rescue `P1-B0` `17/20 → 19/20` at `73.16` by letting the always-on shared expert cancel FP4 error

**Hook.** `P1-B0`'s FP4 `down_proj` error is a function of the same residual input that the shared expert already reads at FP8 on every token. A closed-form, reduced-rank correction added to the shared expert's `down_proj` cancels the predictable part of that error for about 0.1% extra bytes.

**Math.**
- Routed error per token: `ε(x) = Σ_{e∈S(x)} g_e(x)·ΔW_{d,e} h_e(x)`, where `h_s(x)` is the shared expert's intermediate activation.
- Fit `ΔW_{d,s} = ABᵀ` (`r = 64`) to minimize `E‖ABᵀh_s + ε‖²_{H_out}`, with `H_out` the diagonal output Fisher of downstream layers.
- **Closed form (reduced-rank regression).** `Θ = C Σ⁻¹` with `C = E[ε h_sᵀ]` and `Σ = E[h_s h_sᵀ]`. Then `ABᵀ = P_r Θ`, where `P_r` projects onto the top-`r` eigenvectors of `H_out^{1/2} Θ Σ Θᵀ H_out^{1/2}`. `E[ε]` folds into a bias.
- **Ceiling:** `R² = tr(CΣ⁻¹Cᵀ)/tr(E[εεᵀ])`.
- This is zero drift by construction: it adds no randomness and no new path.

**Dedup.** `WYNER-ZIV-COSET-MOE` uses the shared expert as decoder side information for *coding*. `E24` uses the HC mixer. This idea is a regression-optimal *cancellation* through the shared expert's output map.

**Expected gain and budget.**
- Per layer `(4096 + d_s)·64` FP8 bytes, about 0.4 MiB; across 48 layers about 19 MiB per cycle. On `sm_121` that is `0.07 ms` against a ~55 ms cycle.
- **`1x` `73.16 → ≥72.9` on `sm_121`**, with C4 staying `≥ 228`.
- Target **Hard-20 `19/20`**.

**`<30m` kill test.**
- First 5 minutes, CPU only: from 2,048 teacher-forced tokens, compute per-layer `R²` and the optimal `Θ`. **KILL** if median `R² < 0.10`.
- Otherwise install the correction and run Hard-20 plus exact 6/6+6/6 on `sm_121`.
- **PASS:** `≥ 19/20`, `1x ≥ 72.5`, exact checks pass. **KILL:** `≤ 17/20`.

### W10-Z02 · `EVICTION-PROMOTION-KV`: lift `FWHT-16 sealkv3` `16/20 → 19/20` inside 24 GiB by promoting tokens that earned attention

**Hook.** Hard-20 contexts are short, so the 3-point loss comes from reasoning traffic, not needles. The tokens a chain of thought keeps re-reading, such as bindings and intermediate results, reveal themselves within a few thousand steps. Keep a recent FP8 window. When a token leaves the window, promote it to permanent FP8 only if its lifetime attention mass was high. Everything else drops to 4-bit sealkv3.

**Math / kernel.**
- Per QSA layer `ℓ`, keep an FP8 ring window `W = 4096`.
- The decode attention epilogue accumulates `A_t^{(ℓ)} = Σ_h Σ_{τ∈[t, t+W)} a_{τ,t}^{(h)}`: one atomic add per (layer, key-block) per step at block granularity of 16 keys.
- Prefill tokens get `A_t` from the QSA indexer's block scores, which already exist.
- On eviction: promote if `A_t ≥ θ_ℓ`, where `θ_ℓ` is the 95th percentile calibrated per layer. Promoted tokens go to an FP8 side pool. Everyone else gets FWHT-16 sealkv3.
- The attention gather picks the tier per key from a 1-bit map. Indexer and block selection are unchanged.

**Expected gain and budget.**
- With `K₄` the 4-bit KV footprint at C4@262K (say about 6 GiB), promotion adds `0.05·K₄` (FP8 costs 2× 4-bit) and the window is negligible. That is about +0.3 GiB, so **`22.78 → ~23.1 GiB ≤ 24.0`**.
- **`1x C1 @ 262K`:** `223.69 → ≥219` (at most 2% for mass accumulation).
- Target Hard-20 `19/20`, with the 255K Needle staying PASS.

**`<30m` kill test.**
- Two runs on `sm_120`: (a) window-only, `W = 4096` FP8 with the rest at sealkv3; (b) window plus promotion.
- **PASS:** (b) `≥ 19/20`, 255K Needle PASS, memory `≤ 24.0 GiB`.
- **KILL:** (b) `≤ 17/20`. That would mean the damage sits in mid-range tokens this policy cannot see. Hand off to L01.

---

## 4. Decode speed moonshots (`1x` first)

### W10-D01 · `TREE-GDN-SUPERPOSE`: tree verification for hybrid models as one GDN chunk with an ancestor mask

**Hook.** Hybrid GDN models verify draft *chains* because materializing a recurrent state per tree node is ruinous: 64 nodes × 64 KiB × heads × layers comes to about 3.75 GiB. A gated delta-rule over a tree, written in topological order, is exactly a chunked WY scan whose causal mask is replaced by an ancestor mask. A 48-node tree therefore costs about one 48-token prefill chunk of GDN.

**Math.**
- The recurrence is `S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, with output `o_t = S_t q_t`.
- In topological order, define the mask `M_{ij} = [j ∈ anc*(i)]` and path decay `Γ_{ij} = exp(Σ_{a∈path(j→i)} log α_a)` (prefix sums along tree paths).
- UT transform: `T = (I + stril(diag(β) K Kᵀ ⊙ Γ ⊙ M))⁻¹`. This is still lower-triangular in topological order, so it reuses the same solve.
- Outputs: `O = (Q ⊙ Γ_root) S_rootᵀ + ((Q Kᵀ) ⊙ Γ ⊙ M) Uᵀ`, with `U = T(diag(β)(V − (K ⊙ Γ_root) S_rootᵀ))`.
- QSA layers use a standard tree attention mask.
- The tree branches on DFlash2's per-position top-2 where `p₂ > 0.15`.
- Correctness bar: every node output matches sequential per-path recomputation within FP32 rounding.

**Dedup.** `W3-D01` defers outer products along a chain. `Y-Trident` budgets a tree by expert union but needs per-branch state. This idea is the ancestor-masked WY identity that removes per-branch state entirely.

**Expected gain and budget.**
- On `sm_120` at 300 W, which is latency-bound, a 48-node tree raises `τ` by about 1.25–1.40× and the cycle grows about 1.15–1.25× (wider MoE union plus GDN chunk). Net **`1x` `+10–20%`: `310 → ~350`** (code).
- **Honest:** this does not reach `606.8` alone. Stacked with Q01's `+30%`, the projection is about `450`.
- VRAM: `+48·d` activations, negligible. No state copies. On `sm_121` the tree costs union bytes, so run it only with the U01/Q01 byte savings.

**`<30m` kill test.**
- Offline, from logged chains on 64 prompts: lower-bound `τ_tree ≥ τ_chain + P(target token = DFlash2 2nd choice at first rejection)`.
- Kernel: tree-GDN at `N = 48` against chain-GDN at `N = 16`, with an exactness diff.
- **PASS:** `τ` lower bound `≥ +15%`, kernel time `≤ 1.3×`, maximum relative error `≤ 1e-6`. **KILL** otherwise.

### W10-D02 · `ONLINE-DRAFTER-BIAS`: the drafter learns the session's vocabulary from its own rejections (Spark)

**Hook.** Speculative decoding is lossless for any drafter distribution, so the drafter can be adapted mid-session with zero quality risk. A sparse vocabulary bias, updated from each verify verdict, learns repeated identifiers and APIs. On bandwidth-bound GB10, a higher `τ` converts almost one-for-one into tok/s.

**Math.**
- Sparse bias `b ∈ R^V` in a hash map of at most 64K entries, L2-resident. Drafter logits become `z^d_i + b`.
- At the first rejection position `j`, with target token `y*` and drafted token `ŷ`: `b[y*] += η(1 − p^d(y*))` and `b[ŷ] −= η·p^d(ŷ)`, with `η = 0.5`.
- On accepted positions where `p^d(y) < 0.3`, add `b[y] += η/4`.
- Decay `b ← 0.999·b` per cycle.
- Greedy output is identical because the target decides every token.

**Expected gain and budget.**
- Bytes are negligible: at most 64 B of sparse gathers per position.
- **`sm_121` `1x`:** `τ +8–15%` on agentic and code sessions, so `73.16 → ~80–84` on the P1-B0 base.
- **Honest:** reaching `119.8` needs this stacked with Q01's 43% byte cut. Projection: `~84 / 0.57·0.9 ≈ 120`, at about 90% bandwidth efficiency.
- `sm_120` gains about the same `τ`, roughly `+5–10%`.

**`<30m` kill test.**
- **Exact counterfactual replay.** Greedy output is fixed, so run the drafter offline at every position of 64 logged sessions. Simulate the bias updates and recompute acceptance exactly.
- **PASS:** replayed `τ ≥ +8%` on agentic sessions and `≥ +3%` on Hard-20 math, then live Spark `1x ≥ +6%` with identical output SHAs.
- **KILL:** replayed gain below `+4%`.

---

## 5. Prefill speed moonshots

### W10-P01 · `SR-A4-EXPERTS`: unbiased stochastic-rounded FP4 activations in MoE prefill (`sm_120`, at most 300 W)

**Hook.** Round-to-nearest FP4 activations inject *deterministic, input-correlated* bias that piles up coherently in the GDN state and the KV cache. Stochastic rounding keyed by token makes the error zero-mean and independent across tokens. GDN's long memory (`p90(α) ≥ 0.9991`, an effective window above 1,000 tokens) then averages that error away by about `√n`, instead of integrating a bias.

**Math / kernel.**
- `Q_SR(x) = ⌊x/Δ⌋Δ + Δ·[u < frac(x/Δ)]`, with `u = hash(token, layer, expert, lane)`. So `E[Q_SR(x)] = x`.
- GDN state contribution: `ΔS = Σ_t Γ_t δv_t k_tᵀ`. Under RTN, `‖E[ΔS]‖` grows with `n_eff`. Under SR, `E[ΔS] = 0` and the RMS grows only as `√n_eff`.
- Expert GEMMs run NVFP4×NVFP4 at 2× the FP8 MMA rate. Use the hardware SR conversion (`cvt.rs` with a random-bits operand) where `sm_120` exposes it, otherwise 2 ALU ops.
- GDN, QSA and the router stay FP8 or BF16. The scan is untouched, so `α` is respected.

**Expected gain and budget.**
- If MoE is about 55% of 16–32K prefill time on `sm_120`, then 2× gives `1/(1 − 0.275) = 1.38×`, so **PF16k `13.2K → ~18.2K`**. FP4 MMA also uses less energy per FLOP at the cap.
- **Honest:** `22.1K` needs another 1.21× from non-MoE work.
- `1x` decode is unchanged because the decode path is untouched. VRAM is 0.

**`<30m` kill test.**
- On 32 prompts at 16K, measure next-token KL against FP8 prefill for RTN-A4 (the killed P1 baseline) and SR-A4.
- **PASS:** `KL_SR ≤ 0.5·KL_RTN`, PF16k `≥ +25%`, Needles 5/5, Hard-20 `≥ 19/20`. **KILL** if `KL_SR > 0.8·KL_RTN`.

### W10-P02 · `TRIT-FP4-PREFILL`: Q01 weights run prefill on FP4 tensor cores with zero added weight error (Spark), gated by profile

**Hook.** With `W = G·Z` and ternary `Z`, the main prefill GEMM is `U·Z`, where `U = X·G`. Ternary values are *exact* in FP4 E2M1, so every dense and expert GEMM uses the FP4 tensor-core path and only `U` is quantized, to MXFP8. `P1-B0`'s flat Spark PF (`4,490`) shows MoE alone is not what binds Spark prefill. This idea converts the dense GDN, QSA and HC projections as well, behind a profile gate.

**Math.**
- Main product: `Y = (X_chunk·G_blk)·Z`, so `Z` is `{−1,0,1}` in FP4 (exact), `U` is MXFP8, and accumulation is FP32.
- The `X·G` pre-pass costs `n·d·15` MACs, about `15/d_out` of the main GEMM, which is negligible.
- Main GEMM FLOPs are `(15/16)×` dense, at the FP4 rate.
- Profile gate: let `f_lin` be the share of prefill time in linear layers (dense plus expert). Gain `= 1/(1 − f_lin(1 − 1/(2·16/15)))`.

**Expected gain and budget.**
- If `f_lin = 0.6` on GB10, **PF16k `4,490 → ~6,300`**. If `f_lin = 0.75`: about `7,100`, which beats LowKey88's `6,839`.
- VRAM follows Q01 (1.5–2.0 bpw). `1x` gains come from Q01.

**`<30m` kill test.**
- First 10 minutes: an nsys phase breakdown of the 16K prefill on `sm_121`. **KILL** if `f_lin < 0.45`, since no FP4 idea can then reach the target.
- Otherwise microbenchmark `U·Z` FP4 against the FP8 GEMM on the top-3 shapes. **PASS** at `≥ 1.8×` per GEMM and projected PF `≥ 6,839`.

---

## 6. Extreme long context and lossless KV

### W10-L01 · `ROPE-BAND-BITS`: why FWHT-16 loses retrieval, and the fix by water-filling across RoPE frequency bands

**Hook.** FWHT-16 spreads quantization noise evenly across the 16 dimensions it mixes, which span different RoPE frequencies. Long-range semantic matching lives in the low-frequency pairs, which barely rotate over 1M tokens and typically carry the largest `|q||k|`. Those pairs get starved while local high-frequency pairs get bits they do not need.

**Math.**
- A key is 64 complex pairs with `ω_i = θ^{−2i/128}`. Logit-error variance is `Σ_i w_i σ_i²` with `w_i = E|q_i|²` per (layer, head).
- With `σ_i² ∝ E|k_i|² 2^{−2b_i}`, reverse water-filling gives `b_i = b̄ + ½ log₂(w_i E|k_i|² / GM)`, clipped to `[2, 7]`, with `b̄ = 4`.
- Hadamard mixing happens only *within* bands of 8 adjacent pairs of similar `ω`. That keeps the transform's outlier-spreading benefit without crossing bands.
- Scales are per band per 64 tokens.

**Expected gain and budget.**
- The same 4.0 average bits gives the same VRAM (`22.78 GiB` at C4@262K, plus about 0.2% for band scales).
- `1x @ 262K` stays within 2% of `223.69`.
- Target Hard-20 `≥ 18–19/20` at 1M+, with 980K Needles held.

**`<30m` kill test.**
- From dumped Q and K for 2 QSA layers over 64K tokens, compute the weighted logit MSE for uniform FWHT-16 against band water-filling.
- **KILL** if the gain is below 1.5 dB.
- Otherwise run the full config. **PASS** at Hard-20 `≥ 18/20`, 255K Needle PASS, `≤ 24.0 GiB`.

### W10-L02 · `IMI-KV-8M`: an inverted multi-index over post-RoPE keys, with a certified bound on missed mass

**Hook.** Post-RoPE keys are fixed vectors, and the current query is fixed at decode, so attention top-k is an exact maximum-inner-product search problem. An inverted multi-index finds candidate keys in microseconds from about 25 MiB of centroids. Exact keys and values stream in from host (`sm_120`) or UMA (`sm_121`), and a per-cell radius bound certifies the attention mass that was skipped.

**Math.**
- Split each key `k = [k₁; k₂]` into 64-dim halves. Codebooks `C₁, C₂` hold 1,024 centroids each per (layer, head), from k-means on prefill keys.
- Each token gets a cell `(c₁, c₂)`, a 20-bit id, and inverted lists are grouped by cell. Each cell stores its residual radius `r_max(cell)`.
- At query time: tables `q₁·C₁` and `q₂·C₂` (2,048 dot products). The multi-sequence algorithm visits cells in descending order of `UB = q₁·c₁ + q₂·c₂ + ‖q‖·r_max`.
- Stop at `M = 4,096` candidates or when `UB < m − ln(N_rest/ε)`, where `m` is the running maximum logit.
- Exact attention runs over candidates, a 64K local window and sinks.
- Certificate: unvisited mass `≤ N_rest·e^{UB−m}/Z ≤ ε`.

**Expected gain and budget.**
- **GPU VRAM beyond weights:** centroids `2·1024·64·2 B × 96` (layer-heads) `= 25 MiB`, plus the 64K FP8 window and GDN state, about `< 1 GiB` in total.
- Per decode token: about 1 MiB of K+V candidates per layer-head, 100 MiB in total.
  - `sm_121` UMA: `0.37 ms`.
  - `sm_120` over PCIe 5: `~1.8 ms`, so the `1x` ceiling is `~300 tok/s` at 8M (about `140` measured, after compute).
- **Host tier:** 8M tokens at FP8 is about 120 GiB on `sm_120` (needs at least 192 GB of host RAM). **Honest:** Spark fits about 4M with EXL3 weights, not 8M.

**`<30m` kill test.**
- Build the multi-index for a synthetic 1M haystack on 2 QSA layers, with 200 queries and 5 planted needles.
- **PASS:** recall of the true top-64 attention keys `≥ 99.5%` at `M = 4,096`, certified `ε ≤ 1e-3` on at least 95% of queries, Needles 5/5, GPU KV footprint `≤ 2 GiB`.
- **KILL** if recall is below 98%.

---

**Stacking arithmetic for the two `1x` targets.**
- `sm_120`: Q01 (`+30%`) × D01 (`+15%`) × U01 (`+3%`) gives about `310 → ~425`. That reaches 70% of `606.8` at 300 W. The gap needs `τ` gains beyond D01 and D02.
- `sm_121`: Q01 (43% fewer bytes) × D02 (`τ +10%`) on the P1-B0 base gives about `73 → ~118–125`, roughly at the `119.8` target. It is credible only if Z01 holds 19/20 on that base.