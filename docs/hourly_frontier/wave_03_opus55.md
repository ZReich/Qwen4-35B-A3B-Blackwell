# Hourly Frontier Research Wave 3 (Moonshot Focus)

## 0. Working Assumptions (replace with the real `config.json` before any kill test)

| Item | Assumed value for `Qwen4-35B-A3B` | Derived quantity |
|---|---|---|
| Layers | 40 = 30 GDN + 10 full GQA attention (3:1) | |
| Hidden / routed expert FFN / shared FFN | 2048 / 512 / 1024 | 3.15M params per routed expert |
| Experts | 256 routed, top-8, plus 1 shared | 32.2B routed total, 1.0B routed active per token |
| Dense path (attn + GDN projections + shared expert) | about 1.45B | read every token |
| `lm_head` | about 0.31B | |
| Full-attention KV | 2 KV heads x head_dim 256 | 10,240 values/token. FP8 gives 10 KB/token, so 4M tokens = 41 GB |
| Decode bytes/token at 4.0 bpw | about 1.4 GB | Roofline: Spark 195 tok/s, Max-Q 1,280 tok/s |

Precision-rate rule used below: FP4 block-scaled MMA runs at 2x the FP8 rate on both `sm_120` and `sm_121`. Every artifact goes to `./wave3/<ID>/`.

---

## 1. Universal Wildcard Moonshots (4)

### W3-U1 BISECT-ROLLUP: optimistic-rollup fraud proofs between disagreeing reasoning traces

**Hook.** Arbitrum settles a dispute over a billion-step computation by bisecting the two parties' execution traces until a single step is in dispute. It then executes only that step on-chain. Here, when two traces reach different answers, we bisect their state checkpoints in O(log L) cheap equivalence queries. An expensive referee adjudicates the one divergent step, the losing trace is truncated there, and it is resampled. The method is universal because it needs only a sampler and a step-state protocol. It has not been tried because self-consistency treats a trace as an atomic vote. The rollup view treats a trace as an execution with a checkable transition function.

**Math / Algorithm.**
- Step protocol: every step ends with `STATE: {canonical facts}`. Trace A yields states `σ^A_0..σ^A_{L_A}`.
- Alignment: `j(i) = argmin_{|j − i·L_B/L_A| ≤ 3} d(σ^A_i, σ^B_j)`, where `d` is the Jaccard distance over sympy-normalized, sorted facts.
- Predicate: `agree(i) := Eq(σ^A_i, σ^B_{j(i)})`. Eq is canonical equality when both states parse. Otherwise it is a 1-token `SAME|DIFF` judge call on two states of at most 400 prefill tokens. Divergence is monotone because facts accumulate, so binary search finds `k* = min{i : ¬agree(i)}` in `⌈log2 L_A⌉` queries.
- Referee at `k*`: (a) tool execution (python/sympy) when the transition is computational; otherwise (b) local majority over 16 one-step continuations sampled from the agreed state `σ_{k*−1}`, using a shared prefix KV and a batched run. The loser is truncated at `k*−1` and resampled from the referee's fact.
- Tournament: cluster N traces by final answer, dispute the representatives of the top-2 clusters, and repeat until one cluster survives.
- Cost: `C = N·L̄ + R·(⌈log2 L̄⌉·c_judge + 16·c_step + c_resample)`. With `L̄ = 60` steps, each dispute costs 6 judge queries.

**Expected gain and cost.** Hypothesis: +4 to +8 solved per 40 AIME-class problems versus token-matched maj@N. The gain comes from cases where the plurality cluster is wrong and the fault sits in one step. VRAM: two copy-on-write branches plus the 16-way step batch, at most 1.2x the KV of maj@8. Max-Q: a judge call is a prefill of at most 400 tokens (about 20 ms). Spark: the 16-way step batch costs about 1.3x one stream, and a judge prefill takes about 150 ms. Total token overhead is about 1.25x.

**Dedup.** W2-M01 Disagreement Probes locates divergence. BISECT-ROLLUP adds the O(log L) adjudication protocol and loser truncation, and it never votes on whole traces.

**30-min kill test.** Use 40 AIME 2024/2025 and MATH-500 L5 problems where maj@8 shows at least 2 answer clusters. Compare maj@11 (token-matched) with BISECT over the same 8 traces. **Pass:** at least +4 solved, and the referee agrees with a 64-sample oracle at `k*` at least 80% of the time. **Kill:** fewer than +2 solved, or `k*` differs from the oracle's first-error step on more than 30% of disputes.

---

### W3-U2 TANNER-BP: LDPC belief propagation that recombines sampled programs

**Hook.** An LDPC decoder recovers a codeword by passing messages between bit nodes and parity checks. Here, N sampled programs are N noisy copies of an unknown correct program. Functions are the variable nodes and tests are the parity checks. The decoder finds the best recombination, such as function 1 from sample 3 and function 2 from sample 7. Best-of-N must pick a whole sample, so it cannot exploit the fact that each function is correct in some sample. This works with any code model.

**Math / Algorithm.**
- Interface pass: one call fixes the signatures and docstrings of F functions in a stub. N samples then implement the bodies against that stub.
- Variable node `f`: domain `D_f` = candidates deduplicated by normalized AST (`|D_f| ≤ N`).
- Check node `t`: public tests plus model-generated tests. Scope `S_t` comes from coverage tracing with `sys.settrace`. Factor `ψ_t(c_{S_t}) = exp(λ_t · pass)`, with reliability `λ_t = logit(ρ_t)` estimated by CodeT-style dual agreement.
- Evaluate `ψ_t` exhaustively when `Π_{f∈S_t}|D_f| ≤ 256` (subprocess, 50 ms timeout). Otherwise evaluate 256 sampled combinations.
- Decode: min-sum BP in the log domain for 20 iterations with damping 0.5, then MAP. Break ties by `Σ log π(candidate)`, then run a final full-test check.
- Gain model: `P_best = 1 − (1 − Π_f p_f)^N` versus `P_BP ≈ Π_f [1 − (1 − p_f)^N] · P(tests discriminate)`. With F=4, p_f=0.5 and N=8, this goes from 40% to as much as 98%.

**Expected gain and cost.** No VRAM change and the same GPU cost as best-of-N. Test execution runs on the CPU, about 10 s per problem on a pool of 32 workers. The relative cost is identical on Max-Q and Spark.

**Dedup.** CodeT ranks whole solutions. ČECH-REPAIR glues local repairs inside one program. TANNER-BP recombines across independent samples using BP over a Tanner graph derived from coverage.

**30-min kill test.** Use 50 LiveCodeBench-hard and CodeContests problems with a forced decomposition into at least 3 functions, N=8, scored on hidden tests. Arms: single sample, CodeT best-of-8, TANNER-BP. **Pass:** TANNER-BP beats CodeT by at least 5 pass@1 points, and the decomposition prompt costs at most 3 points of single-sample accuracy. **Kill:** a gain below 2 points, or a decomposition tax above 3 points.

---

### W3-U3 TROPIC-TRANSPOSE: transposition tables and max-plus dynamic programming for reasoning search

**Hook.** Chess engines merge positions reached by different move orders. LLM tree search (ToT, MCTS, beam) never does this, so "solve for x, then y" and "solve for y, then x" grow separate subtrees. That is exponential waste. Here, the reasoning state is canonicalized, equivalent states are merged, and values are backed up in the tropical `(max, +)` semiring. Search becomes dynamic programming on a lattice. The method applies to any sampler with a math or code verifier.

**Math / Algorithm.**
- Canonicalizer κ: equations become `simplify(lhs − rhs)` normalized to the primitive part with sorted symbols. Inequalities get the same treatment with a sign. Numbers become exact rationals at a tolerance of 1e-9. A code state becomes (normalized AST hash of the touched files, test-status bitvector). The node key is `H = BLAKE3-128(sorted κ(facts))`.
- Edge score: `r(s,a) = log π(a|s)/|a|^{0.5} + λ·v(s')`, where `v` is a verifier/PRM/tool check and λ = 1.
- Tropical backup in topological order: `V(s) = ⊕_a ( r(s,a) ⊗ V(s') )` with `⊕ = max` and `⊗ = +`. A terminal node gets 0 if verified and −∞ if refuted.
- Expansion: select by UCT using visit counts summed over all merged parents, then sample k=4 next steps. If `H(s')` already exists, add only an edge. No new node and no re-expansion.
- Representative history: each node keeps its max-V parent path as its KV prefix. Other parents link to it via copy-on-write. KV is never merged across different texts; only search statistics merge.
- Reduction: m commuting independent steps collapse from m! histories to 1 state.

**Expected gain and cost.** Effective depth grows by `log_k(merge factor)`. Expected merge rate is 20–40% on multi-step algebra and combinatorics, worth +3 to +6 solved per 30 problems at equal tokens. Hashing costs microseconds. VRAM is lower than plain tree search because only representative histories hold KV. Max-Q sustains 64 live branches; Spark sustains 16.

**Dedup.** QUOTIENT-DPP quotients equivalent final answers to diversify samples. REPLICA-SWAP runs MCMC over traces. TROPIC-TRANSPOSE merges intermediate states inside one search and applies max-plus DP.

**30-min kill test.** Use 30 olympiad algebra and number-theory problems with sympy-parsable steps, 100K tokens per problem, and run search with and without transposition. **Pass:** a merge rate of at least 25% and at least +3 solved. **Kill:** a merge rate below 10% (the canonicalizer is too fine to matter), or accuracy within ±1 problem.

---

### W3-U4 MVDR-BEAM: radar beamforming across lockstep paraphrase streams

**Hook.** A radar array does not average its antennas. Its MVDR weights null correlated interference. Here, M=4 paraphrased or role-varied prompts of one task decode in lockstep. At each step, their next-token log-prob vectors are fused with MVDR weights computed from the running cross-stream error covariance, and the fused token is committed to every stream. Plain prompt ensembling assumes independent errors. MVDR cancels the errors the streams share. The output is one coherent trace, which works for open-ended code where voting fails.

**Math / Algorithm.**
- Each stream m produces `ℓ_m ∈ ℝ^V`, modeled as `ℓ_m = ℓ* + n_m`.
- Covariance: over a sliding window of W=256 committed steps, take residuals `ρ_{m,t} = ℓ_{m,t}[y_t] − (1/M)Σ_m ℓ_{m,t}[y_t]`, then `R = (1/W) Σ_t ρ_t ρ_tᵀ + δI` with `δ = 0.1·tr(R)/M`.
- Weights: `w = R^{−1}1 / (1ᵀR^{−1}1)`, clipped at `w_m ≥ −0.25` and renormalized.
- Fusion on the union of each stream's top-64: `ℓ = Σ_m w_m ℓ_m`, then a log-softmax and sampling. Uniform weights are used for the first 32 steps.

**Expected gain and cost.** With M=4, the dense path (0.73 GB at 4 bpw) and `lm_head` (0.16 GB) are read once. The routed-expert union grows from about 8 to about 20 per layer, which is 1.26 GB. A step therefore moves 2.14 GB versus 1.38 GB, or 1.55x. Batched maj@4 has the same step cost but yields 4 traces, so the fair comparison is MVDR@4 versus maj@4 at equal wall time. VRAM: M prompt KVs, since the prefixes differ. The 1.55x applies to both Max-Q and Spark because both are bandwidth-bound at M=4.

**Dedup.** GAUGE-ORBIT checks answer-level consistency across symmetry transforms. MVDR-BEAM is token-level fusion with interference-nulling weights.

**30-min kill test.** Use 100 LiveCodeBench problems and 60 MATH-500-hard problems. Arms: single stream, uniform fusion@4, MVDR@4, maj@4 (math only). **Pass:** MVDR beats uniform by at least 2 points and single by at least 4 points, and matches or beats maj@4 on math. **Kill:** MVDR is no better than uniform. In that case the covariance adds nothing, and the known uniform method stays the fallback.

---

## 2. Ultra-Small Quant Sizing (2)

### W3-Q1 GATE-WATERFILL-0: domain-profiled reverse water-filling over experts with a zero floor

**Hook.** A deployment that runs agentic coding and math uses a skewed subset of 256 experts. Reverse water-filling across heterogeneous sources has a closed-form coding gain, and its water level naturally drives some experts to 0 bits. Those experts are retired and the router is masked so it refills from the next rank. The claim: the 35B model is about 18B of experts for your workload. The method is universal across MoE families (DeepSeek, Qwen, GLM, MiniMax).

**Math / Algorithm.**
- Importance of expert e, layer l, matrix m ∈ {gate, up, down}: `a = p_e(D) · E_D[g_e² | routed] · tr(H_{e,m}) · σ²_W · κ_l`. Here `p_e(D)` is the routing frequency on domain traces D, and `κ_l` is the layer KL sensitivity from unit noise injection.
- Distortion model `D(b) = 2^{−2b}` (QTIP is near-Gaussian). Minimize `Σ n_i a_i 2^{−2b_i}` subject to `Σ n_i b_i = B`, giving `b_i* = clip(½ log2(a_i/θ), 0, 4)`. Snap to the grid {0, 1.25, 1.5, 2, 2.5, 3, 4} by greedy Lagrangian marginal gain, and bisect on θ to hit the budget B.
- Coding gain: `Γ = ½ log2(AM(a)/GM(a))` bits/weight. For a lognormal `a` this is `σ_ln² / (4 ln 2)`, so σ_ln = 1.5 gives 0.81 bits.
- `b = 0` retires the expert: router logit set to −∞, top-8 refilled. Optional 10-minute router-only retune by KL to the BF16 teacher on D (21M params).
- Off-domain cost is reported on a 2K-token general canary.

**Expected gain and cost.** At an average of 1.8 bpw on experts: 32.2B x 1.8/8 = 7.25 GB. Add the dense path at 4.5 bpw (1.1 GB) and embeddings/head at 4 bpw (0.3 GB) for **8.7 GB = 8.1 GiB**, which fits a 16 GiB card with 6 GiB left for KV. Decode bytes on routed experts drop in proportion to the bit cut. Retired experts are never read. Spark's roofline rises about 1.4x versus a 4 bpw build. The only kernel change is a per-expert bitrate table, so the cost is identical on `sm_120` and `sm_121`.

**Dedup.** NEURON-WATERFILL allocates within a matrix. This allocates across expert-matrices, with a domain-conditioned gate-energy importance and a zero floor that retires experts.

**30-min kill test.** Measure `a` on 1M domain tokens (about 10 min) and compute σ_ln and the predicted Γ. **Immediate kill** if Γ < 0.15 bits. Otherwise, quantize 4 representative layers at allocated-1.8 and uniform-1.8 with the rest kept in BF16, then compare layer-local KL on held-out domain tokens. **Pass:** allocated-1.8 KL is at most uniform-2.4 KL. **Kill:** allocated-1.8 KL exceeds uniform-2.1 KL.

---

### W3-Q2 POLAR-SC: polar lossy source codes for weights, with an XOR-butterfly dequant

**Hook.** Polar codes are provably rate-distortion optimal for lossy source coding under successive-cancellation-list (SCL) encoding (Korada–Urbanke). Their lossy decoder is only the Arıkan butterfly `x = u·G_N`, a network of XORs. The expensive part (SCL search) happens offline. The cheap part (butterfly) runs at inference. Nobody has tried this because LLM quantization grew from vector-quantization lineages (E8, trellis) rather than channel coding. A win also roughly halves dequant ALU work, which matters for compute-bound prefill.

**Math / Algorithm.**
- Domain: RHT-incoherent weights, blocks of `N = 2^12`, 8-PAM with 3 set-partitioned binary levels. Level rates come from the backward test channel by density evolution, for example (0.35, 0.75, 0.90) for R = 2.0 bpw. The frozen set `F_ℓ` per level is fixed and shared.
- Encoder (offline): SCL with list 32 per level, Hessian-weighted, with BlockLDLQ feedback across blocks (`x̂_block ← x_block + E_prev·L` as in QTIP).
- Decoder: `x^{(ℓ)} = u^{(ℓ)} G_N` with `G_N = F^{⊗12}` and `F = [[1,0],[1,1]]` over GF(2). Stages 1–5 are intra-word bit ops (`x ^= (x & m_s) << s`). Stages 6–10 are `__shfl_xor_sync`. Stages 11–12 are cross-register. Then `w = scale · PAM(x¹,x²,x³)` via an 8-entry LUT.
- Op count: about 12 stages x 3 levels / 32 bits per op, roughly 1.2 integer ops per weight plus the LUT. QTIP 1MAD/3INST needs about 3–4.

**Expected gain and cost.** The target closes 50–70% of QTIP's roughly 0.4 dB gap to `D(R)` at 2.0 and 1.5 bpw. That is 5–8% lower MSE, or about 0.05–0.07 bpw at equal quality. Dequant ALU drops about 2x, which pays off in `sm_120` and `sm_121` prefill where dequant shares issue slots with MMA. The random-access granule is 4096 weights (1 KB at 2 bpw), which fits GEMV and GEMM tiles. VRAM does not change at equal bpw. This is a probable kill; it is listed because a win compounds on both axes.

**30-min kill test.** Run the SCL encoder on 2^20 iid Gaussian samples and on 4 real expert matrices with Hessians at R ∈ {1.5, 2.0}, and compare with QTIP bitshift L=16. Also run an `sm_120` microbenchmark of butterfly dequant against QTIP dequant throughput. **Pass:** at least 5% MSE reduction at both rates, and at least 1.5x dequant throughput. **Kill:** less than 3% MSE gain.

---

## 3. Zero-Drift / Anti-Intelligence-Loss (2)

### W3-Z1 MEAN-FIELD-BIAS: per-expert first- and second-order quantization-noise correction

**Hook.** Random quantization errors add in quadrature across 40 layers. Mean errors add linearly. GPTQ/LDLQ minimizes the total error but leaves a residual mean term on each expert's routed-input distribution. The SiLU curvature also turns zero-mean noise into a biased output. Both biases are computable offline and cancellable at runtime, which removes the coherent drift that flips hard-math tokens late in a trace. It applies to any quantized SwiGLU MoE or dense model.

**Math / Algorithm.** For routed expert e with quantization errors `E_g, E_u, E_d` and routed-input mean and covariance `μ_e, Σ_e`:
- First order (DFQ-style bias correction, transplanted to routed experts): `b_g = E_g μ_e` and `b_u = E_u μ_e`, applied as `ĝ ← Ŵ_g x − b_g` and `û ← Ŵ_u x − b_u`. For the down projection, use the mean of the intermediate activation `μ_a = E[silu(g)⊙u | routed]`, so `b_d = E_d μ_a`.
- Second order (new): let `δ = E_g x` and `ε = E_u x`, with `v_i = Var(δ_i) = (E_g Σ_e E_gᵀ)_ii` and `c_i = Cov(δ_i, ε_i) = (E_g Σ_e E_uᵀ)_ii`. Then `E[silu(g_i+δ_i)(u_i+ε_i)] ≈ silu(g_i)u_i + ½ silu''(g_i) v_i u_i + silu'(g_i) c_i`. At runtime, compute `a_i ← silu(ĝ_i)û_i − ½ silu''(ĝ_i) v_i û_i − silu'(ĝ_i) c_i`, a fused elementwise epilogue.
- Calibration accumulates the moments of `(Ŵ − W)x` directly per routed token. This needs no full Σ: the BF16 model (70 GB) and the quantized model (10 GB) fit together on Max-Q.

**Expected gain and cost.** Storage per expert: `b_g, b_u, v, c` (512 each) and `b_d` (2048), so 8 KB in FP16, or 84 MB total. Decode traffic: 8 x 8 KB x 40 layers = 2.6 MB/token (+0.2%). Hypothesis: 15–35% lower `KLD_net` at 2–3 bpw, with a larger relative cut in late-trace `n_10` because the coherent term dominates there. The epilogue costs about 6 FLOPs per intermediate element, negligible on both `sm_120` and `sm_121`.

**30-min kill test.** Use the 2.5 bpw build. Collect moments over 512K routed tokens (about 5 min), then evaluate KLD against BF16 on 200K math and code CoT tokens and `n_10` on 200 GSM8K/MATH-hard items. **Pass:** `KLD_net` drops at least 15% and `n_10` drops at least 20%. **Kill:** a KLD drop below 5%.

---

### W3-Z2 DAGGER-QUANT: on-policy distillation of the quantized student's continuous parameters

**Hook.** Imitation learning showed that off-policy training compounds error as `O(εT²)`, while on-policy (DAgger) training achieves `O(εT)`. Every quantization calibration is off-policy: it fits on states the BF16 model visits. A drifting quantized model visits other states during a 16K-token proof. Fix it the DAgger way. Roll out the quantized student, score its own trajectories with the BF16 teacher, and tune only cheap continuous parameters. The weights stay frozen in their codes. This applies to any quantized model.

**Math / Algorithm.**
- Parameters θ: RMSNorm gains (2 x 40 x 2048 = 164K), per-expert output gains `s_e` (10,240), and per-layer residual scales (40). That is about 175K parameters.
- Loss: `L(θ) = E_{y∼π_θ^q} [ Σ_{t} w_t · KL(π_θ^q(·|y_{<t}) ‖ π^{fp}(·|y_{<t})) ]`, with position weights `w_t = 1 + t/4096` that emphasize late tokens.
- Loop: 8 student rollouts of 4K–8K tokens per step on hard math and coding prompts, then one teacher prefill to score them. Backprop runs through the frozen dequantized student, with no straight-through estimator because θ is continuous. Adam at lr 3e-4 for 150 steps. Every 25 steps, mix in 25% teacher-forced FP traces to anchor.
- Baseline: the same θ tuned off-policy on FP traces only.

**Expected gain and cost.** Zero inference cost, since everything folds into existing parameters. Training memory on Max-Q: the BF16 teacher (70 GB), the student (10 GB) and activations fit in 96 GB with gradient checkpointing. Spark (128 GB) also fits, at about 5x the wall time. Hypothesis: KLD at positions beyond 4K drops 25–40% beyond what off-policy tuning achieves, and the divergence-onset position `t*` moves at least 2x later.

**30-min kill test.** Run 15 minutes of training on each arm (on-policy and off-policy), then evaluate on 30 held-out AIME-hard prompts: KLD on positions 4K–16K and accuracy. **Pass:** on-policy KLD(t > 4K) is at least 25% below off-policy. **Kill:** on-policy improves on off-policy by 5% or less.

---

## 4. Decode Speed (2)

### W3-D1 UNION-COVER: set-cover routing steering for batched agentic decode

**Hook.** In batched decode (B = 32 agent sessions), the routed-expert union per layer, not the token count, sets bytes and power. With 256 experts and top-8, about 96 experts per layer are singletons, each read for one token. Many sit at ranks 7–8 with tiny gates while that token's rank-9 to rank-12 alternatives are already in the union. Swapping them under a per-token KL budget deletes whole 1.57 MB expert reads. That cuts both the bandwidth wall and the 300 W power wall. It applies to any MoE serving stack.

**Math / Algorithm.**
- Per layer, token b has router probabilities `p_b` and top-8 set `S_b`. The union is `U = ∪ S_b`, expert counts are `c_e`, and the cost is proportional to `|U|`.
- Greedy cover in O(B·256): for each singleton or doubleton expert e (`c_e ≤ 2`), for each selecting token b with `rank_b(e) ≥ 6` and `p_b(e) ≤ τ`, find `f ∈ U \ S_b` with `rank_b(f) ≤ 12` and `p_b(f)/p_b(e) ≥ 0.7`. Swap if every selecting token can, and charge `KL(p_b^{S_b} ‖ p_b^{S'_b})` against a per-token budget ε. Iterate until no swap fits.
- Uniform-routing estimate at B=32: `E|U| = 256(1 − (31/32)^{32}) ≈ 163`, with about 96 singletons. If 40% are swappable, `|U|` falls from 163 to about 125.
- The per-batch dependence breaks bitwise determinism. Gate it behind a server flag and keep the exact path as the default.

**Expected gain and cost.** At B=32 and 4 bpw, routed-expert bytes per step are about 163 x 1.57 MB x 40 = 10.2 GB, versus about 0.9 GB for the dense path. Removing 23% of the union cuts step time about 21%, or +27% throughput on Max-Q. Real routing is skewed, so the expected gain is 10–20%. DRAM energy drops in proportion, which relieves the 300 W cap. On Spark, the same fraction applies at smaller B. Router compute added is negligible, and the cost is identical on both architectures.

**Dedup.** NEON-20/OPUS-17 shape the MTP draft trees of one stream around the expert union. UNION-COVER perturbs the routing of many independent streams.

**30-min kill test.** Replay router logs from real B=32 agentic traces offline to get `|U|` reduction as a function of τ. Then run live on Max-Q: measure tok/s and per-token KLD against exact routing, plus 50 LiveCodeBench problems. **Pass:** at least 12% throughput gain at KLD ≤ 0.002 nats/token, and LCB within ±1. **Kill:** less than 6% gain, or KLD above 0.005.

---

### W3-D2 SIGNIFICANCE-SPLIT: concurrent CPU/GPU residual bit-planes for 12–16 GiB cards

**Hook.** Consumer offload today moves whole experts to the CPU, and the CPU's DDR5 bandwidth becomes the wall. Instead, split by significance. A 2 bpw base of every expert stays in VRAM and the GPU computes it. A 2 bpw residual stage lives in host RAM, and the CPU computes it concurrently on the same 8 routed experts. Effective bandwidth becomes VRAM plus DRAM, and quality approaches a single-stage 4 bpw model. It works for any MoE on any PCIe GPU. It gives no gain on Spark, where the CPU and GPU share one 273 GB/s pool, so Spark is excluded by construction.

**Math / Algorithm.**
- Two-stage QTIP in one RHT domain: `Ŵ = Q₁(W) + Q₂(W − Q₁(W))`, both stages at 2.0 bpw.
- Per layer: the GPU runs the router and sends 8 indices plus x (4 KB) over PCIe. The GPU computes `Q₁` gate/up while the CPU computes `Q₂` gate/up (AVX-512 LUT GEMV over 8 x 2 x 2048 x 512 x 2 bits = 4.2 MB) and returns 8 KB. The GPU forms `a = silu(ĝ)⊙û`. The down projection repeats the split (2.1 MB on the CPU).
- Latency per layer: about 60 µs (gate/up) + 30 µs (down) of CPU compute at about 70 GB/s, plus 4 PCIe hops of about 10 µs, for about 130 µs. Over 40 layers that is about 5.2 ms/token, or about 190 tok/s.
- Deadline mode: if the CPU result misses a 150 µs deadline, the GPU proceeds with `Q₁` alone, so output degrades gracefully instead of stalling.

**Expected gain and cost.** VRAM: experts at 2 bpw (8.05 GB) plus the dense path at 4.5 bpw (1.1 GB) is 9.2 GB, which fits 12–16 GiB cards with room for KV. Host RAM: 8 GB of residuals. Comparison: llama.cpp with experts on the CPU at 4 bpw reads 12.6 MB per layer, about 7.2 ms of compute plus overhead, or about 100 tok/s. SIGNIFICANCE-SPLIT gives roughly 1.9x at near-equal quality. GPU-only 2 bpw is faster (about 300 tok/s) but measurably dumber.

**30-min kill test.** On an RTX 4090 with DDR5: (1) microbenchmark the CPU 2-bit LUT GEMV throughput and the PCIe round-trip latency with pinned buffers; (2) offline, compare MSE and layer KL of two-stage 2+2 QTIP against single-stage 4 bpw on 4 layers' experts. **Pass:** the projected rate is at least 1.6x llama.cpp's `-ot exps=CPU` at 4 bpw, at least 150 tok/s, and two-stage KL is at most 1.15x single-stage 4 bpw. **Kill:** less than 1.2x speedup, or two-stage KL above 1.3x.

---

## 5. Prefill Speed (2)

### W3-P1 PRECISION-HORIZON: distance-graded FP4 prefill with Freivalds tile certificates

**Hook.** Prefill error matters only through the KV and GDN state that decode later reads, and decode weights the last few thousand prompt tokens (the question and instructions) most. So prefill far tokens with W4A4 NVFP4 at 2x the FP8 MMA rate, and prefill the last H tokens in FP8. A randomized Freivalds-style projection certifies every FP4 tile's activation-quantization error at about 3% overhead. Only tiles that fail the certificate are recomputed. It applies to any model on FP4-capable silicon, and builds on the FP4-native QTIP weights already built.

**Math / Algorithm.**
- Token t at distance `D_t = T − t` from the prompt end. If `D_t > H` (H = 4096), use NVFP4 activations x NVFP4 weights for all expert and dense GEMMs. Otherwise use FP8. Attention stays FP8/BF16.
- Tile certificate (tile of M=128 tokens x N=256 outputs, k=4 Rademacher vectors `r`): `ê = ‖rᵀ(X − X̃)Ŵ‖ / ‖rᵀ X Ŵ‖`, computed as `(rᵀX)Ŵ − (rᵀX̃)Ŵ` in FP16. The cost is `O(k·K·N)`, which is k/M = 3% of tile FLOPs. If `ê > η` (η = 0.02), recompute the tile in FP8.
- This differs from ABFT checksums, which detect hardware faults. Here the projection gates precision escalation.

**Expected gain and cost.** For a 64K prompt, 94% of tokens go through FP4. GEMMs take about 60–70% of prefill time up to 32K, so the expected end-to-end gain is 1.4–1.5x with recompute at 2–5% of tiles. Max-Q is power-capped at 300 W, and lower energy per FLOP in FP4 reduces clock throttling, a likely bonus. Spark (`sm_121`) gets the same 2x MMA ratio with a similar fraction. VRAM gains an FP16 `rᵀX` buffer of k x K per tile.

**30-min kill test.** Use 50 prompts of 32K (LongBench-v2 and RULER) plus 20 repository-scale code prompts. Measure prefill tok/s and the KLD of the next 1K decoded tokens against an all-FP8 prefill. **Pass:** at least 1.35x prefill, KLD ≤ 0.003, and RULER NIAH at 32K unchanged at 100%. **Kill:** KLD above 0.01, or speedup below 1.2x.

---

### W3-P2 GDN-SCOUT: GDN delta-rule surprise as a free sparsity map for full-attention prefill

**Hook.** In a hybrid stack, each full-attention layer sits after GDN layers whose delta rule already computes, per token, how badly the linear memory predicted that token's value: `v_t − S_{t−1}k_t`. High-surprise tokens are exactly what the recurrent state failed to absorb, so the next full-attention layer must retrieve them exactly. Low-surprise tokens are already in the state. This signal is free because the kernel computes it anyway. Nobody has exploited signals across layer types, because hybrid linear+full MoEs are new.

**Math / Algorithm.**
- GDN update: `S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`. Surprise: `σ_t = β_t ‖v_t − α_t S_{t−1} k_t‖`, emitted by the chunked kernel's epilogue at about 1 FLOP per element.
- Block score for 64-token key block B: `Σ_{t∈B} σ_t` summed over the GDN heads mapped to each KV group of the next full-attention layer.
- Sparse pattern per query block: sinks (64) plus a local window (2048) plus the top-ρ fraction of key blocks by surprise (ρ = 10%) plus the top-8 blocks by `q̄·k̄` as a fallback. Run a block-sparse FlashAttention over this mask.
- Attention FLOPs at L = 128K: about 2.1K + 12.8K keys per query versus an average of 64K under dense causal attention, a 4.3x cut.

**Expected gain and cost.** At 128K, attention is about 65% of prefill time, so the end-to-end gain is about 2x. It is 1.2–1.4x at 32K. The overhead is one block-score reduction and a top-k per layer, under 1%. Decode is unchanged because only the prompt KV of later layers is affected. Spark shows the same proportional gain.

**30-min kill test.** On 20 prompts of 64K, compute exact attention mass per key block for every full-attention head, then measure mass coverage at a 10% block budget for surprise selection versus block-mean selection. **Pass:** surprise plus local selection covers at least 97% of exact mass and beats block-mean by at least 3 points; end-to-end RULER at 128K drops at most 1 point at a prefill speedup of at least 1.7x. **Kill:** coverage below 90%, or no better than block-mean.

---

## 6. Extreme Long Context (2)

### W3-L1 REMAT-FAULT: store token IDs instead of far KV, and page-fault exact windows back in

**Hook.** An OS does not keep every page in RAM. It keeps the backing file and faults pages in. At 4M tokens, the backing store here is token IDs (4 bytes/token = 16 MB). Exact full-attention KV is kept only for a recent window. The GDN layers (75% of the stack) carry the gist of everything. When a lexical or attention trigger fires, exact KV windows are re-prefilled from the token IDs. A pure-attention model collapses without far KV. A hybrid model does not, because its recurrent state already summarizes evicted content.

**Math / Algorithm.**
- Tiers: T0 in VRAM holds FP8 full-attention KV for the last W = 256K tokens (2.6 GB) plus the GDN states (about 31 MB). T1 holds all token IDs (16 MB). T2 is a reused FM-index over T1 (BWT-CONE index, about 0.6 bytes/token). T3 is a cache of faulted windows: up to 32 windows x 2K tokens x 10 KB = 655 MB.
- Triggers: (a) prefetch: FM-index/BM25 search of the last 512 prompt tokens, top-16 windows; (b) every 16 decode tokens, search the last 8 generated tokens (n ≥ 4) and fault any hit outside W; (c) starvation: if an offline-identified retrieval head puts more than 0.5 of its mass on the oldest 1% of W, fault the region before it.
- Rematerialization of window `[a − 1024, a + 1024)`: prefill through all 40 layers from a 4K local warm-up `[a − 5K, a − 1K)`. GDN starts from zero state, and full attention sees the local 6K span plus sinks. The core 2K tokens' KV enters T3 at their true absolute RoPE positions, with the configured YaRN scaling.
- Decode softmax is exact over sinks ∪ T0 ∪ T3. Full-attention prefill at 4M is windowed (O(L·W)), and GDN prefill is linear.

**Expected gain and cost.** 4M context uses about 3.3 GB of KV tiers versus 41 GB of FP8 KV, so it fits a 16 GiB card alongside the 8.1 GiB W3-Q1 build. A fault costs a 6K-token prefill: about 0.25 s on Max-Q (25K tok/s) or 0.6 s on Spark (10K tok/s). Literal needles are exact because faulted windows are recomputed from exact tokens. Multi-hop facts that span far context rely on the GDN gist, and that is the stated risk.

**Dedup.** BWT-CONE supplies the index. SURPRISE-VAULT keeps stored exact KV arenas. REMAT-FAULT stores no far KV at all.

**30-min kill test.** Run RULER NIAH (single, multi-key, multi-value) and variable tracking at 512K on Max-Q, 12 prompts. Compare against full FP8 KV at 512K (5 GB, fits). **Pass:** NIAH at least 98% of full-KV, VT at least 85% of full-KV, KV tiers at most 4 GB. **Kill:** NIAH below 90%, or VT below 60%.

---

### W3-L2 SORTED-ΣΔ-V: key-sorted sigma-delta noise shaping of the V cache

**Hook.** Audio ADCs get 16-bit quality from 1-bit quantizers by pushing quantization noise to high frequencies that the downstream low-pass filter removes. Attention's PV product is a weighted sum, a filter over positions. With first-order noise feedback along positions, the error becomes `Σ e_i(a_i − a_{i+1})`, which is tiny wherever attention weights are smooth. Native positional order is not smooth. But V's memory order is arbitrary. Sort tokens within a page by key similarity, so tokens with similar keys get similar scores for every query, and attention becomes smooth in the sorted order. Nobody noise-shapes V because nobody noticed that the order is free.

**Math / Algorithm.**
- Per page (n = 1024) per KV head: `π` = sort by 2D Hilbert index of `(k·u₁, k·u₂)`, where `u₁, u₂` are the head's top-2 key principal directions (fixed from calibration). Lipschitz bound: `|s_i − s_j| ≤ ‖q‖·‖k_i − k_j‖`.
- Quantize in sorted order with per-channel feedback: `x_i = v_{π(i)} − e_{i−1}`, `q_i = Q_{2bit}(x_i)` with group scales per 64 channels x 32 tokens, and `e_i = q_i − x_i`. The quantizer range is extended by Δ/2, so there is no overload and `|e_i| ≤ Δ/2`.
- Summation by parts: `Σ_i a_{π(i)} q_i = Σ_t a_t v_t + Σ_i e_i (a_{π(i)} − a_{π(i+1)})`, up to a boundary term.
- Error variance: `(Δ²/12)·Σ_i (Δa_i)²` versus `(Δ²/12)·Σ_t a_t²` for plain quantization. Gain `G = Σ a² / Σ (Δa)²`; G ≥ 16 makes 2-bit shaped as good as 4-bit plain.
- Needle guard: tokens in the top 0.5% by key norm or PCA residual per page go to an exact 8-bit side list outside the ΣΔ chain, so the √2 worst case on single spikes never hits likely needles.
- K is not shaped. Score errors do not average across positions, so K stays at plain 4 bits.

**Expected gain and cost.** V costs 2.06 bits per element, plus 10-bit `π` indices (2 bytes per token per head, about 3% overhead). Full-attention KV at K4/V2: 4M tokens take 15.4 GB versus 20.5 GB at K4/V4, with 25% less decode KV traffic. Long-context decode on Spark is KV-bound beyond about 128K, so the expected gain there is +25–30% tok/s. The PV kernel adds an SMEM permutation of the score vector, about 2% of kernel time on `sm_120` and `sm_121`. Quantize-on-write is serial over 1024 tokens per page but parallel over 512 channels, about 10 µs per page, and pages are independent during prefill.

**30-min kill test.** Dump q, K, V for 8 prompts x 64K across all 10 full-attention layers. Offline, compute G per head in native and sorted order, and PV relative error against FP16 for plain-2, plain-4, and sorted ΣΔ-2. **Pass:** median `G_sorted` ≥ 16, ΣΔ-2 error at or below plain-4 error on at least 70% of heads, and end-to-end RULER at 64K within 0.5 point of K4/V4. **Kill:** median `G_sorted` < 4, meaning sorting does not smooth attention.

---

## 7. Kill-Test Ledger and Run Order

| ID | Lane | Primary metric | Pass | Kill | Cheapest first |
|---|---|---|---|---|---|
| W3-L2 SORTED-ΣΔ-V | Long ctx | median G_sorted, PV error | G ≥ 16, error ≤ plain-4 on 70% of heads | G < 4 | 1 (offline dump) |
| W3-Q1 GATE-WATERFILL-0 | Quant | Γ, layer KL | alloc-1.8 ≤ uniform-2.4 | Γ < 0.15 bit | 2 |
| W3-Z1 MEAN-FIELD-BIAS | Drift | KLD_net, n_10 | −15% / −20% | < −5% KLD | 3 |
| W3-P2 GDN-SCOUT | Prefill | mass coverage at 10% | ≥ 97% and +3 over block-mean | < 90% | 4 |
| W3-D1 UNION-COVER | Decode | tok/s at B=32, KLD | +12% at ≤ 0.002 | < 6% | 5 (log replay) |
| W3-Q2 POLAR-SC | Quant | MSE versus QTIP | −5% at 1.5 and 2.0 bpw | < −3% | 6 |
| W3-P1 PRECISION-HORIZON | Prefill | speedup, KLD | ≥ 1.35x, ≤ 0.003 | > 0.01 KLD | 7 |
| W3-D2 SIGNIFICANCE-SPLIT | Decode | projected tok/s, KL | ≥ 1.6x llama.cpp | < 1.2x | 8 |
| W3-U2 TANNER-BP | Moonshot | pass@1 versus CodeT | +5 points | < +2 | 9 |
| W3-U4 MVDR-BEAM | Moonshot | accuracy versus uniform/maj@4 | +2 over uniform | ≤ uniform | 10 |
| W3-U1 BISECT-ROLLUP | Moonshot | solved versus maj@11 | +4 of 40 | < +2 | 11 |
| W3-U3 TROPIC-TRANSPOSE | Moonshot | merge rate, solved | ≥ 25% and +3 | < 10% merge | 12 |
| W3-Z2 DAGGER-QUANT | Drift | KLD(t > 4K) versus off-policy | −25% | ≤ −5% | 13 |
| W3-L1 REMAT-FAULT | Long ctx | NIAH and VT at 512K | ≥ 98% / ≥ 85% | < 90% / < 60% | 14 |

**Composition note.** W3-Q1, W3-Z1 and W3-Z2 stack: allocate, then debias, then distill on-policy. Together they target an 8.1 GiB `Qwen4-35B-A3B` with near-4-bpw `KLD_net`. W3-L1 and W3-L2 stack on the full-attention layers. W3-D1 and W3-P1 are server flags; neither is a default path.