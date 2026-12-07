# Wave 13: Fourteen Far-Out Moonshots (`W13-U01` to `W13-L02`)

Fourteen untested proposals. I checked each one against the 870 excluded titles and their mechanisms, and each idea carries a one-line dedup note. All gains below are projections. None of them has been measured. Each idea reports `1x` single-stream speed first. Paired budgets list `sm_120` (300 W) first and `sm_121` (GB10) second.

**Proposed first GPU slots:**
1. **W13-Z02.** It is exact and cheap, and it directly rescues the `W12-NEON-10` drafter-time cut.
2. **W13-D01.** Its first minute is an exhaustive bit-exactness check that cannot be faked.
3. **W13-L01.** This is the cheapest path from `18/20` to `19/20` inside `<= 24.0 GiB`.
4. **W13-Q02.** A one-layer test runs on GPU 1 alongside `MQ3C`.

---

## 1. Universal Wildcard Moonshots

### W13-U01 · `KB-CONFLUENCE` · Knuth-Bendix completion turns model-proposed identities into a decision procedure

**Hook.** Some problems live in an equational theory: group words, Boolean or ring normalization, string-rewriting puzzles, program simplification. For these, the model proposes oriented rewrite rules instead of a guessed equality chain. Knuth-Bendix completion makes the rules confluent, so equality reduces to comparing normal forms. The first unjoinable critical pair tells the model exactly which lemma is missing.

**Math / Algorithm.**
- Rules `R = {l_i → r_i}` are oriented by a reduction order `≻`. Use the Knuth-Bendix order (symbol weights `w(f)` plus a precedence) or shortlex for strings.
- **Critical pair.** Suppose a non-variable subterm `l_i|_p` unifies with `l_j` with mgu `σ`. The critical pair is `(σ(r_i), σ(l_i)[σ(r_j)]_p)`.
- **Completion loop.** Normalize each critical pair to `(s↓, t↓)`. If `s↓ ≠ t↓`, orient the pair by `≻`, add it as a rule, and interreduce. Unorientable equations such as commutativity go through ordered (unfailing) completion.
- **Decision.** Termination plus local confluence gives confluence (Newman's lemma). Then `s = t` holds iff `s↓_R ≡ t↓_R`.
- **Model interface.** The model emits a grammar-constrained block: `<rules>l -> r; ...</rules><goal>s = t</goal>`.
- **Failure feedback.** The orchestrator returns a hint of at most 30 tokens: "your rules cannot decide `u` vs `v`; propose an identity relating them."
- **Caps.** At most 512 rules and 2 s of CPU per round.

**Gain / Budget.**
- `1x` decode is unchanged at `325–330` / `69.05` tok/s.
- On the target class, a rules block of 200–600 tokens replaces 2–8K tokens of equational chain-of-thought. That projects to 2–4× more verified answers per second at fixed `1x`.
- Cost: CPU only, under 50 MB RAM, 0 VRAM, 0 GPU watts. Safe at `B=1`.

**Kill test (<30m).**
- Set: 40 problems. Twenty are group word problems with known answers, such as "`w = e` in `⟨a,b | a³, b², (ab)²⟩`". Twenty are Boolean or ring normalizations checked by brute force.
- Arms: plain CoT vs `KB-CONFLUENCE`, greedy, same weights.
- **PASS:** at least +15 pp accuracy AND at most 0.6× tokens per correct answer.
- **KILL:** completion fails to terminate within 2 s on more than 40% of instances, or the gain is below +5 pp.

*Dedup.* `W5-NEON-01` (e-graph equality saturation) is unoriented and undirected. This idea uses oriented completion with critical-pair feedback.

### W13-U02 · `PARIKH-LOOKAHEAD` · Count-feasible constrained decoding from semilinear sets

**Hook.** A DFA mask cannot express counting constraints compactly: "exactly 7 JSON objects", "14 lines", "each digit once", "bracket depth at most 4". Greedy masking therefore walks into dead ends. Parikh's theorem says the count vectors a grammar can still produce form a semilinear set. So the question "can I still finish with these counts?" becomes an O(1) table lookup per candidate token.

**Math / Algorithm.**
- **Offline step.** For each automaton state `q`, compute the Parikh image of the remaining language, `Ψ(L(A_q)) = ∪_i {b_{q,i} + P_{q,i} λ : λ ∈ ℕ^r}`. Verma-Seidl-Schwentick gives a linear-size existential Presburger formula for this. Track at most 6 counted symbols.
- **Allowed tokens.** At prefix count `c_t`, token `v` (moving the automaton to `q'`) is allowed iff `∃ i, λ ≥ 0` with `c* − c_t − Δ(v) = b_{q',i} + P_{q',i} λ`.
- **Speedup.** Precompute feasibility over `(q', residue of c* − c mod lcm(periods), lower-bound flags)`. That turns the integer program into a lookup.
- **Spec-decode integration.** Apply the identical mask to drafter proposals and target selection, row by row inside DFlash2 verify. Greedy then equals constrained argmax, which is the exact definition of constrained decoding. It interacts cleanly with spec decode.

**Gain / Budget.**
- `1x` decode: at most −1% (table lookups on top-32 candidates per row, under 0.1 ms per pass).
- Count-constraint satisfaction becomes 100% by construction. Dead-end rejections drop to zero on structured spans, which protects the `GEO_JSON 723.8` agentic lane.
- Tables take under 10 MB of host RAM.

**Kill test (<30m).**
- Set: 200 prompts with exact-count constraints (arrays of N objects with N in [3,20], exact line counts, depth-capped brackets).
- Arms: unconstrained, JSON-schema mask, `PARIKH-LOOKAHEAD`.
- **PASS:** satisfaction ≥ 99%, task validity ≥ the schema-mask arm, and `1x` within −2%.
- **KILL:** table build exceeds 10 minutes, or `1x` drops more than 5%.

*Dedup.* `DFA-TILE-HEAD` and `TRIE-MARGINAL` handle regular and byte constraints. Neither covers count feasibility through Parikh images.

### W13-U03 · `DANTZIG-WOLFE-PRICER` · The model is the pricing oracle and the LP certifies the gap

**Hook.** For scheduling, routing and cutting problems, an LP master problem holds the global constraints. The model only answers "given these dual prices, propose a feasible pattern with negative reduced cost." Column generation then terminates with a Lagrangian bound, so the answer arrives with a certified optimality gap instead of a plausible schedule.

**Math / Algorithm.**
- **Restricted master.** `min Σ_{p∈P'} c_p λ_p` s.t. `Σ_p a_p λ_p = b`, `λ ≥ 0`, with duals `π`.
- **Pricing.** Find `p` with `c̄_p = c_p − πᵀa_p < 0`.
- **Model step.** The model sees the top-24 duals plus a pattern grammar and samples 8 candidate columns per round (sequentially, at `B=1`). A Python checker computes feasibility and exact `c̄_p`.
- **Bound.** `z_LB = πᵀb + κ · min_p c̄_p`, where `κ` bounds `Σλ`. When an exact small pricer exists (knapsack DP, resource-constrained shortest path), it certifies `min c̄_p`. Otherwise the report flags the gap as heuristic.
- **Integer answer.** Finish with branch-and-price over at most 50 columns in HiGHS.
- **Stop rule:** gap ≤ 1%, or three rounds with no improving column.

**Gain / Budget.**
- `1x` decode is unchanged.
- About 150 tokens per column × 8 × at most 10 rounds ≈ 12K tokens, comparable to a long CoT, but the output carries a certificate.
- CPU LP solves take under 50 ms each. 0 VRAM.

**Kill test (<30m).**
- Set: 30 small OR-Library instances (cutting stock, VRP-lite, shift scheduling) with known optima.
- **PASS:** at least 80% of instances within 1% of optimum with a certified gap (baseline CoT ≤ 30%), and tokens at most 1.5× baseline.
- **KILL:** more than 50% of model columns are infeasible, or the model does no better than a 20-line greedy pricer.

*Dedup.* `W3-U03 Dual Bid` has the model emit prices. Here the solver emits prices and the model generates columns.

### W13-U04 · `SLAM-LEDGER` · Pose-graph loop closure for agent world state

**Hook.** Long agent runs drift: a file changes underneath the agent, a test flips, an API gets edited. Robotics fixes drift with SLAM loop closure, re-optimizing the whole trajectory when a place is revisited. Here each tool observation becomes a factor over world variables. Content-hash revisits add closure constraints, and the model reads a globally consistent ledger instead of its own stale transcript.

**Math / Algorithm.**
- **Variables** `x_k`: file hashes, signatures, test status, config values. Each lives in a finite domain or in ℝ.
- **Observation factors** `ψ_t(x_k)`, weighted by tool reliability `ρ_tool · γ^{T−t}` (age decay).
- **Model claims** become soft factors with weight `w_m < ρ_tool`.
- **Loop closure.** When `hash(o_t) = hash(o_s)`, or the agent re-reads an artifact, add an equality factor.
- **Solve.** Max-product belief propagation on a near-tree graph, or Gauss-Newton for numeric variables.
- **Ledger.** Per-variable MAP plus marginal confidence, injected as a block of at most 1K tokens every 8 tool calls. It replaces the oldest transcript span, so KV shrinks.
- **Alarm.** A jump in marginal entropy on `x_k` triggers a "re-verify `x_k`" prompt.

**Gain / Budget.**
- `1x` decode is unchanged. Long sessions stay inside `<= 24 GiB`.
- BP takes under 5 ms for up to 2,000 variables, CPU only.

**Kill test (<30m).**
- Set: 40 synthetic SWE tasks with injected drift (a hidden process edits a file mid-run; a flaky test).
- **PASS:** success +10 pp and stale-fact actions −50%.
- **KILL:** less than +3 pp, or the ledger exceeds 15% of context.

*Dedup.* `BISIM-TABU` avoids revisiting failed states and `DEMPSTER-CONFLICT-FORK` forks on conflict. Neither re-solves a global factor graph.

---

## 2. Radical Quantization and Ultra-Small Sizing

These two ideas form a stack. **Q01** buys size and decode bytes. **Q02** buys the quality needed to beat `EXL3-3090-v1` at `<= 2.2 bpw`. Neither claims to beat v1 alone.

### W13-Q01 · `CERT-PLANE` · A 1.6 bpw base trellis plus a certified, token-gated 0.6 bpw residual plane

**Hook.** Every decode token reveals which input columns matter right now, because column `i`'s error enters the output as `x_i e_i`. The format stores each expert as a fully rotated 1.6 bpw base plus a tile-local residual trellis. A residual tile is fetched only when a Cauchy-Schwarz certificate says that skipping it would exceed the error budget. Storage is 2.2 bpw. Decode reads about 1.9 bpw.

**Math / Kernel.**
- **Base.** `Ŵ_b` is EXL3 in the full random-Hadamard domain, applied to `x̃ = Hx`.
- **Residual.** Define the residual in the unrotated domain, `R = W − Hᵀ Ŵ_b H`. Quantize it under a Hadamard-16 that stays local to each 16-column tile `T`, giving `x'_T = H₁₆ x_T`. Because `H₁₆` is orthogonal, `‖x'_T‖ = ‖x_T‖`. This keeps tile energy visible: full-dimension rotation would make the input dense, so gating must live in the tile-local domain.
- **Static allocation.** Code residual tiles at 1 bpw on 60% of tiles, chosen offline by static Hessian (a 1-bit mask). That averages 0.6 bpw.
- **Runtime.** `y = Ŵ_b x̃ + Σ_{T∉S} R̂_T x'_T`. Store `σ_T = ‖R̂_T‖₂` per tile in FP8.
- **Skip set** `S` is chosen greedily in ascending order of `‖x_T‖ σ_T` while `Σ_{T∈S} ‖x_T‖ σ_T ≤ ε ‖Ŵ_b x̃‖`, with `ε = 10⁻³`.
- **Verify mode.** Gate on `max_rows ‖x_T‖` over the rows that share the expert.

**Gain / Budget.**
- `1x` on `sm_121` (`M4C`): expert reads drop from 2.633 to `1.6 + 0.6ρ`, about 1.93 bpw at `ρ ≈ 0.55`. That is −27% expert bytes, projecting `+20–25%` on Spark `1x` because verify is bandwidth-bound.
- `1x` on `sm_120`: the second trellis decode adds ALU work, so the gain only appears after `W13-D01`.
- VRAM: `22.11 × 2.2/2.633 = 18.47 GiB`. A 16 GiB variant runs at 1.4 + 0.5 bpw.
- Quality, for scale: uniform 2.2 bpw has 1.82× the MSE of v1. Tile-Hessian allocation targets about 0.8×, and Q02 carries the rest.

**Kill test (<30m).**
- Encode the 32 most-visited experts of one mid layer.
- Replay 2,048 teacher-forced decode activations.
- **PASS:** `ρ ≤ 0.65` at gated relative MSE ≤ 1.05× the full-fetch MSE, AND full-fetch MSE ≤ 1.6× v1's.
- **KILL:** `ρ > 0.85`, or gated MSE above 1.3× full-fetch.

*Dedup.* `TOPGATE-PLANE` is per-expert. `HC-ULP-PLANE` is prefill-only. `SIGNIFICANCE-SPLIT` splits planes across CPU and GPU. None of them is per-token, per-column, and certified.

### W13-Q02 · `NEWTON-VITERBI` · Projected Newton steps where the projection is the exact trellis encoder

**Hook.** Single bit flips and scale-only distillation leave quality on the table at 2 bits. Instead, take a Newton step in weight space against block-output KL, then re-run the actual QTIP/LDLQ Viterbi encoder on the shifted target. Every iterate stays exactly representable, and codes move coherently instead of one at a time.

**Math / Algorithm.**
- **Objective.** `L = Σ_blocks KL(teacher_out ‖ student_out)` over calibration tokens. Routing is frozen to the student's top-8, and the loss is margin-weighted on fork tokens.
- **Discrete step.** `W⁺ = Ŵ − η (H_ℓ + λI)⁻¹ ∇_W L`, where `H_ℓ = E[xxᵀ]` is the existing LDL Hessian. Re-encode `Ŵ_new = Π_Viterbi(W⁺; H_ℓ)` and accept only if held-out block KL drops (trust region).
- **Continuous step.** 200 Adam steps on per-tile scales, RMSNorm gains and router bias. Storage is unchanged.
- **Schedule.** Four outer iterations. Convergence is monotone by the acceptance test (PV-style projected descent).
- No `CB_MCG` folding: the codebook stays as is, and only codes and scales move.

**Gain / Budget.**
- `1x` is unchanged at fixed bpw: same kernel, same bytes.
- Quality target: cut the KL gap at 2.2 bpw by 35–45%, in line with what PV-tuning reported at 2 bits. Stacked with Q01 allocation, that projects to about 0.87× v1 MSE, meaning top-1 ≥ 98.15% and KL ≤ 0.0151 at 2.2 bpw.
- Cost: four re-encodes of the full model, about 20–40 h on GPU 1, inside the `MQ3C` lane.

**Kill test (<30m).**
- One mid layer, its 16 most-visited experts, one outer iteration, 2K calibration tokens plus 512 held-out tokens.
- **PASS:** held-out block KL −15% vs baseline LDLQ at equal bpw.
- **KILL:** less than −5%, or re-encoding 16 experts takes more than 20 minutes.

*Dedup.* `GAMMA2-FLIP` flips single codes along gradients. `DAGGER-QUANT` tunes continuous parameters only. This idea re-runs a full Newton-target Viterbi.

---

## 3. Failed-Run Zombie-Synergy Rescues

### W13-Z01 · `JL-SENTINEL` · Rescue `W12-NEON-07` (80.75 tok/s on Spark, 16/20) with a sketched error certificate and FP8 re-verify

**Hook.** `W12-NEON-07` loses Hard-20 on a few flip tokens, not everywhere. A 32-row Johnson-Lindenstrauss sketch measures the exact FP4 `out_proj` injection error on every token. When the accumulated error can rival the logit margin, that one verify pass is re-run on the resident FP8 lane. Spark's unified memory holds both copies.

**Math / Kernel.**
- **Residual after compensation.** `R_ℓ = W_ℓ − Q₄(W_ℓ) − C_ℓ`, where `C_ℓ` is the `OUT_COMP2` term.
- **Sketch.** Store `P_ℓ = S R_ℓ` with `S ∈ {±1/√32}^{32×d_out}`. That is 256 KB per layer and 7.5 MB in total.
- **Per-token estimate.** `ê_ℓ = ‖P_ℓ o_ℓ‖ ≈ ‖R_ℓ o_ℓ‖`, accurate to (1±0.5) with high probability. Cost: 32 × d_in MACs per layer.
- **Certificate.** Escalate if `Σ_ℓ G_ℓ ê_ℓ ≥ κ · (z₁ − z₂)` on any accepted row or on the correction row. `G_ℓ` is the offline p99 of `|Δ(z₁ − z₂)| / ‖e_ℓ‖` from injected perturbations, and `κ = 1.5`.
- **Escalation.** Recompute the pass with FP8 `out_proj` and inputs. Keep only those two projection copies (+1–2 GiB).

**Gain / Budget.**
- `1x` on `sm_121`: `80.75 / (1 + r·1.17)`. At `r = 5%` that is about 76.3 tok/s (+10.5% vs 69.05). At `r = 10%` it is about 72.3.
- Sketch cost is under 0.5% of pass time.
- Projected Hard-20: `16/20 → 19/20`, because every certified-unsafe pass runs on the 19/20 lane.

**Kill test (<30m).**
- Instrument the Hard-20 traces and record `r`. Confirm every flip token from the 16/20 run is escalated (recall).
- **PASS:** flip recall 100%, `r ≤ 10%`, Hard-20 ≥ 19/20, and `1x ≥ 72.5`.
- **KILL:** reaching full recall needs `r > 20%`.

*Dedup.* `F27` escalates on entropy. This idea escalates on measured error energy against margin. It is a synergy of `W12-NEON-07`, `F27` and a JL sketch.

### W13-Z02 · `BALL-HOT` · Rescue `W12-NEON-10` (DF2 0.90→0.52 ms, but `1x` −8.56) with a certified exact drafter argmax

**Hook.** `W12-NEON-10` cut drafter time but regressed `1x` because a 4,096-token hot vocabulary changed the drafts. The fix bounds every cold token cluster with a sphere. Most clusters are provably unable to beat the hot winner, so the draft is identical to the full-head draft while reading only a few cold clusters.

**Math / Kernel.**
- **Clusters.** Run spherical k-means on the cold vocabulary into `C = 1024` clusters with center `μ_c` (FP16) and radius `ρ_c = max_{v∈c} ‖w_v − μ_c‖`.
- **Bound.** `max_{v∈c} w_vᵀh ≤ μ_cᵀh + ρ_c ‖h‖`.
- **Per slot.**
  - Compute NVFP4 hot logits, then rerank the hot top-8 in FP8 to get `z*`.
  - Compute 1,024 cluster bounds.
  - Expand only the clusters whose bound reaches `z* − 0`, exactly in FP8.
  - The resulting argmax equals the full FP8 head argmax.

**Gain / Budget.**
- `1x` on `sm_120`: DF2 time goes from 0.90 ms to about 0.56 ms (hot set plus 2 MB of centers plus roughly 3 violated clusters of about 2 MB each). Acceptance is unchanged because drafts are identical. Saving 0.34 ms on a pass of about 9.5 ms projects `+3–4%`, which would put the B5 stack near `~337–342 tok/s`.
- `1x` on `sm_121`: the head read is bandwidth-bound, so the projection is `+3–4%`.

**Kill test (<30m).**
- **PASS:** drafted tokens are bit-identical to the full head on ≥ 99.9% of slots across 120 prompts, and `1x C1 @ 1024` gains ≥ +2.5% vs a same-commit control in A-B-B-A.
- **KILL:** more than 24 violated clusters per slot on average, or a gain below +1%.

*Dedup.* `GUMBEL-A*-HEAD` targets the target model's `lm_head` sampling. This idea is a zombie remix applied to the NEON-10 drafter.

---

## 4. Decode Speed Moonshots

### W13-D01 · `STOKE-QMMF` · Stochastic superoptimization of the EXL3 decode, proven exact over all 65,536 states

**Hook.** The EXL3 lane (286–291 tok/s) is slower than the FP8 lane despite reading one third of the bytes, so `qmmf` is ALU- and power-bound. Its inner function maps a 16-bit trellis state to a dequantized value. That domain is only 65,536 inputs, so an MCMC superoptimizer can search instruction sequences and every candidate can be verified exhaustively. Soundness is total.

**Math / Algorithm.**
- **Search target.** Each weight requires `f: {0,1}^{16} → FP16` plus window extraction from the bitstream (funnel shift) and HMMA fragment packing.
- **Search space.** STOKE-style Metropolis search over PTX sequences from a restricted ISA: `IMAD`, `IMAD.HI`, `LOP3`, `PRMT`, `SHF`, `HADD2`, `HFMA2`.
- **Cost.** `c = SASS count + 0.5 · latency-chain + 4 · [regs > budget]`.
- **Acceptance.** Exact on all 2¹⁶ states, by bitwise comparison on GPU (65,536 lanes in one launch).
- **Pairing.** Search two weights per sequence as well, to exploit `PRMT` and `HADD2` packing.
- **Correctness.** SASS is re-checked after `ptxas` to catch scheduler reordering.

**Gain / Budget.**
- Gain model: `t' = t_other + t_qmmf · (1 − φ(1 − n₁/n₀))`. With `qmmf = 46%`, `φ = 0.7` and `n₁/n₀ = 0.65`, `qmmf` time falls 24.5% and decode time falls 11.3%.
- `1x` on `sm_120` EXL3 lane: `+12.7%`, i.e. `286–291 → ~323–328` tok/s. Fewer instructions per token at the 291–297 W cap free 2–4% of clock. The projection is about 330–340 at `<= 300 W` in `<= 24 GiB`. This lane, not FP8, is the one whose byte ceiling sits above 606.
- `1x` on `sm_121`: `+2–5%`, since Spark is bandwidth-bound.
- 0 VRAM. Logits are bit-identical.

**Kill test (<30m).**
- Minute 1: measure `n₀` SASS per weight and run the exhaustive equivalence harness.
- Minutes 2–20: search runs.
- Then microbench `qmmf` on decode shapes (16 rows), followed by A-B-B-A on `1x C1`.
- **PASS:** `qmmf` −20% and `1x` +6% at ≤ 300.00 W, with zero diffs.
- **KILL:** `n₁/n₀ > 0.85`, or `1x` below +3%.

*Dedup.* `EXL3-SMEM-HASHFOLD` and the `CB_MCG` work change the codebook. This idea changes only the instruction sequence and proves it exact by exhaustion.

### W13-D02 · `SNELL-WAVE` · Optimal-stopping staged verify for `M4C` on Spark, with no acceptance loss

**Hook.** On Spark, a K=16 verify reads the expert union of all 16 rows even though rows after the first rejection are wasted. The idea verifies in waves using the already-drafted block, and continues to the next wave only if every row so far was accepted. Truncation ideas (the killed Gittins variants) lost acceptance. This one keeps every token the single wave would have accepted.

**Math / Algorithm.**
- Let `A` be the number of accepted draft tokens, with `P(A ≥ k)` from per-slot drafter confidence.
- For wave boundaries `0 = k₀ < k₁ < … < k_J = K`:
  - `E[bytes] = Σ_j P(A ≥ k_{j−1}) · (D + U(k_j − k_{j−1}))`
  - `E[time] = Σ_j P(A ≥ k_{j−1}) · (L₀ + (D + U_j)/BW)`
  - `E[tokens] = E[min(A, K)] + 1`, which is unchanged.
- `D` is the dense per-pass bytes. `U(n)` is the measured concave union curve. `L₀` is per-wave fixed latency.
- Choose boundaries per pass by Snell-envelope dynamic programming over `k ≤ 16`, from a cached `U(n)` table and the drafter confidences. Tail rows attend to committed head rows, so they need no re-draft.

**Gain / Budget.**
- Worked example: `D = 0.25 B₁₆`, `U(8) = 0.62 U(16)`, `P(A ≥ 8) = 0.25`. Two waves of 8 give `E[bytes] ≈ 0.89 B₁₆`.
- `1x` on `sm_121`: `+8–14%`. Projected stack: `M4C` EXL3 (about 110–125) × SNELL ≈ **`120–135 tok/s`**, past Basalt's 119.8 prose number. This is not measured.
- `1x` on `sm_120`: `+3–6%`, since `D` is relatively larger there.
- 0 VRAM. Output is bit-identical.

**Kill test (<30m).**
- On the live B5 Spark FP8 lane: measure `U(n)` and `P(A ≥ k)` over 300 passes, then A-B-B-A K=16 vs `SNELL-WAVE`.
- **PASS:** `1x C1` ≥ +6%, `C2` ≥ +4%, and identical tokens.
- **KILL:** below +3%, which would mean `L₀` dominates.

*Dedup.* `W6-NEON-10` and `GITTINS-BLOCK` truncate the block. This idea continues conditionally, so no accepted token is dropped.

---

## 5. Prefill Speed Moonshots

### W13-P01 · `BANG-BANG-DVFS` · Pontryagin dual-clock phase control under the 300 W cap (`sm_120`)

**Hook.** Prefill alternates compute-bound MoE GEMM phases with memory-bound GDN and elementwise phases. The optimal policy under a power cap is bang-bang: in compute phases, run the core clock high and the GDDR7 clock low; in memory phases, do the reverse. Watts move to whichever unit sets time at that moment.

**Math.**
- Minimize `T = Σ_i W_i / f_c,i + Σ_j M_j / B(f_m,j)` s.t. `(1/T) ∫ P dt ≤ 300 W`, with `P = P₀ + α_phase f_c V(f_c)² + β f_m`.
- KKT conditions:
  - Memory phases: `f_c = f_min` (since `∂T/∂f_c = 0`) and `f_m = f_max`.
  - Compute phases: `f_m = f_min`, and `f_c*` solves `W/f_c² = μ ∂P/∂f_c`.
- Implementation: phase-tagged launches, with NVML core and memory clock locks fired from `cudaLaunchHostFunc` at phase edges. A single stream avoids the concurrency overshoot that killed `W10-NEON-12` at 307.96 W.

**Gain / Budget.**
- Freeing about 20–35 W of GDDR7 power during compute phases (60% of time), plus core-clock savings in memory phases, projects `+8–12%` on PF32k (`13,486 → ~14.6–15.1K`).
- This is a multiplier on any W4A4 lane, not the whole 22.1K gap.
- `sm_121`: core-only variant, `+2–4%`.
- 0 VRAM. Numerics are bit-identical.

**Kill test (<30m).**
- Minutes 1–5: measure clock-lock latency and stall time.
  - **KILL** if the lock takes more than 2 ms to take effect, or a memory-clock switch stalls more than 0.5 ms.
- Then PF32k A-B-B-A.
- **PASS:** ≥ +6% at max ≤ 300.00 W with identical logits.
- **KILL:** below +3%.

*Dedup.* `MEMCLOCK-ARBITRAGE` is static. `JOULE-TILE`, `KNEE-PLL` and `ESC-SOC` search operating points. None is per-phase bang-bang on two actuators.

### W13-P02 · `MEAN-FIELD-TAIL` · Exact softmax denominator, with first-moment V for certified low-mass tiles (`sm_121`)

**Hook.** In long prefill, most key tiles carry tiny attention mass, yet each still pays for a full 64×128 P·V tile. The idea keeps QKᵀ and the softmax denominator exact. For tiles where a certificate bounds the error, P·V is replaced by `(Σp) · v̄_tile` using a precomputed tile mean. Tiles carrying the needle and the head mass stay exact.

**Math / Kernel.**
- **Per 64-key tile, at KV write time.** Store `v̄_t` (FP16, 128 dims) and `r_t = mean_j ‖v_j − v̄_t‖`. That is about 132 KB per head-layer at 32K.
- **Online softmax.** Keep exact FP32 `m`, `l` and `p_j = exp(s_j − m)`.
- **Certificate.** Skip the tile MMA if `p_max,t · 64 · r_t ≤ ε l`, with `ε = 10⁻³`, and add `(Σ_{j∈t} p_j) · v̄_t` instead.
- **Error bound.** `‖Δo‖ ≤ (1/l) Σ_{skipped} p_max,t Σ_j ‖v_j − v̄_t‖ ≤ ε · (#skipped tiles) · scale`. The budget is enforced per query block.

**Gain / Budget.**
- P·V is half of attention FLOPs. With 70–85% of tail tiles skipped, attention time falls 35–40%.
- If attention is 35% of PF32k, Spark PF gains `+14–16%` (`4,520 → ~5.2K`). As with P01, this is a multiplier on the W4A4 lanes toward 6,839.
- 0 chunk bloat.

**Kill test (<30m).**
- Minute 1: profile the attention share of PF32k. **KILL** if it is under 15%.
- Then measure skip fraction at ε, run the 255K and 982K Needles, and PF32k A-B-B-A.
- **PASS:** skip ≥ 60%, Needles PASS, Hard-20 holds at 19/20, PF ≥ +8%.
- **KILL:** skip below 40%, or any needle fails.

*Dedup.* `ENVELOPE-ATTN` drops both numerator and denominator. `SPIKE-FETCH-V` is decode-time 2-bit V. This idea keeps the denominator exact and certifies first-moment V in prefill.

---

## 6. Extreme Long-Context and Lossless-KV Moonshots

### W13-L01 · `ELASTIC-KV-KNAPSACK` · KV precision tracks pool pressure, demoting only when memory demands it

**Hook.** The `<= 24.0 GiB @ C4@262K` constraint binds only when the pool is full, yet `sealkv3` 4-bit applies to every token at every fill level. Here tokens are written at BF16 or FP8 and demoted in place to `sealkv3` only when free memory drops below a reserve. Demotion order solves a multiple-choice knapsack over attention-mass-weighted distortion.

**Math / Kernel.**
- **Blocks.** Each `i` is 64 tokens × a head group, with `b_i ∈ {16, 8, 4}`.
- **Distortion.** `D_i(b) = w_i σ_i² 2^{−2b}`, where `w_i` is the EMA of attention mass received. Mask=1 retrieval heads stay pinned at 8-bit.
- **Problem.** `min Σ D_i(b_i)` s.t. `Σ β(b_i) ≤ B`. Greedy by `ΔD/Δβ` is LP-optimal for convex `D`.
- **Demotion kernel.** When free memory falls below 512 MiB, demote the lowest-ratio blocks 16→8→4 using the `W9-Z01` debias plus FWHT-16, at O(bytes) bandwidth. Demotion is never reversed.

**Gain / Budget.**
- Hard-20 contexts never fill the pool, so they run on full-precision KV. Projection: `18/20 → 19/20`, matching the same stack with FP8 KV. That reference must be measured.
- C4@262K reaches the identical steady state as today: ≤ 24.0 GiB, and the 255K Needle holds.
- `1x C1`: −1% at most, from the extra KV read at short context.
- Honest limit: this does not improve quality at full fill.

**Kill test (<30m).**
- Hard-20 unpadded, plus Hard-20 padded with 200K tokens of filler per stream at C4.
- **PASS:** unpadded ≥ 19/20, padded ≥ 18/20, 255K Needle PASS, peak ≤ 24.0 GiB.
- **KILL:** unpadded below 19/20 (meaning the 18/20 comes from weights, not KV), or a demotion burst stalls more than 5 ms.

*Dedup.* `EVICTION-PROMOTION-KV` promotes tokens. `MOCKINGJAY` manages residency. Neither ties precision to pool occupancy through a knapsack.

### W13-L02 · `HT-TAIL` · Horvitz-Thompson unbiased attention tail with exact head blocks at 8M+

**Hook.** Sparse attention gets needles right but biases everything else: it drops tail mass, which shrinks the denominator and breaks counting and aggregation over millions of tokens. The idea computes a deterministic head set exactly and estimates the tail without bias by importance sampling. A Bernstein certificate sets the sample count.

**Math / Algorithm.**
- **Head set** `D`: the indexer top-64 blocks, plus sink and recent window, plus lexical-index hits (existing wavelet or Rabin structures). Computed exactly.
- **Tail sampling.** Draw `m` samples from the tail with `π_j ∝ max(exp(ŝ_j − m), floor)`, using 2-bit block-sketch scores `ŝ ± Δ`.
- **Estimators.**
  - `N̂ = Σ_D p_j v_j + (1/m) Σ_S p_j v_j / π_j`
  - `L̂ = Σ_D p_j + (1/m) Σ_S p_j / π_j`
  - `o = N̂ / L̂`, with ratio-estimator bias O(1/m).
- **Sample size.** Increase `m` until the Bernstein half-width on `L̂_T` is ≤ 1% of `L̂`. The ratio `p_j/π_j` is bounded through `Δ`.
- **Determinism.** Seed each (step, layer, head) so runs are reproducible.

**Gain / Budget.**
- At 8M tokens, FP8 KV is about 82 GB. It is local on Spark's 128 GiB of unified memory, and in host RAM over PCIe on `sm_120`.
- VRAM: about 160 MB of block sketches plus a head cache of about 42 MB per step, incrementally updated.
- Per-step random fetch: about 2.6 MB at `m = 256`.
- Needles are exact through `D`. Aggregation error drops toward the dense reference.

**Kill test (<30m).**
- 1M dense reference and 8M runs on Spark.
- Tasks: 8 needles, plus 4 aggregation tasks (a pattern scattered 200 times).
- Arms: top-k only vs `HT-TAIL`.
- **PASS:** 8/8 needles at 8M; aggregation error ≤ 1.5× the dense reference at 1M and ≥ 30% better than top-k only; at least 5 tok/s at 8M on Spark.
- **KILL:** no aggregation gain, or the 1% half-width requires `m > 4096`.

*Dedup.* `CERT-PAGE` and `RESNORM-SIEVE` bound or exclude the mass they drop. `INDEXER-EQUALIZER` reweights the indexer. This idea estimates the tail without bias using a sampling certificate.