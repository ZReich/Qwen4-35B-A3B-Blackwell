# Wave 6

## 1. Universal wildcard moonshots

All 14 entries are **unmeasured hypotheses**. Gains below are predictions at stated operating points. Each 30-minute test begins with a prepared prototype, fixtures, and loaded control. A replay result can kill an idea or justify a full run. Only end-to-end measurements establish a record. Novelty was checked against the supplied exclusions and the local Waves 1–5 archive. Global research priority is unverified.

**Shared budget.** `S` = one `sm_120`, hard board limit `300.00 W`. `G` = one GB10, `140 W` SoC design budget, separately meter wall power. NVIDIA specifies `273 GB/s` and a `240 W` supply for Spark. Use measured sustained bandwidth for decisions. Examples below use `1,520/232 GB/s` on S/G. At those rates, eliminating one decimal GB saves at most `0.658/4.310 ms` of fully exposed streaming time. [NVIDIA Spark hardware specifications](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

**Shared controls.** Pinned-seed A-B-B-A, same board and clocks, same prompts and checkpoint. Charge all 40 target layers, PLE traffic, draft preparation, verification, rollback, and synchronization. Keep Tier-0 tensors high precision and GDN state F32. Require identical valid-row outputs at `rows=1` and padded `rows>=16` for engine changes. Report code/prose separately. C4 means four real requests on **one** Spark. Batch dense work freely. Admit routed work under the same instantaneous expert-byte budget as control, serializing when needed. Count the distinct experts and total bytes across **all** verification positions. Seven successive proposal positions can route differently even at `B=1`.

### W6-U01 · Let the model price a rare event

**Hook.** A model that guesses the wrong count can still know where solutions hide. Use its probabilities to estimate how many valid configurations exist.

**Algorithm.** For a Boolean constraint instance, traverse one assignment per rollout. At each variable, obtain model probabilities for two fixed single-token choices, normalize, then sample from \(q_i=0.8p_i+0.1\) for each choice. Accumulate \(w=\mathbf1[\text{valid}]/\prod_i q_i\) in log space. Average independent serial rollouts. Exact constraint propagation may force choices with probability one. Every satisfying assignment retains support, so \(E[w]\) equals the solution count. One target trajectory live at a time.

**Gain and budget.** Target `4×` lower mean-square count error at equal GPU joules versus uniform branching with identical propagation. For 24 variables and 64 rollouts, cap at `1,536` generated decisions per instance on each chip. At the repo’s `3.323B` compute-active parameters, projection work is about `10.2 TFLOP` before prompt, attention, and state overhead. Extra estimator storage `<4 KiB`; charge all repeated prompt/KV traffic. Biggest risk is a handful of enormous weights.

**30-minute kill.** Run paired exact-count fixtures sized for both chips, minimum 32 instances spanning solution densities `1/8` through `1/1024`. Pass at `≤0.25×` baseline normalized MSE, median effective sample size `≥8/64`, equal-or-lower joules, and zero support errors under exhaustive 12-variable inspection. Kill on any miss.

### W6-U02 · Ask for an expression that can round itself correctly

**Hook.** Near cancellation, a thousand reasoning tokens can still lose the decisive digit. Let the model write the expression once and let the requested output precision determine the arithmetic.

**Algorithm.** Decode a typed expression DAG from the problem, including exact decimal literals and requested rounding mode. Evaluate with outward-rounded intervals at \(p=32,64,128,\ldots,1024\) bits. Stop when both endpoints round to the same requested result. Resolve exact rational ties by integer arithmetic. Unresolved transcendental boundaries return `undecided`. Grade expression extraction and final answer separately.

**Gain and budget.** Target `+12 percentage points` exact numerical answers and `96` fewer generated tokens/problem. On the stated Qwen backbone that saves about `638 GFLOP/problem` of projection work on either chip. A 128-node DAG with two 1,024-bit endpoints/node needs `32 KiB` of endpoint payload plus library scratch. No auxiliary model weights or second expert route.

**30-minute kill.** Run 100 blinded unit-conversion, cancellation, and boundary-rounding problems with literal, expression, and answer golds. Include exact ties and deliberately ambiguous statements. Pass at `≥12` net additional correct answers, `≥90%` correct expression extraction, zero falsely certified arithmetic results, and `≥20%` lower measured joules/correct answer on S and G.

### W6-U03 · Make a generated simulator conserve its own energy

**Hook.** One wrong sign in generated dynamics can look plausible for fifty steps. Ask the model for an energy function and the couplings that move energy between coordinates.

**Algorithm.** Generate \(H(x)\) and the upper triangle of \(J\), then set \(J=-J^\top\) by construction. For autonomous conservative systems, solve
\[
x'-x=hJ\bar\nabla H(x,x'),\qquad
\bar\nabla H^\top(x'-x)=H(x')-H(x).
\]
Use coordinate-increment divided differences with analytic derivatives at equal coordinates. Check independently that the inferred dynamics match observed short trajectories. Energy conservation alone cannot distinguish a correct simulator from a stationary one.

**Gain and budget.** Target `10×` lower 1,024-step energy drift and `2×` lower terminal trajectory error than direct model-generated update equations under the same observations. For dimension eight, cap at eight Newton iterations/step, `<16 MiB` solver workspace and `≤0.1 GFLOP` numerical work per rollout for supplied polynomial fixtures. One `≤256`-token model response on S/G, about `1.70 TFLOP` projection work.

**30-minute kill.** Use 32 held-out coupled oscillator fixtures, including off-diagonal couplings, with 16 hidden initial conditions each. Give both arms the same solver-time and generation budgets. Pass at median relative energy drift `≤10⁻⁸`, terminal RMSE `≤0.5×` control, and `≥30/32` fixtures passing one-step validation. Kill if solver failures exceed `1%`.

### W6-U04 · Compile a shorter tokenization of the same prompt bytes

**Hook.** A tokenizer’s canonical segmentation can spend extra positions on logs, identifiers, and mixed scripts. Search legal token boundaries before paying for prefill.

**Algorithm.** Build a byte-offset DAG. Edge \(i\to j\) exists when one ordinary vocabulary token decodes to exactly bytes \([i,j)\) in the applicable decoder state. Minimize \(\sum_e(1+\lambda c_e)\), where \(c_e\) is a held-out estimate of the model’s penalty for that noncanonical token in that byte context. Preserve chat controls and tokenizer normalization boundaries. Require byte-perfect round trip. Feed token IDs directly. A tokenizer with unique segmentation falls back to canonical IDs.

**Gain and budget.** Target `8%` fewer prompt positions on eligible corpora. At `32,768` tokens, saving `2,621` positions avoids roughly `14.8 TFLOP` of backbone projections excluding the output head, plus their KV writes. Budget `≤32 MiB` CPU trie and `≤2 MiB` per prompt, zero extra GPU weights on S/G. Same bytes can induce different model behavior, so accuracy is a primary gate.

**30-minute kill.** Test 200 code, multilingual, and log prompts plus 50 ordinary-prose controls. Pass on each chip at `≥8%` eligible-token reduction, `≥5%` uncached wall-TTFT reduction including segmentation, zero byte/control-token changes, and at most one net lost task answer. Kill if gains require excluding segmentation time.

## 2. Ultra-small quant sizing

The manifest gives `2.6333 bpw` for **routed MoE**. The model dimensions imply exactly `32,212,254,720` routed weights, costing `3.75 GiB` per routed bpw. The existing `19.1 GiB` FP8 PLE table alone exceeds either disk target. Both proposals therefore encode PLE, embeddings, head, dense weights, scales, and metadata in the artifact. DFlash2 is separately counted at runtime. Report exact manifest denominators for routed bpw, text backbone excluding PLE, and text backbone including PLE. [Checkpoint manifest](./configs/quant_exl3_3090_v1.json) · [Model dimensions](./configs/qwen4_35b_a3b_fp8_config.json)

### W6-Q01 · Three small codebooks buy one 16-weight vector

**Hook.** Spend three addresses on a vector of 16 weights. Each address buys an independently learned correction across all 16 coordinates.

**Algorithm.** Fit \(w_{16}\approx s_g(C_1[a]+C_2[b]+C_3[c])\) by alternating code assignment and centroid updates against calibration activation error. Routed matrices use three 6-bit addresses. PLE row fragments use three 4-bit addresses trained against PLE projection error, sampling uniformly over table rows as well as observed accesses. Share books by tensor family, keep gate/up input transforms shared, and decode fixed-size groups directly into the consuming tile. Freeze Tier-0.

**Gain and budget.** Routed `18/16 = 1.125 bpw`, `4.219 GiB`. PLE `12/16 = 0.75 bpw`, approximately `1.791 GiB`. Allow `3.40 GiB` for **everything else**, including protected tensors, embeddings, full-vocabulary head, books, scales, padding, and headers. **Total `≤9.410 GiB`**, about `1.47 bpw` over a nominal `55B` including PLE, or `1.87 bpw` over nominal `35B` excluding PLE and its bytes. Decode costs two additions plus scale per weight. Budget temporary tiles `≤32 MiB` S/G/3090. Target `98.65%` Top-1 and `KL≤0.0145` against the same teacher as v1.

**30-minute kill.** Substitute actual encoded tensors for four stratified layers and the live PLE lookup in `flashnext`; retain v1 elsewhere. Replay 4,096 held-out positions plus 1,024 rare PLE rows. Kill at projected bytes above cap, paired KL worsening `>0.0005`, or DFlash2 accepted length dropping `>2%`. Passing advances conversion only. Winning requires a fully packed checkpoint beating `98.59%` and `0.0151`, with `≤24 GiB` measured peak at 128K including drafter.

### W6-Q02 · Decode a weight tile from a tiny learned image

**Hook.** Give each 8×8 weight tile a small latent image. A shared nonlinear decoder reconstructs the tile in registers.

**Algorithm.** Store 32 three-bit latent coordinates per routed tile. Decode
\[
\hat w_{64}=B\,\mathrm{ReLU}(Az_{32}+a)+b,\quad A\in\mathbb R^{16\times32},\quad B\in\mathbb R^{64\times16}.
\]
Train separate decoder banks for projection families; assign banks by fixed tile-coordinate ranges. PLE uses 32 two-bit coordinates per contiguous 64-value row segment. Fit with quantization-aware latent updates, charging every decoder weight. Tile-local construction permits random expert and PLE access. Use the same reconstructed values in single-row and multi-row kernels.

**Gain and budget.** Routed `1.50 bpw = 5.625 GiB`; PLE `1.00 bpw ≈2.388 GiB`; remaining backbone plus all metadata `≤3.20 GiB`. **Total `≤11.213 GiB`**. Approximate effective rates `1.75 bpw` including PLE and `2.17 bpw` excluding it. Decoder costs `3,072 FLOP/tile = 48 FLOP/weight`; decoding every active routed weight once costs `48.3 GFLOP/token` before reuse. Budget `≤64 MiB` scratch on each architecture. Target `98.70%` Top-1, `KL≤0.0140`. Decode cost is the leading risk on 3090.

**30-minute kill.** Fit one gate/up/down triplet family and rare/common PLE segments; substitute across four sampled layers. Run real `B=1` gathers and eight-position verification, including a 3090 or 4090. Pass at `≤1.10×` v1 verify time, paired KL `≤v1` on 4,096 positions, and extrapolated artifact within both byte caps. Full promotion requires measured 128K peak `≤24 GiB` including drafter and both quality targets on the complete pack.

## 3. Zero-drift and anti-intelligence-loss

### W6-Z01 · Move the drafter’s listening points after quantization

**Hook.** Quantization can shift where a useful feature appears in depth. An adjacent target layer may drive the frozen drafter better at identical inference cost.

**Algorithm.** For each published tap \(t\in[19,23,27,31,35]\), capture the same HC-mixed block-input interface at \(t-1,t,t+1\). On calibration only, perform coordinate search over five offsets, scoring actual accepted prefix length on quantized-target greedy trajectories. Freeze one tap tuple per checkpoint. Production captures exactly five taps and executes the original five-layer draft. [RadixArk DFlash2 configuration](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) · [Basalt tap semantics](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)

**Gain and budget.** Target `+0.30` emitted tokens/round. From `4.0` that gives `7.5%` throughput at fixed round time. Production delta `5 bytes` of signed offsets, zero extra projection FLOPs, zero additional tap traffic on S/G. Calibration capture of 15 BF16 taps at width 2,048 over 4,096 positions costs `240 MiB`.

**30-minute kill.** Fit on 256 blocks, score 512 disjoint code/prose blocks and confirm online. Pass at `≥+0.20` emitted tokens/round on both chips, positive gain in both domains, zero target-token mismatches, and native row-invariance pass. Kill if the gain disappears when taps come from live HC-mixed rows.

### W6-Z02 · Optimize the first wrong draft position

**Hook.** A seven-token path with the highest joint score can lose more often on token one. Choose the path that buys the most verified prefix.

**Algorithm.** Using frozen rank-256 selector features, fit position-specific conditional probabilities \(p_j(v\mid u)\) for the quantized target’s continuation over the existing 16 candidates plus an explicit outside-set outcome. Calibrate on surviving prefixes. For a first-order chain, backward induction gives
\[
F_j(u)=\max_{v\in C_j}p_j(v\mid u)\,[1+F_{j+1}(v)],\qquad F_8=0.
\]
Backtrack seven proposals. Outside-set probability stays in the denominator. Full-vocabulary target verification remains authoritative. The recurrence optimizes expected accepted length under the fitted conditional model.

**Gain and budget.** Target `+0.35` emitted tokens/round, `8.75%` at a four-token control. At most `7×16²=1,792` transition evaluations, roughly `5,400` scalar arithmetic/comparison operations after probabilities are available, `<16 KiB` working storage per request. Budget the complete calibration head and DP at `≤25 µs S / ≤80 µs G`.

**30-minute kill.** Fit and test on disjoint quantized-target traces. Replay both policies against 1,024 blocks, then run 128 live blocks per domain. Pass at `≥+0.25` emitted tokens/round, `≥4%` end-to-end throughput, and zero greedy target mismatches. Kill if gain depends on dropping outside-set misses or evaluating alternative paths against an incompatible teacher-forced suffix.

## 4. Decode speed

At **four emitted tokens/round**, `606.8 S` and `110 G` require full rounds below `6.592 ms` and `36.364 ms`. Four-stream Spark at four emitted tokens per stream needs **16 tokens in `<94.118 ms`** to beat `170` aggregate. Recompute from actual emitted lengths, including correction/bonus tokens exactly once. These deadlines distinguish a useful kernel change from a record.

### W6-D01 · Give only the drafter its own cheap full-vocabulary head

**Hook.** DFlash2 and its verifier can read the same billion-byte BF16 head twice per round. The drafter can afford a cheaper copy because the verifier still sees every original weight.

**Algorithm.** Keep the target head at its validated precision. Build a draft-only signed INT4 copy with a BF16 scale per 64 weights. Train scales against changes in proposal ordering and accepted prefix length. Apply each packed tile to all seven draft rows, compute all `248,320` scores per row, then invoke the existing selector. No vocabulary pruning. Test alongside real EXL3 and validated FP8 target configurations.

**Gain and budget.** At width `2,048`, BF16 head `1.0171 GB`; shadow `0.2702 GB`; one cold scan saves `0.7469 GB/round`. Ideal exposed savings `0.491 ms S / 3.220 ms G`. Added resident memory `257.7 MiB`; draft head still performs `7.12 GFLOP/round`. With unchanged acceptance and four emitted tokens, controls at `7.00/39.00 ms` could reach **`614.6 S / 111.8 G`** before unpack overhead. C4 requires measuring scans actually eliminated after batching. The shadow must also fit the 24 GiB build.

**30-minute kill.** Measure draft-head DRAM counters, exposed time, acceptance, and full round time. Pass engineering gate at `≥0.55 GB` fewer measured bytes per solo round, acceptance loss `≤0.05` tokens/round, and `≥4%` full-stack gain. Record gate requires `>606.8 S`, `>110 G solo`, `>170 G C4` under shared controls. Kill early if control already shares or caches enough head traffic to make `0.55 GB` impossible.

### W6-D02 · Keep a replay log for the GDN verification block

**Hook.** Verification needs one committed recurrent state after acceptance resolves. Writing eight full candidate states can cost more than reproducing the accepted updates.

**Algorithm.** Keep the F32 block-entry state immutable. Verify eight causal rows with one working state, recording exact per-row GDN inputs, gates, convolution boundary data, and ordering. If all rows commit, swap the endpoint pointer. Otherwise replay exactly the accepted state updates from the entry state using the canonical single-row arithmetic. Commit KV, convolution tails, tap cursor, and state under the same accepted-length index. Replay touches no expert weights.

**Gain and budget.** If control writes eight `60 MiB` snapshots and candidate writes one, gross avoidable writes are `420 MiB/round`. Charge log traffic plus entry read and final write on replay. Target **net `≥256 MiB/round`**, worth `0.177 ms S / 1.157 ms G` at assumed bandwidth. Allow `≤2 MiB` log and `60 MiB` working state/request. At six scalar FLOPs per F32 state element per replayed position, four positions cost about `0.38 GFLOP`. Measure actual instruction count. This mechanism alone reaches the record only from within that measured time margin.

**30-minute kill.** Inspect control stores first. Force each commit length `0…8`; compare every persistent state and the next 32 logits with canonical execution. Pass at zero mismatches, `≥256 MiB` net traffic reduction, and `≥2%` full-stack speedup S/G. Kill immediately if control already retains only an endpoint and compact journal. Apply the same three absolute record gates as W6-D01.

## 5. Prefill speed

Use fresh 16K and 64K prompts, wall time through first verified token, with PLE and draft initialization enabled. Report ordinary uncached prefill separately. At an illustrative `6.9 GFLOP/token`, `25K/40K` needs `172.5/276 TFLOP/s` on S and `6K/10K` needs `41.4/69 TFLOP/s` on G. Replace that estimate with actual context-dependent work, including indexer scores. [Local roofline accounting](./results/roofline_ceilings.md)

### W6-P01 · Select QSA blocks without spilling every score

**Hook.** Long-prefill QSA can spend bandwidth writing scores that immediately lose top-512 selection. Guess a threshold, score every block, and give overflow an exact recovery path.

**Algorithm.** Take a deterministic 256-block pilot per query to estimate the cutoff expected to retain 768 blocks. Fuse score evaluation with compaction of `(FP32 score, block ID)` into a 1,024-entry row buffer. Include ties. If survivor count lies in `[512,1024]`, exact stable top-512 over survivors equals full selection. For underflow or overflow, rerun that row with canonical full selection. Preserve causal masks, protected indexer precision, and score/ID tie order.

**Gain and budget.** With 8,192 eligible blocks, a materialized FP32 score write/read costs `65,536 B/query/layer`. At 768 survivors, paired write/read of 8-byte records costs `12,288 B`; gross saving `53,248 B`, less pilot and fallback. Ten QSA layers give `520 KiB/prompt token` at that eligibility. Stage 128 rows in `1 MiB`; pilot recomputation `≤3.125%` of indexer scores at this length. If selection consumes `35%` of wall time and halves, full speedup `1.212×`, taking illustrative `22.1K/5.0K` to **`26.8K S / 6.06K G`**.

**30-minute kill.** Capture real 16K/64K eligibility and score distributions. Include tied and adversarially ordered scores. Pass at identical selected IDs for every query, fallback `<3%` at 64K, `≥40%` lower selection time, and `≥8%` full-prefill gain on both chips. Kill if the control already avoids score spills or selection occupies `<10%` of wall time. Record only measured `>25K S / >6K G`, with `40K/10K` separate stretch gates.

### W6-P02 · Give all 80 HC wrappers one physical residual layout

**Hook.** Four HC residual streams repeatedly change consumers. A single physical layout can remove whole activation copies while keeping HC math in high precision.

**Algorithm.** Compare legal layouts for the four-stream tensor, including `[row tile, hidden slab, branch, lane]` with 32 consecutive hidden lanes. Annotate each HC read, mix, injection, and adjacent projection with measured input/output layout costs. Solve a shortest path over the 80-wrapper chain; transition cost includes any mandatory materialization. Emit producer epilogues and consumer loaders for the chosen layout. Preserve every original BF16 storage boundary, F32 accumulation order, and inter-CTA dependency. Measure occupancy and spills.

**Gain and budget.** One eliminated BF16 copy of `[4,2048]` saves `32 KiB/token` counting read plus write. Eliminating 40 such copies saves `1.25 MiB/token`, equivalent to `32.8 GB/s` at `25K` or `7.86 GB/s` at `6K`. Thus **raw bytes alone buy little** on either chip. The record hypothesis requires exposed synchronization or badly strided consumers. If those take `25%` of the pass and fall by `70%`, speedup `1.212×`. Zero new model FLOPs; cap layout workspace at `16 MiB`.

**30-minute kill.** Instrument actual copies and barriers first. Prototype two adjacent wrappers, compare all four residual streams bitwise, then replay the full layout plan. Kill if removable work is `<15%` of full time or estimated gain comes mainly from nominal bytes. Pass at `≥8%` measured end-to-end improvement, zero HC/tap mismatches, and no 16K regression on either chip. Apply the same absolute prefill gates as W6-P01; gains from the two proposals cannot be added without a combined run.

## 6. Extreme long context

At `8,388,608` positions, native FP8 QSA K/V alone costs **80 GiB** from `10 layers × 2 KV heads × 256 dimensions × K/V`; indexer, scales, and GDN are additional. Target and drafter configs give a native ceiling of `1,048,576` positions. Both proposals cover an **8M-token source archive** and feed short, original evidence to ordinary `flashnext` with FP8 QSA KV, F32 GDN, and DFlash2. Their exactness claims apply to the specified query classes. [Target configuration](./configs/qwen4_35b_a3b_fp8_config.json) · [Drafter configuration](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json)

### W6-C01 · Retrieve a passage nobody quoted in the question

**Hook.** Ask which passage three independently edited documents still share. The question contains no searchable phrase; the documents supply one another’s search key.

**Algorithm.** Build a suffix automaton over the shortest named document’s lossless byte sequence. Scan each remaining document. Track the maximum match length per state, propagate maxima down suffix links in descending state length, clipping to the parent’s maximum length. Take the minimum across documents and select the state with greatest common length. Recover original offsets, verify bytes in each source, and return all ties or apply a declared earliest-offset rule. Keep document boundaries explicit. This answers longest-common-passage queries, including passages absent from the question.

**Gain and budget.** Target `100%` exact offsets and passage bytes at 8M source tokens. For a shortest document of `1 MiB`, budget `≤2.1M` states and `≤160 MiB` host index including transitions and match arrays; measure allocator peak. Work is linear in scanned bytes plus states per document. Zero archive-sized GPU KV. A `4,096`-token evidence prompt takes `40 MiB` FP8 QSA KV plus `60 MiB` F32 GDN on either chip, before indexer, scales, and draft cache. Relative to native 8M KV, QSA payload falls `2,048×`.

**30-minute kill.** Build fresh 1M and 8M archives with 128 planted cases, duplicated passages, ties, UTF-8 boundaries, and one-byte near misses. Compare with an independent exact oracle on generated fixtures. Pass at `128/128` exact bytes and tie decisions, incremental GPU peak `≤192 MiB` above loaded engine, and warm query-to-first-verified-token p95 `<2 s S / <4 s G`. Report cold build separately. Kill on an offset error even if answer text looks right.

### W6-C02 · Find the single record that made two regions connect

**Hook.** In millions of weighted links, the decisive record can mention neither endpoint in the question. Retrieve the edge that first connects the endpoints as admissible cost rises.

**Algorithm.** Parse source records into undirected `(u,v,cost,source_offset)` edges. Sort by `(cost,source_offset)` and build a Kruskal reconstruction forest. Each successful union creates a parent keyed by its source edge. For query endpoints \(s,t\), their lowest common ancestor gives the first joining record and the exact bottleneck value \(\min_{\pi:s\leadsto t}\max_{e\in\pi}c_e\). Return original bytes at its offset. Equal-cost edges use declared source-order semantics; disconnected endpoints return `disconnected`. The model parses the question and explains the retrieved evidence.

**Gain and budget.** At `1M` vertices and `4M` extracted edges, 16-byte edge records cost `61.0 MiB`; budget `≤512 MiB` total host build memory including sort scratch, forest, and linear-space LCA index. Build `O(E log E)`, query `O(1)` after LCA preprocessing. No archive-length tensor operations. A `2,048`-token evidence window costs `20 MiB` FP8 QSA KV plus `60 MiB` F32 GDN on S/G. Target `100%` bottleneck value and decisive-source recall, including decoy edges with higher lexical similarity.

**30-minute kill.** Plant 256 questions across 1M/8M archives with ties, parallel edges, disconnected pairs, and irrelevant endpoint mentions. Check value and source ID against independent threshold-connectivity search. Pass at `256/256` exact retrievals, `≥250/256` correct end-to-end natural-language answers, incremental GPU peak `≤160 MiB`, and warm p95 `<1 s S / <2 s G`. Charge parsing, retrieval, evidence prefill, and DFlash2 verification. Report cold archive construction separately.