## 1. Four universal wildcards

**`1x` reference throughout — `303.45 / 68.55 tok/s`**, `sm_120 / sm_121`, from supplied silicon results. All Wave 12 numbers below are design points or kill thresholds. No new GPU measurements. Mechanisms screened against supplied exclusions and local frontier dossiers. Several exclusion entries are truncated, limiting any absolute novelty claim.

**Common power and timing contract.** Every test uses one request first, pinned inputs, same-chip A-B-B-A, measured wall time and energy. Kill any `sm_120` run exceeding `300.00 W` on board telemetry. GB10 budget for every idea is matched-control peak system draw `+3.0 W`, measured at the same meter. Report both peak watts and joules per completed unit. Each time box includes loading fixtures and timing. A missing fixture or unfinished run earns no pass.

### W12-U01 · Make the model pay for every expensive operation

**Hook.** Ask for a potential function that explains how a data structure can occasionally do expensive work and still stay cheap over its lifetime. One short witness can settle arbitrarily long executions.

**Mechanism.** Model emits rational coefficients \(a\), bound \(K\), and feature map \(\phi(s)\) over a supplied transition system. For every legal transition \(e:s\to s'\), check
\[
c_e+a^\top[\phi(s')-\phi(s)]\le K,\qquad a^\top\phi(s)\ge0.
\]
For polyhedral transition regions, require rational Farkas multipliers for each inequality. Summation certifies \(C_T\le KT+\Phi(s_0)\). Include expensive transitions and adversarial resets in the verifier. Model needs only text output.

**`1x` and budget.** Target raw decode `≥301.93 / 68.21`. At equal solved count, replacing 384 explanation tokens with 192 witness tokens buys `2.00×` fewer model tokens. Cap checker at `5 ms/case`, `256 KiB` host, `0 B` extra GPU memory, `0` added GPU FLOPs. One trajectory, no speculative expert union.

**24-minute kill.** Run 32 held-out queue, counter and resizing instances, half with false claimed bounds. Pass at `≥15/16` valid certificates, `0/16` false accepts, `≥1.5×` verified cases/s versus ordinary single-stream reasoning. Kill on one accepted false bound.

### W12-U02 · Recover a legal transaction order from ambiguous observations

**Hook.** Two writes can store identical values. A plausible account of which write a reader observed can still describe an impossible history. Make the model supply one executable serialization.

**Mechanism.** Emit permutation \(\pi\) of committed transactions. Require \(\pi(i)<\pi(j)\) whenever transaction \(i\) completed before \(j\) began. Replay reads and writes in transaction-local order from the supplied initial state. Each read must equal the latest write visible at that point, including earlier writes within the same transaction. Check final state. For impossible histories, submit precedence edges with independently checkable provenance and a directed cycle. Ambiguous reads cannot establish an edge without ruling out alternative writers.

**`1x` and budget.** Target `≥301.93 / 68.21`. Design point `160` witness tokens versus `400` narrative tokens, `2.50×` token reduction. At 64 transactions and 256 operations, `≤64 KiB` host scratch, `≤4,096` precedence checks plus 256 replay steps, `0 B / 0 FLOPs` extra GPU. Same interface for dense and MoE models.

**22-minute kill.** Run 40 generated histories with exhaustive ground truth on small instances. Include duplicate values, internal reads and real-time constraints. Pass at `≥36/40`, zero false certificates and `≥1.5×` certified histories/J versus direct answering. Kill if success requires identifying transactions by unique write values.

### W12-U03 · Prove two shapes equivalent by cutting both into the same pieces

**Hook.** Let the model solve a geometric equivalence problem by handing over pieces that physically fit both shapes. Checker needs integer arithmetic and two occupancy maps.

**Mechanism.** For finite lattice shapes \(A,B\), emit connected polyominoes \(P_j\) and placements \((R_{ij},t_{ij})\), \(i\in\{A,B\}\), with \(R_{ij}\) from the permitted rotation group. Verify for every cell \(x\),
\[
\sum_j \mathbf1[x\in R_{ij}P_j+t_{ij}]=\mathbf1[x\in i].
\]
Impose supplied piece limit \(k\), minimum piece area and allowed cuts. These constraints eliminate the trivial unit-square dissection. Same piece IDs must appear exactly once on each side.

**`1x` and budget.** Target `≥301.93 / 68.21`. Design point `2×` verified constructions/s from 128-token boundary-chain witnesses replacing 256-token coordinate listings. Two `64×64` byte occupancy maps cost `8 KiB`. Cap total host scratch at `64 KiB`, checker work at `32,768` integer cell visits. Extra GPU `0 B / 0 FLOPs`.

**20-minute kill.** Use 24 held-out puzzles with known dissections of at most four pieces and eight mutated invalid witnesses. Pass at `≥18/24` verified solutions, `8/8` mutant rejection and `≥1.4×` verified solutions/J versus direct coordinate generation. Charge malformed and oversized witnesses in full.

### W12-U04 · Let an LLM design a multicast code that survives a broken link

**Hook.** One transmitted symbol can serve different receivers when each already knows something different. Ask the model for local coding coefficients, then break links and check what every receiver can recover.

**Mechanism.** On a directed acyclic network, each edge carries \(g_e\in GF(256)^k\). Source edges start with basis vectors. At each node, \(g_e=\sum_{i\in\mathrm{in}(v)}a_{ei}g_i\). Use polynomial `0x11d`. For each declared single-edge outage, zero that edge and propagate again using **the same coefficients**. Every sink must have transfer rank \(k\). Model returns sparse coefficient assignments. Exact checker supplies first deficient sink and outage for one sequential repair.

**`1x` and budget.** Target `≥301.93 / 68.21`. Design point `1.5×` verified networks/J at equal success. For 32 edges, indegree ≤4, eight source symbols and 33 outage cases, propagation costs at most `33,792` field multiply-adds plus sink elimination. `≤128 KiB` host, `0 B / 0 FLOPs` extra GPU. Repair tokens count against the original request.

**25-minute kill.** Run 20 feasible networks with hidden edge renamings and independently verified solutions. Pass at `≥16/20` all-outage certificates, `≥1.5×` verified networks/J versus equally budgeted direct coefficient generation, zero false passes under independent field arithmetic.

## 2. Two radical quantization and sizing moonshots

**Quality and size contract.** Use `34.53B` transformer weights for comparison, approximately `32.20B` routed and `2.33B` other. Charge dictionaries, scales, padding, draft model, KV and allocator high-water explicitly. Host BF16 token and n-gram tables add `1.02 + 40.96 GB`. On Spark those bytes consume physical UMA. Report both GPU allocations and total resident memory. Graduation requires matched BF16 top-1 `>98.15%`, raw full-vocabulary KL `<0.0151`, and three-task mean `>84.63012` at the published xhigh settings, equivalent to `>99.6%` of `84.97`. Report paired uncertainty and each task separately. Sub-30-minute tests below can eliminate candidates. Benchmark superiority requires full runs. [ISTA-DASLab model card and evaluation protocol](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

### W12-Q01 · Encode sixteen weights as an interference pattern

**Hook.** Store eight two-bit phases. Their interference reconstructs sixteen signed weights. Cross terms let one stored phase affect many magnitudes without storing a residual matrix.

**Mechanism.** For each 16-weight block choose \(z_j\in\{1,i,-1,-i\}\), \(j=1,\ldots,8\). Decode
\[
\hat w_k=s\left(\left|\sum_{j=1}^8 A_{kj}z_j+b_k\right|^2-c_k\right).
\]
Learn \(A,b,c\) per projection family. Nonzero reference field \(b\) breaks global-phase ambiguity. Enumerate all `65,536` codes offline on pilot blocks, minimize \((w-\hat w)^\top H(w-\hat w)\). At inference, two 8-bit indices select partial complex fields from two `256×16` tables. Combine in registers. No EXL3 table folding or assumed rank reduction.

**`1x` and budget.** Working target `320 / 72 tok/s` at `1,024` generated tokens. Per 128 routed weights, eight 16-bit codes plus one FP16 scale give `1.125 bpw`. At six effective bits for other tensors, `1.454 bpw`, `5.845 GiB` body. `120 × 32 KiB = 3.75 MiB` partial-field tables in complex FP16. **8 GiB fit leaves 2.151 GiB** for everything else after those tables. Decode adds about `7 FLOPs/weight` and `8 B/weight` of on-chip table reads. Cache misses can erase the entire DRAM saving.

**27-minute kill.** Fit one middle-layer projection on calibration blocks. Score 4,096 untouched blocks and replay real `B=1` routes. Pass only if output MSE ≤ matched EXL3, routed-kernel time ≤`85%` of EXL3 on each chip, and measured allocation ledger projects ≤`8.00 GiB` at declared context. Kill immediately if partial-field reads appear as `>0.25` additional DRAM B/weight. One-layer pass buys a conversion experiment.

### W12-Q02 · Quantize in reversible nonlinear lifting coordinates

**Hook.** Move distortion into a detail coordinate that the expert can tolerate. A nonlinear inverse reconstructs all four weights from one byte, with ordinary table lookup in the decode kernel.

**Mechanism.** Split a four-weight vector into \(a,b\in\mathbb R^2\). Fit two small nonlinear maps per projection family:
\[
d=b-P(a),\quad u=a+U(d),\qquad
\hat a=\hat u-U(\hat d),\quad \hat b=\hat d+P(\hat a).
\]
Store three bits per \(u\) coordinate and one per \(d\) coordinate. Jointly search all 256 assignments against measured activation-weighted distortion. Tabulate four reconstructed FP8 values per byte and include FP8 rounding in the search. The transform is reversible before quantization. Both detail coordinates retain independently selected bits.

**`1x` and budget.** Target `315 / 72 tok/s`. With one FP16 scale per 128 weights, routed rate `2.125 bpw`, whole-body `2.3865 bpw`, `9.593 GiB`. `120 × 1 KiB` decode tables. Leaves `6.406 GiB` under a `16 GiB` resident ceiling before runtime allocations. Per four weights, one payload byte, one four-byte on-chip lookup, eight ordinary dot-product FLOPs, plus amortized group scaling.

**26-minute kill.** Fit gate, up and down tables on one routed layer. Compare against EXL3 and equal-byte unconstrained four-vector k-means on unseen routes. Pass if layer-output error ≤EXL3, within `3%` of unconstrained k-means, and fused decode time ≤`90%` of EXL3 on both chips. Kill if pack metadata pushes effective width above `2.50 bpw` or projected peak above `16 GiB`. Full conversion then faces both quality bars above.

## 3. Two zombie-synergy rescues

### W12-Z01 · Compile the missing router comparison into the FP4 projection

**Hook.** Spark’s `OUT_COMP=2` already cut relative error to `0.0095` and recovered `18/20`. Test whether the remaining loss comes from getting one pair of experts in the wrong order.

**Mechanism.** Let \(E=W_{\rm ref}-W_{\rm compensated}\) after Col-64 and rank-16 correction. For frequently contested router pairs \((i,j)\), precompile
\[
v_{ij}=E^\top L^\top(r_i-r_j).
\]
Here \(L\) is the actual linear map between projection output and router input. For a measured scalar normalization \(g_t\), correct the comparison by \(g_t v_{ij}^{\top}x_t\). First verify that this factorization holds on the production path, including HC and normalization. If normalization changes between arms, charge and evaluate the missing scalar term. Apply corrections only to supported comparisons around the top-eight boundary. Resolve inconsistent pair decisions with the native reference fallback and time it.

**`1x` and budget.** Spark target `≥72.0 tok/s`, `Hard-20 ≥19/20`, against the `73.16` P1-B0 speed lead. `sm_120` transfer target `≥300.0`. For 64 pairs, width 4,096 and 30 layers, FP16 sidecar `15 MiB`. Two comparisons/layer cost `491,520 FLOPs` and `480 KiB` worst-case reads/token. Secondary Spark `C4 ≥225`.

**24-minute kill.** Fit pairs on separate traces. On unseen traces, require predicted correction sign correct on `≥90%` of native/FP4 boundary disagreements, fallback `<1%`, both exact suites `6/6`, Hard-20 `≥19/20`. Kill at minute five if the measured path factorization explains `<90%` of comparison-error variance. Keep Col-64 and rank-16 active in both arms.

### W12-Z02 · Add three checksum measurements to a damaged MXFP8 projection

**Hook.** MXFP8 can spread small errors everywhere while one channel dominates a bad recurrent write. Measure three independent sums of the reference projection cheaply enough to locate that channel online.

**Mechanism.** For each protected group of 32 output rows, precompute three FP32 rows \(h_j^\top W_{\rm ref}\), with \(h_{0i}=1,\ h_{1i}=i/32,\ h_{2i}=(i/32)^2\), \(i=0,\ldots,31\). Compute syndrome \(s_j=(h_j^\top W_{\rm ref})x-h_j^\top y_q\). A one-coordinate error obeys \(32s_1/s_0=i\) and \(s_0s_2=s_1^2\). Round the candidate index, require a calibrated minimum \(|s_0|\) and normalized quadratic residual, then add \(s_0\) at that index before the recurrent update. Dense errors can mimic this syndrome. Held-out false repairs decide viability.

**`1x` and budget.** Target `≥322.0 tok/s` on the `328.21` EXL3 `btree_512` arm and `≥67.0` on Spark. For 256 protected rows/layer, input width 2,048 and 30 layers, `5.625 MiB` FP32 checksum weights and `2.949 MFLOPs/token` for projections, plus `≤0.05 MFLOPs` for syndromes. Peak extra GPU allocation `≤6 MiB`. Compare against MXFP8 with identical BA split settings.

**25-minute kill.** Replay 2,048 held-out writes with reference outputs. Pass if fired repairs reduce reference squared error on `≥95%` of firings, remove `≥30%` of total error on flagged writes, lift Hard-20 from `17/20` to `≥19/20`, and preserve exact `6/6+6/6` and speed floors. Kill if fewer than `5%` of high-error writes exhibit a recoverable syndrome.

## 4. Two decode moonshots

**Joint-stack accounting.** Replay production `SWITCH`, weak-link splice, edit realignment and online drafter bias together. Compute \(v=\sum n_{\rm committed}/\sum t_{\rm round}\). Charge rejected rows, fallbacks and graph transitions. The `+9.76%` counterfactual token gain, `35.1%` edit frequency and `+3.78%` drafter result do not establish independent speed multipliers. Run certified FP8 first, EXL3 second against its own control. Compare code with code and prose with prose.

### W12-D01 · Compile verifier weight tiles into shared arithmetic circuits

**Hook.** Several output rows can request the same weighted partial sum of the same input coordinates. Compute that expression once, then let many rows consume it. Reuse happens inside one request, including a single verifier row.

**Mechanism.** Within a fixed input-column slab, start from leaves \((j,w_jx_j)\). Hash-cons identical ordered adjacent subtrees across output rows. Select subtrees by measured savings after charging node IDs, consumer references and spills. Execute one warp-local topological program per slab. Preserve native operand precision and reduction subtrees wherever exact-path parity is claimed. Native MMA accumulation can prevent legal substitution. Measure that failure rate on the real kernel. Compile actual FP8 symbols and separately the actual unpacked EXL3 symbols.

**`1x` and budget.** `3.45` committed tokens per `5.60 / 28.00 ms` gives **`616.07 / 123.21 tok/s`**. Secondary targets `C8 ≥1,300 / C4 ≥229`. Total target-plus-draft budgets `≤8.0 / 6.0 GB` DRAM and `≤80 GFLOPs/round`, circuit scratch `≤32 KiB/CTA`, metadata `≤10%` of replaced weight bytes. At `616.07`, workstation ceiling `0.487 J/token`. Even deleting a kernel with `46.2%` time share gives only `1.86×` at fixed acceptance. Dense projections or measured acceptance must supply the remainder.

**28-minute kill.** Compile six hot matrices spanning routed and dense work. Replay real verifier shapes and route unions. Insert measured kernel times into complete round traces, with untouched time charged in full. Pass only if replay clears `606.84 / 119.8`, timed joint-stack runs clear both thresholds, exact suites pass and no GPU spills occur. Kill at minute six if even zero-cost execution of all eligible subtrees misses either target.

### W12-D02 · Draft a whole constituent tree in one verifier round

**Hook.** Independent slot predictions struggle with paired delimiters, coordinated phrases and code constructs. Let one small grammar choose the structure and terminals of an entire continuation before native verification.

**Mechanism.** From existing draft taps, predict scores for 64 binary grammar rules and 16 preterminal classes. For 12 positions run conditional Viterbi CKY,
\[
V[A,i,j]=\max_{A\to BC,\;i<k<j}\bigl(r_{A,BC}(h)+V[B,i,k]+V[C,k,j]\bigr).
\]
Leaves use tap-conditioned terminal scores over the existing draft shortlist. Train on target continuations from disjoint sessions. Emit one best token path, apply the live edit/splice machinery, verify from committed native state. Split and grammar decisions never launch additional target experts.

**`1x` and budget.** `6.20` committed tokens per `10.00 / 50.00 ms` gives **`620 / 124 tok/s`**. Secondary `C8 ≥1,300 / C4 ≥229`. A 12-position chart has 286 split locations across all spans, at most `18,304` rule/split evaluations. Chart and backpointers `<16 KiB/request`, head `≤2 MiB`, incremental head compute `≤4 MFLOPs/round`. Combined target-plus-draft DRAM `≤14 / 10 GB/round`. Workstation `≤0.484 J/token`.

**27-minute kill.** Fit only the small head on cached traces, then replay ≥512 unseen real prefixes per chip. First kill if an oracle choosing the best generated parse cannot attain `6.20` mean commits at the measured round times. Pass requires live `>606.84 / >119.8`, both secondary bars, identical greedy outputs, and positive improvement over the entire enabled stack. Report code and prose separately.

## 5. Two prefill moonshots

### W12-P01 · Distill expert matrices into bidirectional channel scans

**Hook.** Treat feature channels inside an expert as a one-dimensional signal. A compact forward/backward state carries distant channel interactions while dense local blocks preserve short-range detail. Prompt time remains fully causal.

**Mechanism.** Fit a fixed channel permutation and block-semiseparable operator per prompt projection:
\[
s_{i+1}^{+}=A_i^+s_i^++B_i^+x_i,\quad
s_{i-1}^{-}=A_i^-s_i^-+B_i^-x_i,\quad
y_i=D_ix_i+C_i^+s_i^++C_i^-s_i^- .
\]
Use diagonal \(A_i^\pm\), rank eight, segmented parallel scans **across channels**. Train against the native projection on real routed activations. Preserve native GDN token recurrence, state handoff and decode weights. This attacks off-diagonal block rank while allowing full global matrix rank.

**`1x` and budget.** Decode target `303.45 / 68.55`. For a `2,048²` projection, 32 blocks of 64 give `197,120` student coefficients versus `4,194,304` native. About `0.395 / 8.389 MFLOPs` per row, student/native. Two BF16 state arrays for 256 rows cost `256 KiB`. Cap all extra workspace `32 MiB`, deployed student `2 GiB`. If eligible operators occupy `60%` of PF wall time, run `4×` faster, and overhead costs `2.5%` of original wall time, cold PF becomes **`22,786 / 7,697 tok/s`** from conservative `13,102 / 4,426`.

**28-minute kill.** Fit one gate/up/down triplet, replay production route sizes, then time an integrated cold prompt with the available pilot layers. Pass to full conversion only if measured eligible share `≥60%`, triplet speedup `≥4×`, held-out expert-output relative RMS `≤1%`, workspace `≤32 MiB`, and projected whole-model speed clears both targets. Final pass requires actual cold `32K` on both chips, Hard-20 `≥19/20` and native continuation checks.

### W12-P02 · Pack two bipolar dot products into one INT8 accumulator

**Hook.** Two output neurons can share one tensor-core accumulator if their partial sums occupy disjoint radix digits. The wager is whether a prompt-only bipolar student can preserve quality long enough to exploit that packing.

**Mechanism.** Distill selected prompt projections to bipolar weights and activations with learned scales. For 32 input bits \(a_i\) and two weight-bit rows \(u_i,v_i\), feed `INT8` operands \(a_i\) and \(u_i+64v_i\). The `INT32` fragment is
\[
p=\sum_i a_i u_i+64\sum_i a_i v_i.
\]
Both counts lie in `[0,32]`. Extract each after **every 32 products**. Reconstruct each bipolar dot as \(4c-2\sum a_i-2\sum w_i+32\). Prestore weight counts. Keep unpack, activation counts and accumulation on chip. Baseline controls include ordinary bipolar kernels with identical student weights.

**`1x` and budget.** Decode target `303.45 / 68.55`. Per row pair and 32 columns, `8 B` packed weight bits plus two count bytes before alignment, 32 INT8 MACs in place of 64, two digit extractions, two affine corrections. Full routed bit payload `3.75 GiB` before counts. Stream one layer at a time from host if required, cap GPU staging at `256 MiB`, charge all transfers to cold PF. If eligible fraction is `90%`, measured packed speedup `2×` and total added overhead `3.4%`, cold PF reaches **`22,435 / 7,579 tok/s`**. The `90%` premise is the first kill.

**26-minute kill.** Profile native PF first. Kill if even the measured best possible packed speedup cannot clear both targets. Exhaustively check count extrema and random fragments against scalar binary arithmetic. Replay six routed matrix shapes including unpack and staging. Pass to full student only on `≥2×` measured eligible speedup, `≤3.4%` total overhead, held-out projected-output RMS `≤1%`, and zero recurrence changes. Final pass requires cold PF `>22,100 / >6,839` and Hard-20 `≥19/20`.

## 6. Two extreme-context and KV moonshots

### W12-L01 · Spend eight bits jointly on a key and a value

**Hook.** Independent four-bit keys and values force a rectangular grid. Spend the same byte on any of 256 learned key–value pairs. Let one operand borrow representational precision from the other.

**Mechanism.** Pair one key coordinate with one value coordinate using a fixed per-head matching chosen on calibration data. A byte indexes centroid \((k_c,v_c)\). Fit assignments on disjoint traces against full attention output
\[
\min_{C,c}\sum_q\left\|
\sum_t\operatorname{softmax}_t(q^\top K/\sqrt d)V_t-
\sum_t\operatorname{softmax}_t(q^\top\hat K/\sqrt d)\hat V_t
\right\|^2.
\]
Score **native and candidate QSA block selection** during fitting and evaluation. Record pre-selection misses separately. For a lossless variant, append exact original FP8 pairs only where decoded bytes differ, plus bitmap. Accept its size only after counting every escape.

**`1x` and budget.** At `C4@262K`, target `≥0.98×` matched one-stream long-context speed on each chip and total peak `≤24.00 GiB`; `C4` denotes four resident contexts, with one active stream timed first. Payload `1 B/pair`, `4 bits/scalar`, plus dictionaries, matching and any page scales. FP8 paired table `512 B/head/layer`. Two table reads per visited pair if K and V are fetched in separate passes. Ordinary attention dot and value FLOPs persist. For \(M\) pairs and escape fraction \(e\), lossless payload is \(M(1+1/8+2e)\) bytes before headers. Eight-bit dictionaries alone confer no lossless claim.

**28-minute kill.** Fit two representative QSA layers. Compare on unseen queries against independent four-bit K/V and live Lloyd-Max V. Kill if block-selection recall declines, attention-output MSE improves `<20%` over the better control, or metadata breaks the measured `24 GiB` ceiling. Integrated pass requires Hard-20 `≥19/20`, exact `6/6+6/6`, and speed floor. Lossless designation additionally requires byte-identical full reconstruction and measured fit with escapes enabled.

### W12-L02 · Find an 8M-token interval that matches two hidden account balances

**Hook.** Plant a needle identifiable only from what happened *between* two distant records. Neither endpoint contains a searchable answer. An exact join over prefix sums recovers both endpoints despite reversals and repeated partial totals.

**Mechanism.** Parse signed two-field records \(a_t\in\mathbb Z^2\), retain original token offsets, form 64-bit prefix pairs \(P_j=\sum_{t\le j}a_t\). Query supplies \(\Delta\). A qualifying interval satisfies \(P_i=P_j-\Delta,\ i<j\). Sort `(prefix pair, position)` once. Translation preserves lexicographic order, so merge the sorted stream with its translated copy. Within matching groups count ordered positions and recover the unique witness or report ambiguity. Bound each field to signed 32 bits per record and \(N\le2^{23}\), preventing prefix overflow. Feed original endpoint windows to one model stream.

**`1x` and budget.** Post-retrieval decode target `≥297.38 / 67.18 tok/s`. Declare cold ingestion, lookup and time to first answer separately. At `8,388,608` tokens, raw `uint32` tape `32 MiB`. Even at one record/token, padded `24 B` index entries cost about `192 MiB` per array. Two arrays, tape and `≤96 MiB` sort scratch fit within `513 MiB` including sentinel and alignment. Query reads about `384 MiB` in the worst-case two-stream scan, plus grouped-position checks. Integer comparisons and additions dominate, extra floating-point work `0`. Target lookup `≤15 / 45 ms`. This gives exact recall for the stated interval-query family.

**23-minute kill.** Cold-ingest one actual `2²³`-token tape on each chip. Issue 64 unique, 16 ambiguous and 16 absent queries with negative balances, repeated prefixes and endpoint distances up to the full tape. Pass only at `96/96` correct classifications, `64/64` byte-exact endpoint payloads, `≤513 MiB` extra peak allocation, and p95 lookup within both latency budgets. Kill on one false unique answer, even if the language model guesses the planted payload.