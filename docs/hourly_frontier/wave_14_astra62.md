**1x decode first.** Supplied M4C controls are **331.63 tok/s** on Max-Q at C1@1024 and **70.66 tok/s** on Spark at C1@256. Max-Q needs **1.830×** to clear 606.8. Spark needs separate, matched prose and code runs to clear **91** and **226**. At 131K, cold prefill needs **2.526×** on Max-Q and **1.665×** on Spark. A 2× kernel win alone cannot close the Max-Q gap.

Fourteen untested proposals follow. Screened against supplied exclusions, 52 local Wave 1–13 dossiers, and batch ledgers. Novelty claim covers those records. All throughput figures below are **conditional design points or pass bars**. No new GPU measurements.

**Accounting used throughout.** Chip order is Max-Q / Spark. Max-Q board limit **≤300.00 W**, with **285 W** operating target for MQ3 experiments. Spark experiment budget **≤140 W measured SoC power** where telemetry permits, with whole-system watts logged separately. NVIDIA specifies 140 W SoC TDP and a 240 W supply. At peak bandwidth, each additional physical MiB costs at least **0.585 / 3.841 µs**. Every timed test includes fallback, setup attributable to the request, and output commit. Sub-30-minute tests start with resident controls and prepared pilot kernels. [NVIDIA Spark hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

## 1. Four universal wildcards

All four use one ordinary generation stream. Solver consumes a bounded description on CPU. **Zero additional model passes, expert unions, GPU scratch, or GPU arithmetic** beyond the stated generated-token budget. Raw 1x target is **331.63 / 70.66 tok/s** on the supplied Qwen controls. Gain is measured in correctly solved tasks per wall-second. The same interface works with dense and MoE models.

### W14-U01 · Reconstruct an object from distances nobody labeled

**Hook.** A model reading aggregate measurements tends to invent which pair produced which distance. Let it propose the measurement interpretation. Recover every compatible geometry, including genuinely ambiguous answers.

**Algorithm.** For integer points on a line, let \(D\) be the multiset of pairwise distances and \(L=\max D\). Place \(0,L\), remove one \(L\). At each node with placed set \(S\), largest remaining distance \(d\) forces the next extreme candidate into \(\{d,L-d\}\). Try \(x\) only if the multiset \(\{|x-s|:s\in S\}\) fits the remaining multiplicities. Subtract, recurse, restore. Canonicalize reflection only at completion. Two inequivalent leaves certify nonidentifiability. Search exhaustion certifies uniqueness.

**1x gain and budget.** Target **1.75× correct reconstructions/s**. At \(n=24\), input has 276 distances, **1,104 B** as `uint32`. Cap search at 100,000 nodes, **4.8M** integer distance/multiplicity operations, **2 MiB** host scratch, 128 generated tokens. A capped search returns unresolved.

**22-minute kill.** GPU generates formulations for 80 unseen instances, including 20 ambiguous and 20 inconsistent sets, paired against direct answers at equal wall budget. Pass at **≥72/80** exact, **zero false uniqueness claims**, and **≥1.75×** correct/s.

### W14-U02 · Make “sensor A is more informative” executable

**Hook.** A model claiming one observation system can replace another must supply the randomized adapter that performs the replacement for every hidden state.

**Algorithm.** Model extracts rational row-stochastic channels \(P,Q\) with common state rows. Solve
\[
PK=Q,\qquad K\mathbf1=\mathbf1,\qquad K\ge0.
\]
Feasible \(K\) is an executable garbling. For infeasibility, write constraints as \(Az=b,\ z\ge0\), return rational \(y\) satisfying \(A^\top y\ge0,\ b^\top y<0\). Verify certificates exactly, including model-extracted state labels. Test reverse direction separately when question asks equivalence.

**1x gain and budget.** Target **2.0× correct comparisons/s**. Eight states and two eight-symbol channels require 64 adapter variables and at most 72 equalities. Input matrices **1 KiB** at eight bytes/entry. Host cap **16 MiB**, **20M arithmetic operations**, 160 generated tokens. Rational growth counts against wall time.

**20-minute kill.** Forty paired sensor-design problems, half containing channels incomparable in either direction. Pass at **≥36/40**, zero invalid certificates accepted, and **≥2.0×** correct/s including extraction errors.

### W14-U03 · Divide an ordered inventory with the fewest physical cuts

**Hook.** Equal counts are easy if items can move freely. Make the model recover the cheapest fair allocation when switching recipients requires cutting a continuous strip.

**Algorithm.** For ordered colors \(c_1,\ldots,c_n\) with even multiplicities, let \(F_t(a,b)\) be minimum cuts after assigning \(t\) items, with first recipient’s color counts \(a\) and last recipient \(b\). For next recipient \(j\),
\[
F_{t+1}(a+\mathbf1_{j=1}e_{c_{t+1}},j)
=\min_b\bigl[F_t(a,b)+\mathbf1_{j\ne b}\bigr].
\]
First assignment costs zero. Prune counts exceeding half totals. Recover optimal cuts from predecessors. Model handles natural-language ordering and color aliases.

**1x gain and budget.** Target **2.0× optimal allocations/s**. Four colors, twelve items each give \(7^4=2,401\) count states. At most **460,992** transitions, **19,208 B** for two `uint16` cost layers including both recipient states, **<256 KiB** predecessor storage, 96 generated tokens.

**18-minute kill.** Sixty shuffled, blinded inventories with independently checked optima. Pass at **≥57/60** correct minimum and cut locations, **zero invalid accepted splits**, **≥2.0×** correct/s.

### W14-U04 · Recover hidden dice from their sum distribution

**Hook.** Two unfamiliar dice can produce the same sum histogram as standard dice. Ask the model to recover all physically realizable explanations before naming one.

**Algorithm.** Encode exact pair counts as \(H(z)=\sum_s h_sz^s\). Seek integer polynomials \(A,B\) with nonnegative coefficients, \(AB=H\), prescribed face counts \(A(1),B(1)\), and specified face-label bounds. Factor primitive \(H\) over \(\mathbb Z[z]\), enumerate complementary allocations of irreducible factors, integer content and powers of \(z\). Verify coefficient convolution. Remove die-exchange symmetry. Preserve distinct factorizations.

**1x gain and budget.** Target **1.8× correct/s**. Degree ≤48 gives **196 B** of 32-bit input counts. Cap at \(2^{16}\) candidate allocations, **16 MiB** host scratch, 128 generated tokens. Direct final verification costs at most **625 integer multiply-adds** per degree-24 candidate pair.

**20-minute kill.** Fifty unseen histograms with impossible instances, repeated face labels and multiple valid factorizations. Pass at **≥46/50** complete answer sets, zero invented distributions, **≥1.8×** correct/s.

## 2. Two radical MQ3C quantization proposals

The actual routed count is \(40\cdot256\cdot3\cdot2048\cdot512=32,212,254,720\). **One routed bpw costs exactly 3.75 GiB**, or **120 MiB per plain token** at top-8. Both proposals preserve shared gate/up input transform `suh`. Target **≤14 GiB measured peak** at 1x@256. Count weights, codebooks, alignment, draft, allocator, scratch and KV. Report host embedding and PLE bytes separately, and include every tensor belonging to the comparison denominator when reporting effective bpw. [Checkpoint config](./configs/qwen4_35b_a3b_fp8_config.json) · [Certified v1 layout](./configs/quant_exl3_3090_v1.json)

**Graduation for both.** Full-vocabulary matched KL **<0.0151**, top-1 **>98.15%**, Hard-20 **≥19/20**, AIME25 **≥29/30** under matched protocol. Separately require **>99.6% paired BF16 task-average recovery** under the GSQ evaluation recipe. Test AIME separately from recovery. A layer pilot can eliminate either codec. Only full-model evaluation can establish these wins. [Local GSQ comparison protocol](./docs/hourly_frontier/wave_13_astra62.md)

### W14-Q01 · Store overlapping weight vectors on one circular tape

**Hook.** A 22-bit address can select among four million 16-weight vectors while storing just four million scalars. Neighboring addresses share fifteen physical values. The experiment asks whether that overlap buys enough codebook capacity to beat v1.

**Codec.** Learn one cyclic FP16 tape \(T\) of length \(2^{22}\). For each 16-weight block encode offset \(j\), reconstruct \(\hat w_i=sT[(j+i)\bmod2^{22}]\). Share one FP16 scale across 256 weights. Offline, seed tape from training blocks, retrieve candidate windows by approximate nearest neighbors, rerank under actual input covariance, then alternate offset assignment and least-squares updates of shared tape entries. A held-out tape-position histogram exposes collapse onto a small effective dictionary.

**1x gain and budget.** Target **≥1.05× matched v1**, or **≥304.97 tok/s** against its lower Max-Q control. Spark uses measured Spark EXL3 control. Rate \((16\cdot22+16)/256=\mathbf{1.4375}\) routed bpw, **5.390625 GiB**, **172.5 MiB** routed codes/plain token. Tape **8 MiB**. With all comparison overhead capped at another **2.25 GiB including tape**, effective rate **1.901 bpw** over 34.53B weights. Native routed dot work **2.013 GFLOP/token**, plus up to one scale multiplication/weight. Critical risk is **32 logical lookup bytes per 16 weights**, potentially two physical sectors per lookup.

**27-minute kill.** Test 32 frequency-stratified experts with disjoint fitting and replay tokens. Pass only if covariance-weighted output error **≤0.95× v1**, measured physical bytes **≤0.95× v1**, and timed grouped GEMV **≥1.05× v1** on each chip. Kill an 8 GiB deployment claim if measured non-routed residency exceeds **2.609375 GiB**.

### W14-Q02 · Encode six weights as oriented areas

**Hook.** Six signed areas describe the six coordinate-plane shadows of a parallelogram in four dimensions. Store two edge choices and a coordinate chart. Geometry couples amplitudes and signs without a rank restriction on the expert matrix.

**Codec.** Choose \(u,v\) from two learned 16-entry banks of four-vectors. Form six minors \(p_{ij}=u_iv_j-u_jv_i\), \(i<j\). They obey
\[
p_{12}p_{34}-p_{13}p_{24}+p_{14}p_{23}=0.
\]
Two bits select one of four learned orthogonal \(6\times6\) charts \(R_c\). Reconstruct \(sR_cp\). Enumerate all 1,024 codes under calibration covariance. Precompute selected vectors directly. First measure the error floor with *continuous* \(u,v\). Failure there kills the geometry before codebook training.

**1x gain and budget.** Target **≥1.08× matched v1**, **≥313.69 tok/s** against lower Max-Q control. Ten bits/six weights plus FP16 scale per 192 weights gives **1.75 routed bpw**, **6.5625 GiB**, **210 MiB/plain token** before row-tail padding. Table **12 KiB** per projection family, **12 on-chip lookup bytes/group**, one scale multiplication/weight plus native dot work. With **2.25 GiB** other comparison bytes, effective rate **2.192 bpw**. Only **~32 MiB** remain under 2.2 effective bpw for any uncounted padding or metadata. Pack across row tails or fail size gate.

**25-minute kill.** Across 32 experts, first fit continuous nearest chart, then discrete codes. Kill if continuous output error exceeds v1, discrete error exceeds **0.95× v1**, physical pack exceeds **2.2 effective bpw**, or resident-table GEMV misses **1.08×**. Compare against an unconstrained 1,024-vector table at identical rate to price the area constraint.

## 3. Two failed-run rescues

### W14-Z01 · Give the failed four-bit weights a lossless local alphabet

**Hook.** `W13-NEON-12` measured equal mixed-MMA issue rate and 0.2322 layer error. Keep its four-bit transfer goal. Let each nibble address the **actual official FP8 bytes** present in its sector.

**Kernel.** For every 64 consecutive weight bytes, collect distinct bit patterns \(A\). If \(|A|\le16\), encode a 16-byte palette plus 32 bytes of indices. Otherwise store the raw 64 bytes. A tile bitmap selects format. Decode \(w_i=A[c_i]\) in registers before ordinary official FP8 MMA, preserving scale, signed zero, reduction order and original bits. Select palette/raw independently for gate, up and down. Random high-entropy sectors escape immediately.

**1x gain and budget.** At compressible fraction \(p\), bytes per sector are \(64-16p+1/8\), before tile offsets and alignment. At \(p=0.80\), payload ratio **0.802**. If these reads occupy half wall time and unpack costs 2% of baseline, 1x projects to **360.1 / 76.7 tok/s**. Model FLOPs unchanged. Charge one indexed byte selection per weight, physical offsets, and **≤32 KiB/CTA** staging. Both chips use ordinary FP8 issue rate.

**17-minute kill.** Census all Layer-16 sectors first. Kill if aligned physical ratio **>0.82**. Replay actual `m_e=1,16,128` mixtures. Pass at **zero reconstructed-byte, accumulator and token-SHA mismatches**, **≥1.10×** routed replay at observed shape mix, and **no regression at `m_e=128`**. A palette histogram alone earns no promotion.

### W14-Z02 · Share one triangular factor between sibling GDN heads

**Hook.** The failed `C=256` Woodbury run spent 41.55 ms joining chunks. Qwen has 32 value heads but only 16 key heads. Search for exact reuse across sibling heads *within* the winning `C=64` chunk.

**Algorithm.** Strip nonzero cumulative decay by diagonal similarity, verifying the engine’s gate convention. In normalized coordinates write \(T_h=I+\operatorname{diag}(\beta_h)L\), where \(L\) is the strictly lower shared-key Gram factor. If sibling gates differ in only \(s\) rows, \(T_b=T_a+UV^\top\), with \(U\) selecting those rows. Then
\[
T_b^{-1}Y=T_a^{-1}Y-
T_a^{-1}U(I+V^\top T_a^{-1}U)^{-1}V^\top T_a^{-1}Y.
\]
Use only **bit-identical** common gate entries. Execute native paired solves for \(s>2\), singular scaling, or failed range checks. Equal key-head IDs alone do not establish equal factors.

**1x gain and budget.** Decode target **331.63 / 70.66**. For \(C=64,s=2,d_v=128\), correction’s two skinny products cost **65,536 FLOPs** per sibling RHS block, plus two triangular RHS columns and a \(2\times2\) solve. Temporary FP32 matrices \(64\times2,\ 2\times128,\ 2\times2\) cost **1,552 B**. Target **1.15× paired C64 stage**. If that stage occupies 15% of PF wall, end-to-end gain is **1.020×**.

**16-minute kill.** Count \(s\) on 65,536 real head-pair chunks. Kill immediately if **<50%** have \(s\le2\) or normalization fails numerical range. Pass timed stage **≥1.15×**, relative error **≤1.84e-4** against the same reference, **zero continuation-SHA changes**, zero spills. Continuous independent beta gates would kill this in the census.

## 4. Two 1x decode moonshots

Both retain a single canonical greedy target verifier. Count committed tokens \(A\), including correction/bonus exactly once. Throughput is **\(\sum A/\sum t_{\rm round}\)**. Every test charges the actual per-layer expert union, draft head, target verification, rollback, KV, and commit. A matched four-prompt mean is an additional comparison to the public workstation result.

### W14-D01 · Give speculative decoding a blank symbol and a movable clock

**Hook.** Fixed draft slots make an early timing mistake expensive. Let 24 cheap draft frames emit native tokens or blanks. A token can move several frames without forcing every later prediction to move with it.

**Algorithm.** Fit a connectionist temporal classification head on frozen draft features. For target continuation \(y\), minimize
\[
-\log\sum_{\pi:B(\pi)=y}\prod_{i=1}^{24}q_i(\pi_i),
\]
where \(B\) merges consecutive repeats and deletes blanks in standard CTC order. Retain top eight candidate IDs per frame plus blank. A repeated native token requires a separating blank. Collapse best path, verify up to 16 resulting tokens, commit canonical prefix. One target chain. Measure the oracle longest representable prefix before fitting anything.

**1x gain and budget.** Design points **612.2 Max-Q** at \(A=6,t=9.8\) ms, **92.3 Spark prose** at \(6/65\) ms, **229.5 Spark code** at \(7/30.5\) ms. A \(256\times9\) FP16 reranker costs **4,608 B**, **110,592 FLOPs/24 frames**, plus frame generation and candidate heads. Cap added scratch **1 MiB**. Physical round-byte ceilings **12 / 14 / 6 GB** respectively. Secondary targets **C8 ≥900 / C4 ≥205** aggregate tok/s.

**26-minute kill.** From resident real draft traces, run oracle CTC-prefix DP against 4,096 unseen target positions per domain. Combine oracle commits with **timed actual-width verifier rounds**. Kill if oracle misses any of the three 1x bars. Pass fitted head only above **606.8 / 91 / 226**, with zero greedy SHA changes and secondary throughput above controls. Include all eight extra frame costs.

### W14-D02 · Distill a drafter into a clocked Boolean circuit

**Hook.** Remove the drafter’s vocabulary matrix. Initialize a binary register from the current target tap, then emit an 18-bit native token address at each clock tick using a learned circuit.

**Algorithm.** Initialize \(b_0=\operatorname{sign}(Ph)\in\{0,1\}^{4096}\). Each tick applies eight layers of three-input Boolean gates,
\[
b^{l+1}_j=f_{lj}(b^l_{\pi_1(j)},b^l_{\pi_2(j)},b^l_{\pi_3(j)}).
\]
Constrain each group of 32 wires to a shared truth table and register-friendly permutations. Compile to wordwise `lop3` plus shifts/shuffles. Read 18 designated wires, stop on invalid vocabulary address, feed emitted bits into the next tick. Train against canonical continuation IDs with first-mismatch-weighted bit loss. Verify the resulting chain conventionally.

**1x gain and budget.** Design points **618.6 Max-Q** at \(6/9.7\) ms, **93.8 Spark prose** at \(6/64\) ms, **233.3 Spark code** at \(7/30\) ms. For a 2,048-wide tap, FP8 \(P\) costs **8 MiB**, **16.78 MFLOP/round**. Sixteen ticks cost **16,384 wordwise LUT instructions** before shuffles, with **512 B** logical state. Cap circuit tables and working storage **256 KiB**. Same round-byte ceilings as D01. Secondary targets **C8 ≥900 / C4 ≥205**.

**28-minute kill.** Start with 4,096 held-out target taps and a prepared pilot circuit. Measure free-running native-token prefix length. Teacher-forced bit accuracy earns no credit. Kill if measured commits divided by **verifier-only** time already misses a bar. Pass only on full-round **>606.8 / >91 / >226**, exact greedy output, and measured circuit latency **≤0.5 / 1.5 ms**. Invalid token IDs count as immediate failures.

## 5. Two official-FP8 cold-prefill moonshots

Both keep official tensor bytes and `C=64` WY. Decode control is **331.63 / 70.66**. Test uncached 16K and 131K independently. For affected wall fraction \(f\) and measured local acceleration \(r\), use \(S=[1-f+f/r]^{-1}\), including preparation. At 131K, Max-Q requires eliminating **60.41% of the entire baseline wall time**. Spark requires **39.93%**.

### W14-P01 · Let one block multiplication contribute to two independent GEMMs

**Hook.** Pair independent expert products using trilinear aggregation. A tensor-core product can contribute to both destinations if cheap correction terms remove the cross-products.

**Algorithm.** Partition two compatible GEMMs into \(n\times n\) square block grids. Desired results are \(C_{ik}=\sum_j a_{ij}b_{jk}\) and \(D_{ji}=\sum_k u_{jk}v_{ki}\). Compute
\[
P_{ijk}=(a_{ij}+u_{jk})(b_{jk}+v_{ki}),\qquad H_{jk}=u_{jk}b_{jk}.
\]
Recover \(C_{ik}\) by summing \(P\) over \(j\), subtracting \(\sum_j H_{jk}\) and \((\sum_j a_{ij}+\sum_j u_{jk})v_{ki}\). Recover \(D_{ji}\) by summing over \(k\), subtracting \(\sum_k H_{jk}\) and \(a_{ij}(\sum_k b_{jk}+\sum_k v_{ki})\). Matrix-block multiplication order is preserved. Stream both destinations. Charge wider operands wherever FP8 cannot represent pre-adds exactly.

**1x gain and budget.** Decode control above. At \(n=8\), **704 block products versus 1,024**, arithmetic ratio **1.455×** before additions. For \(16\times16\) blocks this is **5.77M versus 8.39M multiply-add FLOPs** per pair of grids. One FP32 grid output is **64 KiB**. Cap added workspace **256 KiB/pair**, prohibit spilling cubic \(P\). To reach both end-to-end bars at \(f=0.85\), actual paired kernels need **3.60×**, yielding **31,579 / 10,642 tok/s** at 131K. Thus Max-Q also needs **2.48× better effective execution** beyond product-count savings. That is the decisive bet.

**24-minute kill.** Pair actual equal-shape routed and dense work from cold traces. Time native pair, ordinary repacked pair, and aggregate pair including precision widening, scales and corrections. Kill if profile-weighted projection misses **30,800 / 6,840** at either length, or native saved-state/continuation checks fail. Arithmetic identity over reals cannot establish FP8 execution parity.

### W14-P02 · Treat tensor permutations as debts the whole prompt graph can cancel

**Hook.** A producer may scatter rows only for a later consumer to gather them back. Give every graph edge an explicit coordinate system and let a compiler cancel inverse permutations across several operators before any data moves.

**Algorithm.** Represent tensor edge \(e\) by physical storage and bijection \(P_e\). Pointwise maps commute with row permutations. A linear map admits \(WX=P_o^{-1}(P_oWP_i^{-1})(P_iX)\) for compatible axes. Router top-8 creates an expanded occurrence domain carrying stable IDs `(token, expert, slot)`. Canonical mixture accumulation, causal order, scale blocks and GDN state each impose hard ordering constraints. Choose edge layouts from a finite legal set by minimizing measured kernel service time plus conversion traffic. Prepack immutable weight-axis permutations once. Emit a conversion only where adjacent choices cannot cancel.

**1x gain and budget.** Decode control above. One avoided read/write of a BF16 `4096×8×2048` expanded activation saves **256 MiB**. Occurrence map costs **128 KiB** at four bytes/edge. Added model FLOPs **zero**. Cap extra resident prompt workspace **64 MiB** and charge any persistent duplicate weight layouts. At measured \(f=0.78,r=5\), 131K projects to **32,428 / 10,928 tok/s**. Count \(f\) only where the new layout actually changes timed service, including GEMM utilization.

**21-minute kill.** First run a zero-conversion-time oracle on one real cold trace. Include fastest *measured legal* kernel for each alternative layout. If even that optimistic trace misses either bar, stop. Otherwise compile one attention-to-MoE-to-GDN segment. Pass only with **identical routed IDs, accumulation order, saved states and token SHA**, and measured profile-weighted **>30,800 / >6,840** at both lengths. This test can kill the proposal before a whole-graph compiler exists.

## 6. Two extreme-context and lossless-KV moonshots

### W14-L01 · Store native KV exceptions as contours on a bit plane

**Hook.** Isolated wrong KV bytes are expensive to repair. A connected patch of wrong bits can cost roughly its perimeter. Test that geometry directly on the native-versus-`sealkv3` residual before spending the last 46 MiB.

**Codec.** Freeze `mask=1 + sealkv3`. For a preselected head/page class, reconstruct its base page in native byte format and form bit-exact XOR residual. Arrange each residual bit plane as a `64 tokens × 64 channels` image. Encode occupied cells by their closed grid boundaries, deterministic orientation and vertex tie rule. Decoder fills by parity, then XORs original bytes back. Choose minimum actual size among contour stream, raw residual, and base-only mode. Any page declared lossless must use one of the first two. Choose protected class on separate calibration prompts.

**1x gain and budget.** Target **≥287.55 tok/s** on Max-Q, **≥0.99× matched Spark EXL3**, Hard-20 **≥19/20**. At worst supplied peak **23.955 GiB**, headroom is **46.08 MiB**. Cap *all* repair data, directories and scratch at **40 MiB**. A closed contour of \(p\) steps costs \(2p\) direction bits plus start, length and framing. A `16×16` rectangle has \(p=64\), **16 direction bytes** before framing. Isolated points can lose badly. Added model FLOPs **zero**. Charge unpack, parity fill and native KV fetches.

**26-minute kill.** Replay real cache pages at C4@262K. Require zero byte mismatches on every protected page, measured peak **≤24.000 GiB**, and **≤1%** 1x slowdown. Blind continuation replay must repair a v1 failure with **zero new failures**. Full frozen Hard-20 **≥19/20** and 255K needle pass required for promotion. Kill early if the 40 MiB cap cannot cover the chosen class.

### W14-L02 · Retrieve two needles when the query contains neither identifier

**Hook.** Ask for the two records whose 128-bit IDs XOR to a query value. Neither ID appears in the question. Every record is individually plausible. An exact complement lookup recovers the pair without materializing eight million tokens of KV.

**Algorithm.** Parse records from an 8,388,608-token tape. Store `(128-bit ID, token offset)` in an exact sorted index. For query \(q\), each record \(i\) requests \(x_i\oplus q\). Binary-search index, verify full key, emit only \(i<j\). Handle duplicate-key ranges and \(q=0\) explicitly. Return two original payload spans plus offsets to one native answer stream. Multiple pairs produce an ambiguity result. This gives **exact external recall for that query language**. Native positional limit remains 1,048,576. [Checkpoint config](./configs/qwen4_35b_a3b_fp8_config.json)

**1x gain and budget.** Target **≥0.99× matched short-context decode** after retrieval. At one record per 16 tokens, \(M=524,288\). Token tape **32 MiB**, packed 20-byte index **10 MiB**, query/output scratch cap **8 MiB**. Total **≤50 MiB** outside model and bounded answer KV. Query costs \(M\) 128-bit XORs and at most \(20M\) key comparisons for distinct IDs. Worst-case duplicate enumeration is output-sensitive. Cap returned witnesses at two once ambiguity is proved. Added model FLOPs are ordinary prefill on the two retrieved spans.

**23-minute kill.** Build index cold on each GPU, time ingestion separately. Run 256 unseen queries spanning unique pairs, absent pairs, duplicate IDs, zero XOR and adjoining payload boundaries. Pass at **256/256 exact witness or ambiguity results**, **p95 query ≤100 / 300 ms**, **≤50 MiB** measured auxiliary memory, and byte-identical payloads. Count model answer errors separately from index errors.