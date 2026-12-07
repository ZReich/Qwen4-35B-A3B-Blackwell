# Wave 15

**1x single-stream controls at C1@1024** — Max-Q official FP8 **337.23 tok/s** at **298.62 W**. Spark EXL3-v1 **102.45 tok/s**, official FP8 **81.37 tok/s**. Reaching 606 and 226 requires **1.797×** and **2.206×** against the first two controls. Cold official-FP8 PF16K needs **2.292×** on Max-Q and **1.539×** on Spark. Those ratios set the kill bars.

Fourteen untested proposals. Novelty screen covered supplied exclusions, local Wave 1–14 dossiers, and mechanism searches across local research notes. Novelty claim is bounded to those records. Every speed below is a conditional design point or experiment threshold. No new silicon measurements.

**Budget shared by every idea.** Paired numbers use Max-Q / Spark order. Max-Q board cap **300.00 W**. Spark experiment budget **140 W SoC**, with wall power recorded separately. Peak bandwidth **1,792 / 273 GB/s**. Count physical DRAM bytes, setup, fallbacks, and committed output. Timers assume resident controls and prepared pilot code. A timeout fails the pilot. [NVIDIA Spark hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

## 1. Four universal wildcards

All four require one ordinary generation stream and a host checker. No architecture taps, speculative branches, extra expert unions, or second model. Raw 1x design point **337.23 / 102.45 tok/s** on the supplied controls. Gain metric is **correctly solved tasks per wall-second**, including generation, checking, and abstentions.

### W15-U01 · Recover a circuit from measurements made at its terminals

**Hook.** Give the model pairwise resistance measurements with component labels buried in prose. Ask it to recover every conductance, or exhibit why the readings cannot describe the claimed network.

**Algorithm.** For a connected passive resistor network with **every vertex observed**, parse resistance matrix \(R\). Set \(J=I-\mathbf1\mathbf1^\top/n\), \(B=-JRJ/2\), \(L=B^+\). Compute the pseudoinverse exactly on \(\mathbf1^\perp\) using rational elimination. Require symmetric \(L\), rank \(n-1\), zero row sums, and nonpositive off-diagonals. Reconstruct each resistance as \(B_{ii}+B_{jj}-2B_{ij}\). Report edge conductance \(-L_{ij}\). With hidden vertices, label the answer *terminal-equivalent network* and withhold internal topology.

**1x gain and budget.** Target **2.0× correct reconstructions/s**. At \(n=24\), 576 rational inputs, 128 generated tokens, **4 MiB host scratch**, cap **2M rational operations**. Added GPU FLOPs and VRAM **0**. Score semantic label extraction as part of the task.

**20-minute kill.** Forty-eight unseen networks, including eight hidden-node cases and eight inconsistent matrices. Pass at **≥44/48**, zero false internal-uniqueness claims, and **≥2.0× correct/s** against direct generation.

### W15-U02 · Compute how long a fault can remain indistinguishable from healthy operation

**Hook.** Replace “the alarm should eventually fire” with an exact worst-case detection delay. If no finite delay exists, return two histories that can look identical forever.

**Algorithm.** Model extracts a finite synchronous machine with state, persistent fault flag, and one observation per tick. Build a paired graph of reachable faulty/healthy states consistent with the same observed prefix. Extend a pair only through transitions emitting the same next observation. A reachable post-fault cycle gives an indefinitely ambiguous observation sequence. Otherwise longest path in the post-fault DAG gives maximum ambiguous ticks under a fixed convention counting the fault tick. Preserve predecessors for the witness. Include blank observations explicitly.

**1x gain and budget.** Target **2.5× correct diagnoses/s**. At 64 states per side and outdegree four, **4,096 pairs**, at most **65,536 candidate transition pairs**, **1 MiB host scratch**, 160 generated tokens. Added GPU FLOPs and VRAM **0**.

**22-minute kill.** Sixty machines, stratified across immediate, delayed, and impossible detection. Pass at **≥54/60** exact classifications and delays, **100%** replayable cycle witnesses, **≥2.5× correct/s**. Include machines whose ambiguous cycles are unreachable.

### W15-U03 · Generate a machine that manufactures a requested probability

**Hook.** Given a coin of unknown bias \(p\), ask the model to build a device producing a specified bias \(f(p)\). Check the device over a continuum of biases with one polynomial identity.

**Algorithm.** Generate a finite automaton whose transitions consume one coin flip. Let \(Q(p)\) contain transient transitions and \(b(p)\) the one-step probabilities of accepting. From initial state \(s\), acceptance probability is \(e_s^\top(I-Q)^{-1}b\). For requested \(f=a/d\), verify the polynomial identity
\[
d\,e_s^\top\operatorname{adj}(I-Q)b=a\det(I-Q).
\]
Require every reachable transient state to reach absorption for \(0<p<1\). Check endpoints separately if included. Score expected flips using \(e_s^\top(I-Q)^{-1}\mathbf1\). [Mossel and Peres](https://arxiv.org/abs/math/0304143)

**1x gain and budget.** Target **1.75× correct factories/s**. Eight transient states, 16 transitions, 192 generated tokens, **4 MiB host scratch**, **1M polynomial coefficient operations** cap. Added GPU FLOPs and VRAM **0**.

**24-minute kill.** Forty planted realizable functions. Distractors match requested bias at \(p=1/2\) and fail elsewhere. Pass at **≥32/40** certified constructions, zero accepted distractors, **≥1.75× correct/s**.

### W15-U04 · Count every document compatible with shuffled fragments

**Hook.** A plausible reconstruction can hide thousands of alternatives. Ask the model to interpret overlaps, then compute exactly how many distinct source strings the evidence permits.

**Algorithm.** For equal-length fragments with multiplicity, build directed de Bruijn multigraph from prefix to suffix. Restrict pilot to open trails with distinct fixed endpoints \(s,t\). Validate degrees and connectivity. Let \(\tau_t\) count directed spanning trees oriented toward \(t\), obtained from a directed Laplacian minor. Distinct assemblies number
\[
N=\frac{\tau_t\prod_v(d^+(v)-1+\mathbf1_{v=t})!}{\prod_{u,v}m_{uv}!}.
\]
Use fragment length ≥2, so an edge’s endpoints identify its spelling. The denominator removes permutations of identical copies. Return one Euler trail and the count.

**1x gain and budget.** Target **2.0× correct assemblies-and-counts/s**. Up to 64 vertices, 256 fragments, 128 generated tokens, **8 MiB host scratch**, **2M big-integer operations** cap. Added GPU FLOPs and VRAM **0**.

**20-minute kill.** Forty-eight unseen bags, including repeated fragments, disconnected decoys, and unique assemblies. Exhaustively enumerate small cases independently. Pass at **≥44/48** exact counts and valid witnesses, zero false uniqueness claims, **≥2.0× correct/s**.

## 2. Two quantization and ultra-small sizing moonshots

**Sizing denominator.** Local config gives \(40\cdot256\cdot3\cdot2048\cdot512=32{,}212{,}254{,}720\) routed weights. **One routed bpw costs exactly 3.75 GiB.** Protect dense/GDN/attention/indexer/router/shared/PLE/head paths. Budget **6.25 GiB** for all other resident allocations at C1@1024, including drafter, KV, scales outside the packet, allocator slack, and scratch. Host-mapped PLE bytes and Spark physical residency get separate ledgers. An 8 GiB result requires measured residency at that size. [Local v1 manifest](./configs/quant_exl3_3090_v1.json)

**Quality graduation for both.** Matched full-vocabulary KL **<0.0151**, top-1 **>98.15%**, eval-108 KL **<0.0374**, AIME **≥51/60**, GPQA-D **≥157/198**. Those counts clear 98% of the supplied FP8 scores separately. Compare against v1, local nominal **2.2833-bpw** v2, and GSQ-RCO using the same teacher, tokenizer, prompts, and residency accounting. Require lower KL than the matched GSQ-RCO run before claiming a win. A layer pilot can kill a codec, never certify these scores. [Local v2 manifest](./configs/quant_exl3_3090_v2.json) · [GSQ](https://arxiv.org/abs/2604.18556) · [Exact-budget compression](https://arxiv.org/abs/2605.00649)

### W15-Q01 · Store an expert’s magnitude field as eight competing distance fronts

**Hook.** Keep every weight sign. Let eight sites compete to explain the magnitudes of 256 weights, so changing one stored site can repair a whole region of a tile.

**Algorithm.** Map a \(16\times16\) tile to fixed coordinates. Store 256 signs, eight 8-bit site addresses \(p_j\), eight 4-bit heights \(h_j\), one FP16 scale \(s\). Decode
\[
\hat W_i=s\,\operatorname{sgn}_i\,a_{\operatorname{clip}_{0,15}(\min_j[h_j+\|i-p_j\|_1])},
\]
with 16 learned levels \(a\) per projection. Fit site swaps and heights against routed activation error, preserving shared gate/up input order. Precompute the 16 possible one-dimensional distances in registers or shared memory. A shuffled-coordinate control tests whether actual spatial structure buys anything.

**1x gain and budget.** **324.88 / 123.39 tok/s** design point. Packet **368 bits = 1.4375 bpw**. Routed body **5.390625 GiB**, C1 budget **11.641 GiB** plus tiny projection tables. An 8 GiB fit leaves **2.609 GiB** for everything else. Decode costs eight candidate evaluations/weight, one scale multiply, ordinary GEMV. Speed model \(S=S_0/[1-f+f(1.4375/2.633)+0.08]\), \(f=0.40/0.55\), using measured **291.87 / 102.45** EXL3 controls. The Max-Q number uses pre-V65K v1.

**26-minute kill.** Fit 64 routed tiles in each projection from early, middle, and late layers. Replay held-out native routes. Pass only if weighted output MSE beats v1 by **≥5%**, beats shuffled coordinates by **≥10%**, and measured unpack overhead fits **8% of baseline token time**. Kill immediately if the eight-site decoder loses to reading v1 bytes on either chip.

### W15-Q02 · Store eight answers to geometric questions about four weights

**Hook.** Spend each byte on eight learned cuts through four-dimensional weight space. The decoder reads one vector centroid. A cut can protect a diagonal direction that independent scalar levels cannot express.

**Algorithm.** For normalized four-vector \(w\), encode \(c_j=\mathbf1[a_j^\top w\ge b_j]\), \(j=0,\ldots,7\). For each occupied cell, fit a four-weight centroid minimizing held-out routed projection error on training activations. Alternate plane perturbation and centroid refit on the calibration split. Decode byte \(c\) with a **256×4 FP16** table. Train separate arrangements for gate, up, and down in each layer. Count empty cells as wasted capacity. Ablate against an unrestricted byte-indexed four-vector codebook and scalar GSQ at equal bytes.

**1x gain and budget.** **309.40 / 112.48 tok/s** under the preceding bandwidth model with **3%** unpack overhead. One byte per four weights plus one FP16 scale per 256 weights gives **2.0625 bpw**, **7.734375 GiB** routed. All 120 decoder tables cost **240 KiB**. C1 budget **13.985 GiB**. Each quartet needs one cached 8-byte lookup, four scale multiplies, four FMAs. Fit-time cutting planes stay off device during serving.

**27-minute kill.** Two layers, 16 experts/layer, held-out math/code/science activations. Pass if routed output MSE beats v1 by **≥5%**, equal-byte scalar GSQ by **≥5%**, and measured lookup overhead fits **3%**. Kill the geometric constraint if unrestricted VQ gives lower held-out error at equal serving time and bytes.

## 3. Two zero-drift rescues

Both target the supplied `#6699` default-off policy. Flag-off gate is zero differences in tokens, logits, and persistent state. Flag-on exactness below has an explicit scope. [Local policy record](./docs/grok47_tensorfold_policy_update.md)

### W15-Z01 · Transport the intersection of downstream rounding cells

**Hook.** One BF16 activation may feed several consumers that immediately round it at different scales. Send the smallest symbol from which **every consumer can reconstruct its own exact native input**.

**Algorithm.** Freeze native scales, rounding modes, and special-value behavior. For every BF16 pattern \(x\), form tuple \(T(x)=(Q_{s_1}(x),\ldots,Q_{s_m}(x))\). Assign a joint symbol to each distinct tuple. Receiver looks up each consumer’s input directly. For monotone quantizers, merge their ordered transition boundaries to build the table. Preserve exceptional patterns explicitly. Any BF16 residual consumer or unavailable scale forces raw transport. This gives mixed-precision transport a use even at measured **1.000×** mixed-MMA issue parity. Equality of every live consumer input proves downstream identity.

**1x gain and budget.** Target **1.070× / 1.125×** on a placement with measured transport fractions **20% / 35%**. Design point uses ten transmitted bits instead of 16 and **1% / 2%** total overhead. For 4,096 elements, **5,120 B** payload versus **8,192 B** raw, plus scale/header bytes. Two-consumer 1,024-entry decode table **2 KiB**; BF16 encoder table **128 KiB** per cached scale tuple. Zero extra model FLOPs. Charge table rebuilds and actual physical transfers.

**18-minute kill.** Trace real producer fan-outs first. Kill at minute three if eligible traffic cannot supply the required time fraction. Exhaust all **65,536 BF16 patterns** for each admitted scale tuple. Pass at zero consumer-byte mismatches and **≥1.05× / 1.08×** end-to-end speed on the placement, including table churn.

### W15-Z02 · Issue narrow additions only when the entire reduction has an integer witness

**Hook.** A fast accumulator can round differently even when every operand fits. Certify the incoming carry and every possible partial sum before allowing a narrow reduction.

**Algorithm.** Target explicit FP32 round-to-nearest reductions with known product semantics. For a 16-term segment, express incoming carry and exact terms as \(c=k_0 2^e,\ x_i=k_i2^e\). Admit FP16 additions only when scale/range rules hold, all operands are exactly representable, and \(\sum_{i=0}^{16}|k_i|\le2048\). Then every partial integer sum fits FP16 significand capacity exactly. Rescale by the same power of two. Preserve signed-zero behavior or fall back. Reject subnormal/FTZ ambiguities, NaNs, infinities, and opaque MMA internals. Hoist witnesses over tiles sharing exponent metadata.

**1x gain and budget.** With **20%** eligible baseline time, admitted segment cost **0.40×**, and **2%** certificate overhead, design point **1.111×**, or **374.70 / 113.83 tok/s**. One 32-bit witness per 16 terms costs **0.25 B/term** if materialized. Per segment budget **17 exponent inspections, 17 integer magnitude additions, 16 narrow adds**, ≤**64 KiB** scratch. Count rejected segments and witness traffic.

**19-minute kill.** Profile two real reductions. Kill if even a zero-cost witness cannot save **5%** end-to-end. Exercise cancellation, exponent boundaries, signed zero, overflow, and long carry chains. Pass at **zero mismatches over 1M segments**, **≥1.05×** end-to-end on both chips, and flag-off parity.

## 4. Two decode speed moonshots

Both use one verified chain per request. Only the longest target-matching prefix commits. Charge target verification, canonical mismatch token, rollback, and GDN/KV restoration. For seeded sampling, address target RNG by committed position and reproduce native token selection. Compare greedy and sampled runs to the corresponding scalar oracle. Compute observed throughput as \(\sum A_i/\sum t_i\), where \(A_i\) counts committed tokens. The supplied 3090 suffix results motivate the workload split. They supply no Blackwell speed multiplier.

### W15-D01 · Draft a merge result that appears in neither parent

**Hook.** Agentic edits often combine two independent changes. A suffix copier can see both parents and still miss the answer. A three-way merge can propose the exact combined text before any model has written it.

**Algorithm.** Keep common ancestor \(O\) and descendants \(L,R\). Compute edit intervals in ancestor coordinates. Compose disjoint edits in source order, coalesce identical overlapping edits, and stop at the first unresolved overlap. Retokenize across splice boundaries using the target tokenizer, checking the committed prefix. Offer up to 16 resulting tokens as one chain. On uncovered spans use M4C DFlash2. Count separately tokens crossing a splice whose full continuation occurs in neither parent.

**1x gain and budget.** **750 / 240 tok/s** at mean **12 commits per 16 / 50 ms** across *all* rounds. C4 design point **1,250 / 400 aggregate tok/s** at 40 commits per 32 / 100 ms. Cap host merge state **16 MiB/request**, GPU proposal **64 B**, incremental GPU scratch **1 MiB** beyond native verifier. At 3B active multiply-add weights/row, 16 rows budget **96 GFLOP** before attention/drafter. Physical DRAM caps **8 / 5 GiB per round**, including expert union. Host merge and tokenization budget **0.4 ms/round**.

**26-minute kill.** Forty held-out merge/edit tasks, twenty fresh-prose controls, pinned A-B-B-A, C1 first, C4 second. Pass at **≥606 / >226 tok/s** on edits, **≥15%** of committed edit tokens crossing genuinely novel splices, **≤2%** prose regression, zero token/state mismatches. Kill if plain suffix+DFlash2 matches throughput within **3%**.

### W15-D02 · Let the type checker draft code from the hole backward

**Hook.** In typed repository edits, a required return type and local bindings can determine a long expression that never appeared in the repository. Generate that expression backward from its type and let the target model decide how much to keep.

**Algorithm.** At a typed hole with environment \(\Gamma\) and goal \(\tau\), enumerate constructors or functions \(f:\sigma_1\times\cdots\times\sigma_k\to\tau\); recursively inhabit their premises. Memoize by normalized environment, goal, and depth. Reject failed unifications and unsatisfied refinements. Rank complete terms by AST size and local API usage. Format the best term with repository settings and propose up to 24 tokens. Ambiguity, timeout, or tokenizer-boundary failure selects native DFlash2. Type correctness licenses a proposal only. [Type-directed synthesis precedent](https://dspace.mit.edu/entities/publication/c3dcde41-ff5d-442d-b1c1-4f269c8896ef)

**1x gain and budget.** **1,032 / 250 tok/s** at 16 commits per **15.5 / 64 ms** over all rounds. C4 target **1,600 / 500 aggregate** at 48 commits per 30 / 96 ms. Cap search **4,096 expansions**, **8 MiB host/request**, **0.75 ms/round**. GPU proposal **96 B**, extra scratch **1 MiB**. A 24-row verification budgets **144 GFLOP** before attention/drafter and **9 / 6 GiB** physical DRAM. Include untaken proposals in flow accounting.

**28-minute kill.** Forty unseen typed edits, half requiring an expression absent from source. Include ambiguous overloads, ill-typed partial files, and whitespace-sensitive output. Pass at **≥606 / >226 tok/s**, **≥10% more committed tokens/s** than suffix+formatter+DFlash2, zero scalar-oracle mismatches, and **≤2%** regression on untyped controls. Report C4 aggregate and slowest stream.

## 5. Two cold-prefill moonshots

Both retain official FP8 source weights and **C=64 Chunk-WY GDN**. Both introduce opt-in prefill arithmetic. Report long-context quality separately from flag-off bit identity. Decode-only C1@1024 controls use official FP8 on both chips. Cold PF timing includes dispatch, transforms, and state materialization.

### W15-P01 · Sample two experts while conserving a router-weighted physical quantity

**Hook.** Top-two routing discards the other six experts systematically. Replace eight calls with a randomized two-expert quadrature that preserves one measured feature on every draw and preserves all eight contributions in expectation at that layer.

**Algorithm.** Normalize the eight gate weights to \(g\), retaining original total mass. Give each expert a cheap calibrated scalar \(a_e\) predicting its output along one fixed residual direction. On positive support choose nonzero \(v\) satisfying \(\mathbf1^\top v=a^\top v=0\). Move to the two nonnegative endpoints \(g+t_+v,\ g-t_-v\), choosing the positive endpoint with probability \(t_-/(t_++t_-)\). Repeat until ≤2 coefficients remain. Then \(\mathbb E[\tilde g\mid x]=g\), \(a^\top\tilde g=a^\top g\), and the local MoE mixture is unbiased conditional on its input. Subsequent nonlinear layers can accumulate error. Seed by layer and absolute prompt position.

**1x gain and budget.** Decode target **337.23 / 81.37 tok/s**. Cold PF16K **32,300 / 7,000 tok/s** if routed work occupies **80% / 50%** of baseline time and sampling plus two-expert evaluation costs **0.27×** that component. Routed MLP arithmetic falls from **2.013 to 0.503 GFLOP/token** across 40 layers. Eight FP16 feature constants per active route, ≤6 elimination steps, **≤2 MiB** tile scratch. Distinct experts across a full prompt can still cover the entire bank. Credit **zero automatic weight-byte reduction**.

**25-minute kill.** First profile routed fraction and realized grouped-GEMM efficiency. Kill immediately if measured Amdahl ceiling misses either target. Compare balanced sampling, ordinary unbiased sampling, and top-two on four cold 16K prompts. Pass at **≥30,800 / >6,840 tok/s**, full-vocabulary KL increment **≤0.003**, and **8/8** planted retrieval probes. Repeat three seeds to expose variance.

### W15-P02 · Differentiate each FP8 matrix along two trees, then multiply only its changes

**Hook.** A dense matrix can have a sparse table of *mixed differences* even when no two rows or columns match. Learn two trees that expose this structure and charge the prefix sums needed to reconstruct every output.

**Algorithm.** Let \(D_r,D_c\) subtract each node’s parent along row and column forests, with roots referenced to zero. Form \(S=D_rWD_c^\top\). Then
\[
WX=D_r^{-1}S(D_c^{-\top}X).
\]
The right transform is a subtree sum, the left transform a root-to-node prefix sum. Alternate row and column tree fitting to minimize measured sparse-multiply-plus-scan time. Keep exact nonzeros first. In a separate lossy arm, prune small mixed differences against routed activations. Store exact differences at adequate precision. Algebraic reconstruction alone does not establish FP8-kernel rounding parity.

**1x gain and budget.** Decode target **337.23 / 81.37 tok/s**. Cold PF16K **31,249 / 7,169 tok/s** if transformed projections occupy **75% / 50%** of baseline and measured replacement cost is **0.24×**. For \(W\in\mathbb R^{512\times2048}\), 64 prompt rows and **5%** surviving entries, sparse multiply costs **6.71 MFLOP**, transforms ≤**0.164M adds**, versus **134.22 MFLOP** dense. At four bytes/value-plus-index, body ≈**205 KiB** plus pointers versus **1 MiB** FP8. Two FP32 activation buffers **640 KiB**. Budget temporary offline pack separately.

**24-minute kill.** Fit forests on 24 actual gate/up/down matrices. Include shuffled-axis controls. Kill if median survivor density at matched error exceeds **5%**, or real gather+scan exceeds **24%** of native projection time. Promote only if measured whole-profile projection clears **30,800 / 6,840**, four-layer replay adds **≤0.002 KL**, and a cold end-to-end run confirms the projection before any speed claim.

## 6. Two extreme-context and lossless-KV moonshots

### W15-L01 · Pay for an exact attention layer with the ordering redundancy of four-bit pages

**Hook.** The 18/20 cache has already paid four bits for every surviving symbol, including pages where most symbols repeat. Recover those wasted bits losslessly and spend them on one additional layer of native KV.

**Algorithm.** Begin with `mask=1 + sealkv3`. For each 256-nibble group, store either its 128 raw bytes or a histogram and its exact rank among strings with that histogram. Rank payload length is
\[
\left\lceil\log_2\frac{256!}{\prod_{j=0}^{15}n_j!}\right\rceil.
\]
Encode the first 15 counts in nine bits each, infer the last. Include mode, offsets, scales, padding, and decoder scratch before choosing packed mode. Unrank on selected-page fetch. Choose one extra native layer using disjoint calibration prompts, then freeze it before Hard-20. Retained compressed pages reconstruct every original nibble. The promoted layer stores original native bytes at prefill.

**1x gain and budget.** Short C1 target **≥98% of matched mask-control speed** on each chip. Target **19/20** at C4×262,144 within **24.00 GiB**. With two KV heads, head dimension 256 and K+V, promoting one wholly four-bit layer to eight bits costs **0.500 GiB** across four streams, before scale differences. Nine wholly four-bit layers would contain **4.5 GiB** of payload, requiring **11.12%** net recovery. Recalculate from actual eligible mask bytes at minute one. Budget **8 MiB GPU scratch**, ≤256 symbol decodes/group, **zero added attention FLOPs**.

**27-minute kill.** Pack captured native pages from four unrelated streams. Kill if net savings miss measured promotion cost plus scratch by even one byte. Require byte-identical round trip, then **≥19/20**, no loss of a previously correct pinned needle, **≤24.00 GiB** measured peak, and **≤2%** C1 regression. A histogram-only entropy estimate cannot pass.

### W15-L02 · Recover an 8M-token needle even when its address is split across corrupted records

**Hook.** No passage contains the needle’s address. Several distant records each contain an evaluation of a polynomial. Some lie. Recover the address algebraically, then return the exact source span.

**Algorithm.** Store original token tape and extract tagged records \((x_i,y_i)\) over prime field \(p=2^{31}-1\), with distinct \(x_i\). For degree \(k-1\) and up to \(e\) corruptions, solve Berlekamp–Welch equations \(Q(x_i)=y_iE(x_i)\), with \(E\) monic of degree \(e\), \(\deg Q<k+e\), and \(n\ge k+2e\). Require exact division \(P=Q/E\), \(\deg P<k\), and ≥\(n-e\) matching shares. Interpret \(P(0)\) as a bounded token offset. Return the original span and its position. This gives exact recall for the declared record grammar. Arbitrary semantic questions still require a different retrieval path.

**1x gain and budget.** Answer-generation target **337.23 / 102.45 tok/s** after retrieval. At **8,388,608 tokens**, source tape **32 MiB**. For 65,536 sixteen-byte share records, index payload **1 MiB** plus a bounded **1 MiB** directory. Use **≤8 MiB GPU scratch** and feed at most 512 evidence tokens to the model. For \(k=8,e=4,n=16\), one solve costs under **10,000 modular operations**. Single query reads ≤**256 B** of shares plus the requested span and directory lookups. Measure ingestion separately. No 8M native KV allocation.

**21-minute kill.** Build the index cold from 8M tokens. Place records at opposite ends of the tape, include attractive false passages, and corrupt zero through four shares. Pass at **64/64 byte-exact spans**, **≤10 ms p99** indexed lookup on both chips, **≤42 MiB** combined incremental tape/index/GPU storage, and **zero fabricated spans** on explicitly underdetermined cases. Score final generated quotations separately so model copying errors remain visible.