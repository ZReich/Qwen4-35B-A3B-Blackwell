## 1. Universal wildcard moonshots

**FN-0 correction that changes the experiments.** `qmmf_kernel` accounts for **46.21% of C1 decode**. Routed FP8 experts consume **20.38%**, unfused HC approximately **10.55%**. `fn_gdn_fused` consumes **32.61% of PF32k prefill**. Its 32-CTA launch belongs in the prefill experiment. Even eliminating that kernel gives at most **18,680 tok/s** from 12,588. The power receipt records a **303.33 W transient** under a 300 W configured cap. [Kernel profile](./results/fn0_sm120_kprof.md) · [Baseline receipt](./results/fn0_sm120_baseline.md)

**Reading the budgets.** All gains below are hypotheses. No Wave 7 GPU results are claimed. Each 30-minute test starts with its prototype and fixtures loaded. Use pinned inputs, paired A-B-B-A timing, graph-on end-to-end throughput, and separate profiler runs. Every test inherits **≤300.00 W measured board peak on `sm_120`** and a **140 W GB10 SoC design budget**. Record Spark SoC or wall energy with meter scope stated. One target trajectory per request, eight routed experts per MoE token. C4 means four independent requests. Keep every listed Tier-0 tensor at reference precision and GDN state F32 unless explicitly testing approved BFP15. Mechanisms were screened against the supplied exclusions and available wave notes. Novelty claims are relative to that inventory. [NVIDIA GB10 specification](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

### W7-U01 · Generate neighborhood constraints instead of guessing an ordering

**Hook.** A model can recognize which items must stay together even when it cannot construct a valid order. Let it describe neighborhoods once. Recover every compatible ordering from those descriptions.

**Algorithm.** Model emits subsets \(S_j\) of named items plus source spans. Apply consecutive-ones reductions to a PQ-tree. Each surviving frontier is a permutation making every \(S_j\) contiguous. Return one frontier and validate every original requirement. On infeasibility, deletion-minimize the conflicting subsets and give the same trajectory one repair turn. Useful for assembly orders, column layouts and grouped migrations.

**Gain and budget.** Target **+15 percentage points** exact solutions at equal generated tokens. At 128 items, 256 constraints and 4,096 memberships, budget **256 KiB host**, **0 extra GPU FLOPs or VRAM** on either chip. Cap generation at 192 tokens per arm including repair. Per-task GPU energy ceiling equals the matched baseline.

**30-minute kill.** Forty hidden instances, half infeasible, plus randomly renamed copies. PASS at **≥6 additional exact outcomes**, zero invalid accepted orders, and ≤1.05× baseline joules/task on each chip. Score source-clause extraction and final validity separately.

### W7-U02 · Answer probability questions with two witness worlds

**Hook.** When a prompt gives marginals but leaves dependence unspecified, a plausible point estimate can be wrong. Make the model produce the least and greatest possible answers, each backed by a concrete joint distribution.

**Algorithm.** One generation translates claims into rational constraints \(Ap=b,\ p\ge0,\ \mathbf1^\top p=1\) on Boolean worlds. Solve \(\min c^\top p\) and \(\max c^\top p\). Return both sparse primal witnesses and check dual bounds by rational arithmetic. Applies to reliability, observational studies and uncertain program behavior. No model sampling over worlds.

**Gain and budget.** Target **+20 points** on sharp-bound and identifiability questions. Ten variables give 1,024 worlds. A 64-by-1,024 FP64 constraint matrix costs **512 KiB**. Cap solver workspace at **16 MiB host**, generation at 192 tokens, extra GPU work at **0 FLOPs / 0 bytes** on both chips. Target ≤1.05× control joules/task including solver.

**30-minute kill.** Forty unseen prompts with known sharp bounds, including infeasible and uniquely determined cases. PASS at **≥34/40**, **≥8 paired wins net**, and exact certificate checks on every claimed bound. A correct solve of a mistranslated prompt counts as failure.

### W7-U03 · Make the model exhibit the motion it says is possible

**Hook.** A linkage can look movable at a singular pose while every finite movement violates a constraint. Ask for a proposed motion, then test whether the mechanism can even start to follow it.

**Algorithm.** Model emits joints, bars, anchors and candidate velocity \(v\). For each fixed-length bar \(ij\), impose \(p_{ij}\cdot v_{ij}=0\). Then solve \(p_{ij}\cdot a_{ij}=-\|v_{ij}\|^2\) for accelerations. A left-null vector separating the right-hand side from the rigidity matrix image certifies second-order obstruction. A surviving velocity gets only a second-order feasibility claim. Verify finite-motion answers separately against generated ground truth.

**Gain and budget.** Target **+20 points** on singular-linkage reasoning. With 64 planar joints and 192 bars, two dense 192-by-128 FP64 arrays cost **384 KiB**. Host factorization budget **20 MFLOP**, workspace **2 MiB**. Both GPUs run one ≤192-token formulation, **zero added GPU FLOPs**. Target ≤1.05× baseline joules/problem.

**30-minute kill.** Thirty held-out mechanisms, half with first-order flexes blocked at second order. Random rigid transforms and joint renamings. PASS at **≥25/30**, ≥6 net wins and **zero** finite-motion claims justified solely by a null vector.

### W7-U04 · Test what each participant could actually know

**Hook.** A single model usually sees the whole story. That makes it easy to give a participant information they never received. Compile the story into separate observation histories before answering a knowledge question.

**Algorithm.** Model emits worlds \(w\), observations \(o_i(w,t)\), public announcements and proposition masks. Partition worlds by each participant’s observation history. Evaluate \(K_iP\) by testing whether the entire equivalence class lies in \(P\). Evaluate common knowledge by connected components of the union of the named participants’ equivalence relations. Return two locally indistinguishable worlds for a failed knowledge claim.

**Gain and budget.** Target **+20 points** on asymmetric-information protocols and nested-belief questions. At 4,096 worlds, eight agents, `uint16` class IDs cost **64 KiB**. Union-find, propositions and histories get **2 MiB host**. Both chips use one ≤256-token model trace, **0 extra GPU FLOPs / VRAM**, ≤1.05× baseline joules/task.

**30-minute kill.** Forty hidden cases, including paired stories differing by one private observation. PASS at **≥34/40**, ≥8 net wins and valid indistinguishability witnesses for every negative verdict. Grade the model’s observation map against the fixture.

## 2. Ultra-small quant sizing

The routed matrices contain exactly \(40·256·3·2048·512=32{,}212{,}254{,}720\) weights. Qwen separately lists **35B backbone, 20B n-gram embedding and 2B MTP**. At nominal 35B, **1.50 whole-backbone bpw = 6.112 GiB** and **2.20 bpw = 8.964 GiB**. Charge embeddings, head, protected controls, shared experts, scales, padding and directories to backbone. Report n-gram bytes even when host-mapped. DFlash2 and optional MTP get separate lines. Both proposals require new FlashNext readers and preserve shared EXL3 `suh` for gate/up. [Qwen architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### W7-Q01 · One sign bit chooses between two seed-generated magnitudes

**Hook.** Give each weight its own positive and negative reconstruction levels while storing one sign bit. A block seed selects which pattern of magnitudes best fits its activations.

**Algorithm.** Per 256 weights store 256 sign bits, one 8-bit seed, one 8-bit scale index. A fixed integer hash of `(seed,lane,polarity)` indexes a 16-entry positive magnitude table. Decode \(w_i=s\,\sigma_i m_{h(\mathrm{seed},i,\sigma_i)}\). Offline, search 256 seeds against captured projection error \(\|(W-\hat W)X\|_F^2\), then refine signs with seed fixed. Fused reader regenerates levels at consumption. This spends seed bits on the **actual reconstruction alphabet** of each lane.

**Gain and budget.** **34 B/256 weights = 1.0625 routed bpw = 3.984375 GiB**. Sub-1.5 whole-backbone requires **≤2.127 GiB for everything else**. An 8 GiB backbone permits **4.016 GiB**. Same codec on nominal 20B n-gram entries adds **2.474 GiB**, subject to its own quality gate. Budget ≤8 integer operations plus one scale multiply/weight, ≤1 MiB tables on either chip. Per 256 fetched weights, ideal bandwidth floors **0.019 ns / 0.125 ns** at the supplied bandwidths, amortized across the device. Target **98.35% same-top-token** versus MQ3A’s 98.15%. Seed search buying enough fidelity is the central risk.

**30-minute kill.** First inventory actual protected bytes. Then fake-quantize 32 stratified experts across four layers and replay 8,192 held-out activations plus n-gram lookups. KILL the sub-1.5 claim immediately above its byte allowance. KILL the codec if projection error exceeds MQ3A on **≥3/4 layers**, or fused reads lose **>10%** to MQ3A on either chip. Full-pack promotion requires measured whole-file size, **>98.15%**, paired 95% lower bound on improvement above zero, `KLD_net ≤0.0253`, and 0/4 flips.

### W7-Q02 · Train scalar levels to fit a fixed-length entropy packet

**Hook.** A 7-level weight alphabet can cost less than two bits if the encoder actively buys cheap symbols. Give every GPU packet a fixed address and force the quantizer to pay its real encoded length.

**Algorithm.** For 256 weights, reserve **56 B** including 8 B for scale, model ID and entropy-decoder state. Fit seven scalar levels and integer symbol frequencies. Minimize \(\|(W-\hat W)X\|^2+\lambda L_{\mathrm{actual}}\), using actual encoded bytes for final acceptance. When a packet overflows 48 payload bytes, replace symbols by lowest extra distortion per saved byte until it fits. Fixed-stride packets permit random access to any expert. Decode into registers or shared memory. Train a separate frequency model for n-gram rows.

**Gain and budget.** **1.75 routed bpw = 6.5625 GiB**. At **2.20 whole-backbone bpw**, all remaining backbone tensors must fit **2.401 GiB**. A 40 B/256 n-gram variant costs **1.25 bpw**, adding **2.910 GiB**. Combined text weights target **≤11.874 GiB** before drafter. Budget ≤12 integer decoder operations/weight, **≤32 KiB shared memory/CTA**, zero persistent decoded copy on either GPU. Target **98.45% same-top-token**. Spark’s narrower memory interface rewards packing only if its decoder sustains the required symbol rate.

**30-minute kill.** Encode 65,536 held-out packets stratified by tensor and expert frequency. PASS screen only with **zero overflow**, ≤5% of packets requiring forced replacements, ≤MQ3A activation-weighted error in each tensor family, and ≥0.95× MQ3A kernel throughput on **both** chips. Full-checkpoint promotion uses Q01’s paired quality gates and byte inventory. Layer replay alone cannot establish 98.45%.

## 3. Zero-drift and anti-intelligence-loss

### W7-Z01 · Move binary exponents across the linear half of SwiGLU

**Hook.** A channel’s up-projection can double while its downstream column halves, preserving the expert function. Use that freedom to move both tensors away from damaging quantization boundaries.

**Algorithm.** For positive diagonal \(D_{jj}=2^{k_j}\), replace \(W_u\) by \(DW_u\) and \(W_d\) by \(W_dD^{-1}\). Since \(D\) commutes with elementwise multiplication by \(\mathrm{SiLU}(W_gx)\), the real-valued function is invariant. Search \(k_j\in\{-2,-1,0,1,2\}\) against the **packed-and-decoded** expert output. Jointly repack affected up/down groups after each accepted change. Restrict to groups where scale sharing makes the choice observable. Keep the gate and controls fixed.

**Gain and budget.** Target **98.40% same-top-token**, `KLD_net ≤0.0230`, on existing MQ3A size. Runtime **0 extra bytes, FLOPs, launches or VRAM** on either GPU. Exponents are absorbed before export. Budget five offline channel trials per sweep. Expected runtime power delta **0 W** within meter repeatability.

**30-minute kill.** Replay 32 experts on disjoint fit/evaluation captures. PASS at **≥10% lower held-out expert-output MSE**, zero nonfinite values, identical packed size, and improvement in ≥24/32 experts. Full-model gate includes Hard-20 ≥19/20 and blind retest of the failed cache problem plus unseen TTL variants. Claim 20/20 only after observing it.

### W7-Z02 · Give sampled verification the plain decoder’s random tape

**Hook.** Make sampled DFlash2 reproduce the plain quantized target token for token, even when a quantized drafter changes its mind.

**Algorithm.** Assign one uniform \(u_t\) to each **committed absolute position** using a counter-based generator. For a proposed linear block, compute target tokens \(y_t=F^{-1}_{p_t}(u_t)\) with the plain sampler’s exact vocabulary order, filtering and arithmetic. Commit matching prefix plus first target mismatch. Later rows are discarded. Induction gives the plain sampled sequence when target logits and sampler are row-equivalent. Use the same uniforms for draft sampling where feasible to raise agreement. Full vocabulary stays available.

**Gain and budget.** Target **zero sampled-token drift**, including across rejection and batch changes. For 16 rows, **128 B** of 64-bit random words. If plain sampling already scans the full distribution, added work is ≤16 token comparisons plus a prefix reduction. Otherwise charge up to **15 extra CDF scans**, roughly **14.2 MiB** of FP32 probability reads at vocab 248,320. Both chips target **≤2% latency and joules/token overhead**. Coupling quality determines achievable acceptance.

**30-minute kill.** Two temperatures, 16 seeds, 256 tokens each, forced rejection at every draft offset, plain versus speculative on both chips. PASS only at **0/8,192 token mismatches per chip**, ≥98% current sampled throughput and ≤1.02× joules/token. First mismatched target logit triggers a row-kernel diagnosis.

## 4. Decode speed

### W7-D01 · Issue ready dense projections and HC reductions in one striped launch

**Hook.** Thousands of short dense calls and HC reductions leave expensive gaps. Pair independent output tiles from the same verified row block, keeping their original arithmetic and weight formats.

**Algorithm.** Capture the actual graph and form static groups of ready dense/HC operations sharing an input or a producer boundary. Emit one descriptor per output stripe `(operation, row range, output range, epilogue)`. Interleave long `qmmf` stripes with short HC stripes in a single grid. Load common input once per participating CTA where shapes permit. Fuse HC normalization and writeback only when the owner CTA has the complete reduction. Split at genuine global dependencies. This applies across **different dense operators** without changing router choices or quantizing controls.

**Gain and budget.** Aggressive screen: remove **55% of `qmmf` time and 60% of HC time**. On supplied C1 shares, \(226.11/(1-.4621·.55-.1055·.60)=331.3\) tok/s, assuming graph-on shares match. No change to compulsory weight bytes or model FLOPs. Cap descriptors at **64 KiB**, shared input at **16 KiB/CTA**, spills at zero. On Spark, require separately measured shares and **≥1.15×** graph-on solo gain. A fast empty launch or high nominal occupancy earns no credit.

**30-minute kill.** Replay the three highest-time eligible groups, then time C1/C3 graph-on. KILL the 331 target if even deleting all measured eligible gaps and duplicate work cannot save **31.75%** of C1 time. PASS prototype at ≥1.15× C1, ≥1.08× C3, zero greedy SHA changes, 0/4 smoke flips and peak ≤300.00 W. Count bytes and elapsed critical-path time separately.

### W7-D02 · Couple parallel draft positions with a small transition model

**Hook.** A parallel draft can propose individually plausible tokens that make a poor sequence together. Give adjacent draft positions a learned compatibility score before the target sees the block.

**Algorithm.** Map each vocabulary token to one of 64 learned classes \(c(v)\). Fit
\[
q(y_{1:m})\propto\exp\!\left[\sum_i l_i(y_i)+\sum_{i=2}^{m}T_i[c(y_{i-1}),c(y_i)]\right].
\]
Reduce full-vocabulary draft logits into 64 class masses. Run forward/backward sampling or max-product over classes, then choose tokens conditional on class. Train transitions on disjoint target continuations. Submit **one** sequence to DFlash2. Ordinary greedy verification or Z02 preserves target semantics. No additional expert branch.

**Gain and budget.** At \(m=16\), position-specific BF16 transitions cost **120 KiB**; class IDs **243 KiB**. Budget **61,440 transition evaluations/block** plus one class reduction per draft logit. Fuse into the existing head read. Target **1.85× committed tokens/second at fixed D01 timing**, enough for **613 tok/s C1** from 331.3. For orientation, 4.0 committed tokens/round must become **≥7.55** if round latency grows 2%. Spark promotion requires **>120 solo, >170 aggregate C4** and separately **>157 code** on matched workloads. Its FN-0 baseline must be measured locally.

**30-minute kill.** Fit transitions on saved traces, replay 4,096 disjoint blocks, then run live C1/C4. KILL the 606.8 claim if measured `committed tokens/round ÷ round latency` improves **<1.832×** over D01. KILL the mechanism if gain is <10%, FP8 expert bytes per committed token increase, or sampled parity fails. Compare Basalt only at matched concurrency, prompt and output length.

## 5. Prefill speed

### W7-P01 · Give each GDN CTA exclusive ownership of value columns

**Hook.** The recurrent scan must advance through time in order. Its 128 value columns can advance independently. Split along that exact dimension and keep each stripe resident through the chunk.

**Algorithm.** For \(S\in\mathbb R^{128\times128}\), each CTA owns \(S[:,J]\). Compute the original decay, prediction, rank-one write and query read for \(J\), preserving the reference key-axis reduction order. `sm_120` uses eight 16-column stripes/head, **256 CTAs**. Spark starts with two 64-column stripes/head, **64 CTAs**. Store state stripe-major for coalescing. No temporal scan approximation, prefix solver or cross-CTA state reduction.

**Gain and budget.** F32 state remains **60 MiB total**. Stripe state **8 KiB/32 KiB** per CTA on Max-Q/Spark. Relative to one CTA/head, duplicated BF16 Q/K logical loads are at most **112 KiB / 16 KiB per layer-token** before cache reuse. Model FLOPs unchanged except duplicated scalar setup. A **4× GDN kernel** yields **16,663 PF32k** on Max-Q. On Spark, a 2× kernel gives \(4581/(1-f/2)\), **5,473 tok/s** if its measured GDN share is 32.6%.

**30-minute kill.** Compare 1/2/4/8 stripes on captured 4k and 32k inputs. PASS at **≥3× GDN on Max-Q**, **≥1.5× on Spark**, bitwise-equal F32 final state and outputs, and ≥15%/8% graph-on PF32k gain respectively. KILL if extra Q/K traffic or spills erase the end-to-end gain.

### W7-P02 · Predict cache writes directly for interior prompt tokens

**Hook.** A prompt token may be expensive mainly because later tokens need its state. Train a small encoder to emit the cache writes directly, reserving full target computation for the prompt tail.

**Algorithm.** Run the first \(d\) target layers on every position. A compact causal student maps those activations to deeper-layer pre-RoPE K/V, indexer **inputs**, and GDN write inputs. Apply native high-precision control maps, original positional transforms, native FP8 KV packing and exact F32 recurrence. Run the last 256 prompt tokens through the full target against those caches, retaining the boundary state before the tail. Initialize DFlash2 only from valid tail taps or explicitly replay its required window. Distill **target reads from the resulting cache** as well as local writes. This is a lossy prefill architecture.

**Gain and budget.** At PF32k, **30,000 tok/s requires ≤41.96% of FN-0 elapsed time**, including student, cache writes, recurrence and tail. Set Max-Q budget **40.5%**, yielding **31,082 tok/s**. Spark budget **47.5%**, yielding **9,644 tok/s** from 4,581. Cap student at **128 MiB**, **0.35 GFLOP/prompt token**. Charge native state traffic and every required DFlash2 tap. Do not add P01’s gain again if its kernel is already in the timing.

**30-minute kill.** First time an **oracle replay of captured writes** with real cache packing, recurrence, tail and tap setup. KILL the target if this lower bound plus measured student time exceeds either budget. Then fit a small write predictor on separate captures. PASS screen only at **≥98.15% same-top-token**, `KLD_net ≤0.0253`, **8/8 held-out needles**, and unchanged tail acceptance within 2% relative. Cached replay times establish a ceiling only. Throughput claims require fresh, uncached prompts including student execution.

## 6. Extreme long context

Both proposals extend **addressable evidence** to \(2^{23}=8{,}388{,}608\) tokens. Native Qwen context is 1,048,576. Keep raw token IDs in **32 MiB** of host memory, ingest bounded windows, retain a bounded native FP8 QSA cache plus F32 GDN, and prefill retrieved evidence at native positions before DFlash2 decode. Exactness applies to the specified retrieval predicate. Full 8M-token model-logit equivalence remains unestablished. [Qwen context specification](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### W7-C01 · Retrieve the record that wins under a price revealed after ingestion

**Hook.** Hide the clue until the question arrives. Ask which record maximizes `benefit − λ × cost` inside a named interval, with a fresh rational \(\lambda\). The winner need never be largest on either field alone.

**Algorithm.** Parse bounded integer `(cost, benefit, token_offset)` records. Build upper convex hulls for disjoint blocks of 1,024 records. For \(\lambda=a/b,\ b>0\), binary-search each complete block hull for maximum \(b\,benefit-a\,cost\). Scan the two boundary fragments. Store the earliest offset for ties, including collinear support faces. Compare using checked 128-bit integers. Retrieve raw payload at the winning offset and verify the objective independently.

**Gain and budget.** At \(2^{20}\) records, 16 B/record costs **16 MiB**. Hull indices cost ≤**4 MiB**, raw IDs **32 MiB**, total **≤53 MiB host** including block directory. Query ≤**10,240 hull-search steps + 2,046 boundary records**, **≤256 retrieved tokens**, zero additional persistent GPU state. On either GPU, a 4k native evidence window needs **40 MiB FP8 QSA K/V payload** plus scales, indexer, drafter and the existing **60 MiB F32 GDN**. Target **100% exact retrieval** and **<100 ms p95 index time**.

**30-minute kill.** Stream one 8M-token fixture, then issue 256 unseen rational-price/range queries with ties, negative coordinates and single-record boundaries. PASS at **256/256 raw payload matches** against exhaustive integer scan, ≤53 MiB host index plus IDs, ≤256 evidence tokens/query, and **32/32 exact rendered answers** per chip. Charge cold ingestion separately.

### W7-C02 · Jump a million indirect references to the exact payload

**Hook.** Put a random successor ID in every record. Give the model a starting ID and a hop count only after ingestion. The answer can sit millions of records away with no lexical overlap.

**Algorithm.** Parse a functional graph with one successor per ID. Peel in-trees by indegree, label each cycle by length and position, and store binary-lifting pointers for tree depths. For query \((v,k)\), jump \(\min(k,\mathrm{depth}(v))\) through the tree. Resolve remaining hops by modular arithmetic on the cycle. Retrieve the terminal record at its original token offset. Reject duplicate definitions or dangling IDs under the fixture grammar.

**Gain and budget.** For \(2^{20}\) records, 21 levels of `uint32` pointers cost **84 MiB**. Budget **32 MiB** for dense-ID mapping, offsets, cycle metadata and build workspace, plus **32 MiB** raw IDs, **148 MiB host total** using bounded integer IDs. Query ≤21 pointer reads plus one cycle lookup. Return ≤128 evidence tokens. Same **40 MiB native FP8 K/V payload at 4k** and **60 MiB F32 GDN** on either chip. Target **100% exact** for hop counts through \(2^{63}-1\), **<10 ms p95** index time.

**30-minute kill.** One shuffled 8M-token fixture containing deep trees, self-loops, long cycles and repeated payload prefixes. Compare 512 hidden queries with independent cycle-detection traversal. PASS at **512/512 terminal IDs and byte-exact payloads**, ≤148 MiB peak auxiliary host memory including raw IDs, and **32/32 exact DFlash2-rendered answers** per chip. Any address alias, cycle-boundary error or host-memory spill kills the claim.