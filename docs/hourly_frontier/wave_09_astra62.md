# Wave 9

**`1x` decode hurdle.** Moving from `300.47` to `>606.84 tok/s` requires **>2.020×** on `sm_120`. Moving from `65.85` to `>119.8` requires **>1.819×** on `sm_121`. Even deleting a kernel responsible for 46.21% of wall time buys only `1.859×`. Both decode proposals therefore attack **committed tokens per target verification**. First experiment worth running is **W9-Z02**. Its central assumption can be checked exhaustively over all 65,536 inputs before writing a GPU kernel.

**Accounting.** Fourteen untested hypotheses, screened against supplied exclusions and local wave records. Rates below are conditional design points. Paired figures use `sm_120 / sm_121`. Every test requires enforced `≤300.00 W` RTX board power. Spark experiment budget is `≤200 W` measured at the wall, chosen for this wave. NVIDIA specifies a 240 W supply. GPU screens use warm weights, pinned inputs, chip-local controls, and a hard stop before 30 minutes. Cold prefill means empty prompt cache. [NVIDIA hardware specifications](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

## 1. Four universal wildcards

All four use one ordinary generation stream. The model emits a small mathematical object. A deterministic CPU routine evaluates it. No sibling sequences, auxiliary expert routes, or hidden-state access. Raw `1x` decode target is **1.00× control** on either chip. Gains below count **correct completed tasks per second**, including parsing and checking.

### W9-U01 · Differentiate a decision to price every single intervention

**Hook.** Ask once which individual change would fix a calculation. One backward sweep can price every eligible change exactly.

**Mechanism.** Model translates a supplied formula into a typed arithmetic circuit over rationals. Checker tracks variable supports. Addition permits overlap. Multiplication requires disjoint supports. These rules establish multilinearity. For every binary input \(x_i\), its exact flip effect is
\[
f(x\oplus e_i)-f(x)=(1-2x_i)\,\partial_i f(x).
\]
One forward evaluation and one reverse differentiation produce all flip effects. Bind circuit leaves to source fields and check translation against the supplied formula. Otherwise a perfect derivative can certify the wrong calculation.

**`1x` budget.** At equal correctness, shrinking `384` generated tokens to `128` buys `3.00×` task throughput before checker cost. For 256 gates, budget `≤1,280` scalar arithmetic operations, `64 KiB` host workspace, `0 B` extra VRAM, `0` extra GPU FLOPs. Reject rational intermediates exceeding 256 bits.

**24-minute kill.** Run 32 unseen formula-repair tasks on Qwen plus one dense model. Include shared-variable products as negative controls. Pass on each model at `≥30/32` exact intervention vectors, `0` invalid certificates accepted, and `≥1.8×` correct tasks/s against direct generation.

### W9-U02 · Generate a fair lottery with exact individual odds

**Hook.** A model can propose who deserves what. Give it a way to deliver indivisible assignments whose long-run marginals equal those promises exactly.

**Mechanism.** Emit integer matrix \(M\ge0\) with every row and column sum equal to \(D=256\). Find a perfect matching \(P\) on positive entries, subtract \(kP\) with \(k=\min_{P_{ij}=1}M_{ij}\), repeat. Every nonzero remainder has a perfect matching. Sampling permutation \(P_j\) with probability \(k_j/D\) gives \(\Pr[i\mapsto l]=M_{il}/D\). Check eligibility and user constraints against original instance before sampling.

**`1x` budget.** One lottery can serve 64 draws. At `192` tokens for its description versus `32` tokens per individually generated assignment, generation demand falls `10.67×`. For `n=16`, `512 B` input, `≤256` matchings, `<16 KiB` host state, `0 B` extra VRAM, `0` extra GPU FLOPs. Score prompt processing and checker time too.

**22-minute kill.** Use 24 held-out allocation problems with forbidden assignments and specified marginals. Pass at `≥22/24` valid lotteries, every accepted decomposition reconstructing \(M\) exactly, and `≥4×` valid allocations/s over 64 draws. Kill if direct deterministic construction from the raw task matches model-assisted success and latency.

### W9-U03 · Bound a physical answer from both sides

**Hook.** For resistor-network questions, let the model sketch a voltage field and a current flow. Either sketch may be crude. Together they can prove the requested answer to a stated tolerance.

**Mechanism.** For positive conductances \(c_e\), fix terminal voltages \(v_s=1,v_t=0\). Require flow \(j\) with divergence \(+1,-1\) at the terminals and zero elsewhere. Effective resistance obeys
\[
\left[\sum_e c_e(v_u-v_v)^2\right]^{-1}
\le R_{\rm eff}\le \sum_e j_e^2/c_e .
\]
Model emits short graph-region rules for \(v\) and weighted terminal paths for \(j\). Checker expands rules against the actual netlist. Return a rounded answer only when both bounds round identically.

**`1x` budget.** `512→160` generated tokens gives `3.20×` generation-limited throughput. At `4,096` edges, budget `≤65,536` host arithmetic operations after expansion, `≤256 KiB` host storage, `0 B` extra VRAM and `0` extra GPU FLOPs.

**25-minute kill.** Run 32 natural-language circuit problems with bridges and near-balanced subnetworks. Pass at `≥26/32` certified answers within `1%`, `0` false enclosures, and `≥1.5×` correct tasks/s. Include direct netlist extraction plus sparse solve as control. Kill if voltage/flow generation adds no advantage on the target instances.

### W9-U04 · Prove a randomized process will finish before spending tokens simulating it

**Hook.** Ask for one quantity that decreases in expectation. A short witness can bound the running time of arbitrarily many possible trajectories.

**Mechanism.** Model emits piecewise-affine potential \(V\) and rational \(\epsilon>0\) for a finite-state process with stopping time \(\tau\). Checker verifies \(V\ge0\), \(V=0\) on terminal states, and
\[
V(s)-\sum_{s'}P(s,s')V(s')\ge\epsilon
\]
on every reachable nonterminal state. Telescoping up to \(\min(\tau,n)\) gives \(\mathbb E_s[\tau]\le V(s)/\epsilon\). Check the parsed transition kernel against the supplied task.

**`1x` budget.** `640→160` tokens gives `4.00×` generation-limited throughput. At `4,096` states and four successors, `16,384` transition terms, `≤512 KiB` host storage, `0 B` extra VRAM, `0` extra GPU FLOPs.

**25-minute kill.** Use 24 queue, retry, and random-walk tasks, including six with reachable nonterminating classes. Pass at `0` false finite bounds, `≥15/18` finite cases certified within `1.25×` exact expected time, and `≥1.5×` correct tasks/s on each of two model families.

## 2. Two radical quantization moonshots

**Common quality and size gates.** Local `2.633 bpw` labels routed experts. GSQ-RCO reports `3.25 bpw` over roughly `34.53B` on-GPU weights, with separate embedding/ngram accounting. Its `99.6%` is rounded recovery of **three-task mean**. Graduation requires `>98.15%` same-top-token on the identical EXL3 protocol, full-vocabulary KL `<0.0151` on matching slices, and a three-task mean beating both `84.59` and `0.996 × 84.97 = 84.63012` under matched `xhigh` settings. Report each task and paired uncertainty. Short screens establish feasibility only. [GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Evaluation protocol](https://github.com/IST-DASLab/GSQ-RCO-eval)

### W9-Q01 · Encode magnitudes as domino coverings

**Hook.** Give every weight its sign. Spend the remaining fraction of a bit on a collective choice about which neighboring weights deserve large or small magnitudes.

**Mechanism.** Tile two output rows by eight input columns. A `2×8` rectangle has 34 domino tilings. Learn a dictionary of 16 tilings per projection class. Store one 4-bit tiling ID and 16 independent signs. Each cell obtains a learned positive magnitude from domino orientation, endpoint, and lane. Fit ID and signs against held-out-routed activation covariance using separate calibration data. One BF16 scale per 256 weights. Decode uses a `16×16` magnitude table. No `CB_MCG` lookup.

**`1x` budget.** Target `≥310 / 70 tok/s` code with DFlash2. Expert storage is exactly \((16+4)/16+16/256=1.3125\) bpw. The configured `32,212,254,720` expert weights take `4.921875 GiB`. Cap all other weights and metadata in the GSQ denominator at `1.00 GiB`, giving **1.4732 bpw** on that denominator. At 1K context, allow `2.078125 GiB` for runtime, draft, KV, and resident host-table pages combined to fit **8 GiB**. Per plain token, `157.5 MiB` routed payload, one magnitude lookup and one scale multiply per weight, about `2.01 GFLOP` expert MACs. Separate PLE/embedding backing must be disclosed. On Spark, every resident mapped page counts against fit.

**26-minute kill.** Fit four experts in each of early, middle, late layers. Replay 1,024 held-out activations through candidate and chip-local EXL3. Pass only if median downstream KL is below EXL3, worst layer is `≤1.05×` EXL3, and timed packed GEMV achieves the routed-byte budget at `≥0.9×` EXL3 kernel throughput on both chips. Kill immediately if mandatory protected tensors alone exceed the `1.00 GiB` allowance.

### W9-Q02 · Decode eight weights from a point inside a learned tetrahedron

**Hook.** Store where a weight vector lies inside a small simplex. Four shared vertices generate hundreds of reconstruction points with no 65,536-vector codebook.

**Mechanism.** Per eight weights, store an 8-bit tetrahedron ID and an 8-bit barycentric ID. Enumerate the 220 nonnegative integer quadruples with \(\sum a_j=9\). Decode
\[
\hat w=(s/9)\sum_{j=1}^4 a_jv_{t,j},\qquad v_{t,j}\in\mathbb R^8 .
\]
Learn 256 tetrahedra per layer/projection by alternating assignment and activation-weighted vertex fitting. Pack one BF16 scale per 256 weights. Warp caches vertices or expands selected tetrahedra during load. The simplex couples coordinates within a vector and permits independently learned asymmetric vertices.

**`1x` budget.** Target `≥315 / 72 tok/s` code. Expert payload `2.0625 bpw`, **7.734375 GiB**. All 120 FP16 vertex tables total `1.875 MiB`. Cap tables plus other on-GPU weights at `1.75 GiB`, yielding **2.3594 bpw** on GSQ denominator. Peak device/UMA residency `≤16 GiB` at 16K, including draft, KV, and resident PLE pages. Plain expert payload `247.5 MiB/token`. Direct interpolation costs up to eight extra FLOPs/weight. A pre-expanded table costs `103.125 MiB` across the model and must earn its extra traffic.

**27-minute kill.** Same layer/expert sample as Q01. Compare direct and expanded kernels under real route order. Pass only if held-out downstream KL falls `≥10%` versus EXL3, same-top-token increases, and winning kernel finishes within `1.05×` EXL3 latency on both chips. Include the table loads. Kill if success depends on all active tables being L2-hot.

## 3. Two failed-run rescues

### W9-Z01 · Translate the FP4 grid until it represents an FP8 KV group exactly

**Hook.** Keep the FP4 nibble reader. Give each group an origin as well as a scale, so a displaced cluster of native cache values can land exactly on its reconstruction alphabet.

**Mechanism.** For 64 native FP8 bytes \(u_i\), search representable BF16 origin \(a\), scale \(s\), and E2M1 codes \(c_i\). Admit compressed mode only if the shipping decoder satisfies
\[
\operatorname{bits}\!\left(\operatorname{FP8}_{\rm native}
  (\operatorname{fma}(s,\mathrm{E2M1}(c_i),a))\right)=u_i
\quad\forall i.
\]
Else store the 64 native bytes. Test signed zero and special encodings by bits. Reconstruction precedes the original attention kernel’s arithmetic. **Cancellation proof** is per stored byte. Identical K/V, index selection, operation order, and initial state imply identical subsequent state by induction. A group with more than 16 distinct bytes fails immediately.

**`1x` budget.** Long-context target `≥0.95×` native C1 on both chips with `19/20` restored. One mode byte gives `37 B` compressed or `65 B` raw. At `75%` admission, **44 B/group**, `31.25%` below native. One FMA per compressed scalar. Budget `≤16 MiB` GPU staging. At `C4@262K`, report whole-process GiB beside the killed `19.60 GiB` result.

**20-minute kill.** Census 65,536 real groups across all ten QSA layers. Kill immediately if `<75%` pass even the distinct-byte prerequisite. Then search origins/scales, round-trip all admitted bytes, replay failing Hard-20 prefixes. Pass at `≥75%` actual admission, `0` differing bytes or logits, `≥0.95×` C1. A 255K needle alone earns no credit.

### W9-Z02 · Factor the non-antipodal EXL3 table by exact XOR cofactors

**Hook.** Rescue W8-NEON-10 by finding repeated **whole lookup patterns**. The actual 128 KiB table decides whether compression exists.

**Mechanism.** Regard the native 16-bit lookup as a matrix \(T[h,l]\) of 16-bit output words. Set \(b_h=T[h,0]\), form \(R_h[l]=T[h,l]\mathbin{\mathrm{xor}}b_h\), and intern identical 256-entry rows. Try several fixed partitions of the 16 input bits. Reader computes
\[
T[h,l]=b_h\mathbin{\mathrm{xor}}D[\mathrm{id}_h,l].
\]
XOR cancels \(b_h\) exactly for every input. This second mechanism exploits repeated Boolean cofactors. It makes zero sign-symmetry assumptions and covers NaN payloads and signed zeros as raw bits.

**`1x` budget.** Target `+5% / +5%` EXL3 C1 over the chip-local native lookup. With \(r\) distinct rows, storage is `768 + 512r B`, or **41,728 B at \(r=80\)**. Per lookup, two dependent table stages, one final XOR, `0` floating FLOPs. Charge actual CTA occupancy, shared-memory bank conflicts, and bit-permutation instructions.

**18-minute kill.** Enumerate all 65,536 words first. Kill at `r>80` for every tested partition. Otherwise exhaustively compare decoded words, then replay routed cold and hot layers. Pass at `0` bit mismatches, `0 B` spills, and `≥5%` C1 improvement on both chips. A smaller table with slower dependent reads fails.

## 4. Two decode-speed moonshots

Both use `flashnext + DFlash2`, one proposed continuation per request, native target verification, and committed-token timing. Compare 1,024-token code **and** prose with matched sampling, quant, and prompt lengths. Charge rejected rows, verifier expert union, draft-head reads, and state rollback. C8/C4 figures below are secondary aggregate targets.

### W9-D01 · Give DFlash2 an alignment lattice with deletable slots

**Hook.** Fixed-offset draft training charges every later slot for one early insertion. Train redundant slots that can disappear before target verification.

**Mechanism.** Train 12 draft slots over vocabulary plus blank. For continuation \(y\), minimize
\[
-\log\sum_{\pi:B(\pi)=y}\prod_{j=1}^{12}p_j(\pi_j\mid h),
\]
where \(B\) deletes blanks and preserves repeated tokens. Use the forward dynamic program offline. At inference, compact highest-probability nonblank tokens, truncate to verifier width, and verify one ordinary causal chain. Blanks never enter target KV. Reward comes from accepting a longer correctly aligned prefix.

**`1x` budget.** At `6.25` committed tokens/round and wall times `10.0 / 50.0 ms`, **625 / 125 tok/s**. Secondary targets `C8 ≥1,300 / C4 ≥205`. Per round cap `≤11 / 9 GB` measured DRAM traffic, `≤90 GFLOP` including verifier and head. At `d=2,048`, 12 BF16 slots take `48 KiB`. Stream head maxima and blank logits. Extra persistent VRAM `≤16 MiB`.

**28-minute kill.** On frozen draft features, fit blank logits and slot adapters on 2,048 disjoint rounds. Replay 512 held-out code/prose rounds with the **real verifier**. Pass only if \(\sum k/\sum t>606.84/119.8\) on matched `1x` workloads, greedy SHAs match, and DRAM bytes per committed token stay within control. Separately replay four concurrent streams. Kill if gains vanish when deletion and head costs enter timing.

### W9-D02 · Repair rejected verifier states with a token-substitution derivative

**Hook.** A wrong draft token invalidates its suffix, but the verifier has already computed features for that suffix. Transport those features to the corrected token and use them to draft again.

**Mechanism.** On rejection at \(r\), retain verifier taps \(h_{r+j}\) as draft-only scratch. For correct token \(b\), rejected token \(a\), fit offset-specific rank-16 response maps
\[
\tilde h_{r+j}=h_{r+j}+U_jV_j^\top(e_b-e_a),\quad 1\le j\le8.
\]
Train on paired prefixes differing by exactly that substitution. Inject transported features into the next DFlash2 query. Discard all rejected target state. Only ordinary target verification commits tokens. Test separately when the substitution changes MoE routes, where the linear response is most likely to break.

**`1x` budget.** `5.5` commits per `8.8 / 44 ms` gives **625 / 125 tok/s**. Secondary `C8 ≥1,300 / C4 ≥205`. Eight BF16 map pairs at `d=2,048` take `1 MiB`, taps `32 KiB`. Correction costs `1,048,576` FLOPs per rejected round. Total round caps `≤10 / 8 GB` DRAM and `≤80 GFLOP`.

**27-minute kill.** Fit from saved counterfactual pairs, then replay 512 disjoint live rounds. Controls use ordinary DFlash2, stale taps alone, and shuffled substitutions. Pass at `>606.84 / >119.8` measured C1, identical greedy outputs, and positive gain on both code and prose. Kill if shuffled substitutions retain the gain or the benefit disappears after charging failed rounds.

## 5. Two cold-prefill moonshots

### W9-P01 · Fold projection channels through a learned signed collision map

**Hook.** Deliberately make input channels collide. Pair channels whose unwanted cross-products cancel on real routed activations, then run a substantially narrower GEMM.

**Mechanism.** For a 2,048-input projection, learn balanced hash \(h:[2048]\to[512]\) and signs \(s_i\). Define \(S_{h(i),i}=s_i\). Compute \((WS^\top)(Sx)\). Its exact real-arithmetic error is
\[
\sum_{\substack{i\ne j\\h(i)=h(j)}}W_{:i}s_i s_jx_j .
\]
Optimize these cross-terms on calibration captures. Share the map across gate/up inputs where validated. Reject layers with large held-out error. GDN time evolution remains native. Calibration objective includes final GDN state and QSA block choices.

**`1x` decode budget.** Native decode `1.00×` after prompt-state handoff. **Cold PF32K/PF16K = 22,428 / 7,256 tok/s** if eligible projections consume `60%` of baseline wall time, run `3×` faster, and folding costs `1%`: normalized time `0.40 + 0.60/3 + 0.01 = 0.61`. A `512×2048` map drops from `2,097,152` to `524,288` MAC FLOPs/row, plus `1,536` input additions. FP8 folded weights `256 KiB/projection`. BF16 folded scratch `16 MiB` per 16K-row chunk. Charge coexistence with native decode weights.

**26-minute kill.** Measure eligible wall fraction first. Fit three representative layers, time fold plus GEMM with actual dispatch, replay 4K held-out rows and 32K state carry. Pass at projected `>22,100 / >6,839`, downstream KL increase `≤0.002`, GDN final relative RMS `≤0.01`, and no new Hard-20 prefix flip. Kill if the ideal `4×` GEMM ceiling cannot clear the measured whole-engine hurdle.

### W9-P02 · Split the prompt engine into simultaneous invariant subspaces

**Hook.** Long memory can live inside independent channel groups. Discover whether the model admits four such groups, then execute their full time histories independently.

**Mechanism.** Fit terminal-compatible orthogonal bases and four fixed channel projectors \(P_i\). For each eligible linear map use
\[
\hat W=\sum_{i=1}^{4}P_i^{\rm out}WP_i^{\rm in}.
\]
For a GDN head retain four paired key/value blocks of its transformed state. Apply the native decay and delta update **at every token** inside those blocks. Fit bases against off-block projection energy, off-block write energy, and held-out terminal-state error. Restrict changes of basis across elementwise nonlinearities to permutations, or explicitly charge rotations back to native coordinates. Convert terminal state to native layout once. This targets channel coupling, so `p90(alpha) ≥0.9991` provides no speed credit.

**`1x` decode budget.** Native decode `1.00×` after handoff. **Cold PF32K/PF16K = 22,613 / 7,316 tok/s** if `56%` of baseline time accelerates `4×`, including kernels, with `2.5%` extra conversion time. A `128×128` FP32 head state drops from `64 KiB` to `16 KiB` during prefill. Each full `512×2048` eligible projection retains `262,144` coefficients. Budget `≤64 MiB` conversion scratch and count all retained decode weights.

**28-minute kill.** Fit one complete GDN–MoE block, replay its actual incoming states for 32K tokens, and measure the best admissible whole-engine wall fraction. Pass at final state relative RMS `≤0.005`, next-router top-8 agreement `≥99.5%`, and projected budget above both absolute PF targets. Kill if basis conversion consumes `>2.5%` or slow-decay heads accumulate excessive off-block error.

## 6. Two extreme-context and lossless-KV moonshots

### W9-C01 · Make native KV bytes randomly addressable through Boolean decision diagrams

**Hook.** Preserve the cache alphabet that passed Hard-20. Compress repeated bit patterns across token positions while letting attention reconstruct an individual native byte without inflating a page.

**Mechanism.** In a 256-token slab, treat each channel’s FP8 bit plane as a Boolean function of eight position bits. Build reduced ordered binary decision diagrams, interning identical `(bit,low,high)` nodes across channels within the slab. Choose best of four position-bit orders. Store a raw slab whenever smaller. Reading eight roots reconstructs one byte exactly. With identical native indexer and attention arithmetic, the compressed path has zero KV-induced drift. To locate the original FP4 failure, replay the first divergent prefix with independently switched native/FP4 K and V, first under frozen block IDs, then under live selection. Report the first changed selection, score ordering, and attention output.

**`1x` budget.** Target `≥0.90×` native long-context C1 on both chips, `19/20` Hard-20. Ten QSA layers × two KV heads × 256 dimensions × K/V gives **10,240 native FP8 B/token**. At `8,388,608` tokens that is **80 GiB**, excluding indexer and runtime. At `≤0.55` packed ratio, KV payload `≤44 GiB`. Per slab with \(C\) scalar channels, count `16C` root bytes using 16-bit local IDs, `4n` bytes for packed child pairs with levels encoded by level tables, plus headers. Up to 64 dependent node reads/byte, `0` floating FLOPs. Decode cost is the principal risk.

**23-minute kill.** Encode 64 MiB of real KV from all ten layers, including failing prefixes. Replay native selected addresses in causal order. Pass at packed ratio `≤0.55` including headers, `0` differing bytes, `≥0.90×` long-context C1 under measured reads, and successful causal localization on at least one FP4 failure. This establishes a storage result. Qwen’s configured native position limit remains `1,048,576`.

### W9-C02 · Retrieve an 8M-token needle after the document has been edited out of existence

**Hook.** Ask for bytes from an old version of a document after thousands of copies, overwrites, and deletions. The passage at that historical offset may never have appeared contiguously anywhere in the input.

**Mechanism.** Ingest an edit log into a persistent balanced rope. Leaves reference immutable source-token intervals. Each node stores subtree length. `split(root,i)` and `join(a,b)` implement edits. A copy from an earlier version shares the selected subtree. Keep one root per version. For `(version,offset,length)`, descend by exact lengths and enumerate immutable leaves. Induction over edits establishes equality with materializing every version, including copies sourced from overlapping current-document intervals when the source version is fixed before the edit. The LLM sees the question and recovered evidence within its native position limit.

**`1x` budget.** Target `≥0.98×` short-evidence C1 on both chips after retrieval. `8,388,608` source tokens occupy **32 MiB** as `uint32`. Budget `64 MiB` for `2,097,152` packed 32-byte nodes, `256 KiB` for 65,536 roots, `≤1 MiB` transfer staging, `0` extra GPU FLOPs for lookup. Query cost \(O(\log N+k)\) for \(k\) returned leaves. Charge ingestion and time to first answer separately. This delivers exact historical recall for edit logs, with no claim of native 8M attention.

**24-minute kill.** Generate one 8M-token archive with up to 65,535 edits. Compare 1,024 historical range queries against independently materialized sampled versions. Include nested copies, deleted needles, duplicate text, and boundary-spanning answers. Pass at **1,024/1,024 byte-exact**, `32/32` end-to-end needle answers, host index within budget, and `p99 <10 ms` retrieval before prefill on each host. Kill on a single provenance error.