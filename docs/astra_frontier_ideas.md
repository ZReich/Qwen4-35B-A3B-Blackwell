# Astra 6.2 Frontier Invention Dossier (ASTRA-01..ASTRA-25)

**First GPU hour for quality — ASTRA-01.** An untied language-model head has 2,048 free parameters of representation choice. Exploit them before spending another bit. One head swap tests the idea end to end.

**First GPU hour for speed — ASTRA-16.** Test lossless compression on the *actual projection operands* before writing a kernel. The local M2 profile attributed **70.75% of single-stream decode GPU time** and **80.05% of 32k-prefill GPU time** to `tf_qwen4_projection`. Those figures describe M2. Reprofile the intended EXL3 build before extrapolating. [M2 kernel profile](<./results/m2_sm120_kprof.md>)

All 25 entries are proposed experiments. No GPU results claimed. Novelty assessed against Grok’s dossier and the repository’s earlier 50 proposals. Worldwide priority and zero intelligence loss remain unverified. [Grok dossier](<./docs/grok_quant_drift_report.md>) · [Earlier invention ledger](<./results/frontier_b1_stage1.json>)

## Budget and falsification contract

| Quantity | Working value |
|---|---:|
| Routed weights, 40 main layers | \(40\cdot256\cdot3\cdot2048\cdot512=32{,}212{,}254{,}720\) |
| Routed payload at 2 / 3 / 4 bpw | **7.50 / 11.25 / 15.00 GiB** |
| Routed payload read per token at 3 bpw, batch 1, cold weights | **360 MiB** |
| One 3-bpw expert, all three projections | **1,179,648 B** |
| Illustrative BF16 scale per 256 routed weights | **240 MiB** resident, **7.5 MiB/token** cold |
| GDN reference state, one sequence | \(30\cdot32\cdot128^2\cdot4=\mathbf{60\ MiB}\) |
| Local runtime’s 23,680 B/token cache accounting, 32,768 tokens, one sequence | **740 MiB** |
| Remaining under 24 GiB at 3 bpw after those four resident charges | **11.734375 GiB** for dense weights, head, embeddings, MTP, other metadata, workspaces, allocator and runtime |
| Ideal transfer time per MiB, `sm_120` / `sm_121` | **0.585 / 3.841 µs** at 1,792 / 273 GB/s |

**Fit gate.** Text inference, batch 1, 32,768-token context, 2,048-token QSA budget, host-resident PLE. Measure peak during load, prefill and decode. Count staging, graphs, MTP when enabled, and cache reservation. Report total serialized bpw separately from routed bpw. On Spark, report accelerator working set **and** total unified-memory residency, including host PLE. A 24 GiB Blackwell allocation establishes a capacity result. Actual RTX 3090 operation requires an `sm_86` fallback and a 3090 run. Architecture and baseline accounting come from the checkpoint configuration and lab roofline. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Local roofline](<./results/roofline_ceilings.md>)

**Quality gate Q.** Use original BF16 `Qwen/Qwen4-35B-A3B` as oracle. Pin revision, tokenizer, engine, kernel path, batch shape and prompt IDs. The repository’s verified revision `4d35041fcd017a5608bd83bb65388757919d029c` identifies the **FP8** checkpoint. Dequantizing it yields an FP8-source control. For identical teacher-forced prefixes, compute full-vocabulary \(E=\overline{D_{\rm KL}(p_{\rm BF16}\Vert p_{\rm candidate})}-\eta_0\). Measure matched BF16 repeat floor \(\eta_0\) separately on each chip. Also report raw KL, same-top-token and p99 KL. For free generation, score paired answers against gold or executable tests. Record \(n_{10}\) = BF16 right/candidate wrong, \(n_{01}\), and wrong-to-different-wrong. Compare candidate and baseline losses on the **same BF16-correct items**. Bootstrap by prompt, keeping seeds together. [Checkpoint manifest](<./results/m1_checkpoint_verify.json>) · [Qwen tokenizer caveat](https://huggingface.co/Qwen/Qwen4-35B-A3B)

The supplied Bench Lab numbers imply **0.093 excess KL**, despite both builds scoring 155/162. Its 0.023 floor came from varying arithmetic settings on a 3090. The GB10 paper’s 436 losses, 430 gains and 134 wrong-to-different-wrong changes came from **31,275 Clef decisions**. Its 3.50–5.79% Q4 flip rates came from a separate **2,400-decision** comparison. Shin’s roughly one-nat state result concerns Qwen3.5 hybrids. These establish failure modes and motivate local controls. [Lab reconstruction](<./docs/grok_quant_drift_report.md>) · [GB10 paper, Table 4.4](https://arxiv.org/html/2611.15671v1) · [Shin](https://arxiv.org/abs/2611.38968) · [Control-tensor PR](https://github.com/ggml-org/llama.cpp/pull/33685)

**One-hour protocol.** Per idea, per chip, with real weights, packed baseline, BF16 teacher traces and calibration/held-out splits staged. Budget 10 minutes for opportunity measurement, 30 for one-component substitution or trace replay, 20 for held-out comparison. For Q, screen at 3 bpw first. Advance on lower held-out \(E\), no observed increase in \(n_{10}\), and the entry-specific signal. Small or inconclusive samples earn replication. Promotion requires independent 2/3/4-bpw runs, paired uncertainty, long-context retrieval, tool execution and total-bpw accounting. Zero losses in \(N\) independent BF16-correct cases still gives a one-sided 95% upper loss-rate bound of \(1-0.05^{1/N}\).

**Speed gate S.** Baseline and candidate consume identical packed weights and issued work. Run pinned A–B–B–A on each chip. Count completed tokens, p95 inter-token latency, physical DRAM traffic and wall power. Require identical greedy outputs and selected indices, then sampled replay with fixed RNG and the lab’s six exactness checks. A trace-only win advances to implementation. End-to-end promotion requires positive throughput outside repeat noise at the 300 W RTX cap and on Spark. Numbers below are exact **logical** byte counts under stated layouts. Cache misses, PCIe transactions, occupancy and elapsed time require counters. Apply the table’s chip-specific conversion to every byte delta.

## ASTRA-01..ASTRA-15 · Quantization and representation

### ASTRA-01 · Moving Origin

**Insight.** Subtract one vector from every vocabulary row before packing. Softmax erases the resulting common logit shift. Ordinary weight-error objectives charge for this physically unobservable direction.

**Algorithm.** For untied head \(W\in\mathbb R^{248320\times2048}\), form \(W_c=W-\mathbf1c^\top\). Test \(c=\lambda\,\mathrm{median}_{v}W_v\), coordinatewise, for \(\lambda\in\{-1,0,0.5,1,2\}\). Pack each with identical 3-bpw QTIP settings. Select on calibration KL. Serve \(Q(W_c)h\) directly. In real arithmetic, \(\operatorname{softmax}(W_ch)=\operatorname{softmax}(Wh)\) for every \(h\).

**Churn and cost.** A better origin moves quantizer boundaries for all token pairs while preserving every original margin before packing. Both chips retain **190,709,760 B** of 3-bit head payload, **0 B** extra storage/read and zero extra FMAs. Applicable to normalized probabilities and shift-invariant decoding. Consumers of raw absolute logits need the common scalar restored.

**Kill in 1 h.** Replay 4,096 held-out hidden states through all five real packed heads. Stratify by BF16 top-two margin. Kill if \(\lambda=0\) wins or calibration gain disappears on held-out full-vocabulary KL. Run Q on the winning head.

### ASTRA-02 · Neuron Deal

**Insight.** Expert intermediate neurons have no intrinsic order. Their physical neighbors determine which coefficients share pack scales and trellis boundaries.

**Algorithm.** For each expert, transform \((G,U,D)\mapsto(PG,PU,DP^\top)\). This preserves \(D[\operatorname{SiLU}(Gx)\odot Ux]\). Start with 512 neuron signatures containing gate-row RMS, up-row RMS and down-column RMS. Sort by down-column RMS. Make adjacent 16-neuron bundle exchanges, accepting only reductions in actual packed expert-output error on calibration activations. Repack all three matrices. Keep the lab’s shared gate/up input transform.

**Churn and cost.** A large down-column can stop consuming its neighbors’ dynamic range. Both chips use **0 B** serving metadata, **0 B/token** extra traffic, same matrix shapes. Permutation is baked into weights. BF16 reduction order can change, so measure the permuted-unquantized control.

**Kill in 1 h.** Pack 16 frequently exercised experts across two layers. Compare original order, RMS sort and accepted bundle exchanges. Kill if held-out p95 expert-output error fails to fall 10%, or if permutation alone explains the end-to-end difference.

### ASTRA-03 · Missing Coordinate

**Insight.** A normalized GDN key carries a geometric constraint. An independent scalar code spends bits transmitting a magnitude that the other coordinates partly determine.

**Algorithm.** At the normalized-key boundary take \(k=ru\), \(\|u\|_2=1\). Store BF16 \(r\), pivot \(j=\arg\max|u_i|\), its sign, and 127 three-bit spherical-coordinate scalar codes. Decode nonpivot values \(a\). If \(\|a\|>1\), project to the unit ball. Recover \(u_j=\operatorname{sign}(u_j)\sqrt{1-\|a\|^2}\). Fit the seven decision boundaries on normalized calibration keys. Use for a compact GDN key tape or a quantized prefill intermediate.

**Churn and cost.** Every reconstructed direction has unit norm. This controls the strength of the \(kk^\top\) write independently of angular error. Per 128-D key, **51 B** including byte padding: 381 coordinate bits, 8 pivot/sign bits, 16 radius bits. Direct packed 3-bit plus BF16 scale takes 50 B. At 16 key heads × 30 layers, delta **480 B per stored token**, plus 480 square roots on decode. Both chips pay that compute even with a cache hit.

**Kill in 1 h.** Replay identical 4k-token GDN traces with direct 3-bit keys, this codec, and a same-byte scalar control. Measure key angle, read-after-write error and final-state error. Kill if constrained norm improves while held-out recurrent readout or Q worsens.

### ASTRA-04 · Order Imprint

**Insight.** A quantized GDN layer can reproduce isolated writes while forgetting that “overwrite A with B” differs from “overwrite B with A.” Single-token reconstruction misses this defect.

**Algorithm.** Record two affine updates \(F_i(S)=SA_i+B_i\) from real adjacent tokens. Compute \(C_{ij}(S)=F_j(F_i(S))-F_i(F_j(S))\). Hold native control tensors fixed. For candidate QTIP paths in `in_proj_qkv`, minimize ordinary two-step readout error plus \(\lambda\|[C^Q_{ij}(S)-C^{BF}_{ij}(S)]q\|_2^2\). Use recorded incoming states and downstream query \(q\). Swap only update operators in the offline probe.

**Churn and cost.** Preserves the *order-dependent* memory signal that distinguishes an initial instruction from a later correction. Serving delta on both chips **0 B, 0 reads, 0 FLOPs**. Calibration requires four two-update evaluations per pair for candidate/reference and both orders.

**Kill in 1 h.** Fit one GDN layer on 2,048 adjacent pairs. Test held-out pairs plus prompts containing corrected dates, identifiers and variable assignments. Kill if commutator readout improves without improving chronological replay, or if newest-value \(n_{10}\) increases.

### ASTRA-05 · Rotary Dial

**Insight.** A rotary key pair represents amplitude and phase. The error that matters is its projection onto queries at actual relative positions.

**Algorithm.** On the 64 rotary key coordinates, encode each complex pair with 2 radius bits and 4 phase bits. Learn four nonnegative radii and a phase offset per frequency/KV head. For each key pair select code minimizing \(\sum_{(q,\Delta)}[\Re(\bar q\,e^{i\omega\Delta}(k-\hat k))]^2\) over calibration queries and relative-position buckets. Store pre-RoPE codes. Apply the checkpoint’s actual positional phase upon reading, including the position convention used by that sequence. Leave the 192 NoPE coordinates on the control codec.

**Churn and cost.** Targets distant-query ranking errors. Each 64-D rotary slice costs **24 B/head/token**, identical to Cartesian 3-bit payload. Ten layers × two KV heads × 32 frequencies × five BF16 constants = **6,400 B** resident. A shared 16-entry BF16 sine/cosine table adds **64 B**. Both chips incur phase reconstruction. Spark benefits only if saved scale traffic or quality justifies it.

**Kill in 1 h.** Replay real QSA queries against keys at 1k, 8k and 32k separations. Freeze selected blocks to isolate key scoring. Compare equal-total-byte Cartesian codes. Kill if long-lag attention-winner flips or retrieval \(n_{10}\) increase.

### ASTRA-06 · Value Dividend

**Insight.** Attention can return one common value vector per page weighted by that page’s total attention mass. Spend residual codes on distinctions among values within the page.

**Algorithm.** For each sealed 64-token KV page and V head, store BF16 centroid \(c\) and 3-bit residuals \(r_i=Q(v_i-c)\). Evaluate \(o=\sum_p[c_p\sum_{i\in p}a_i+\sum_{i\in p}a_ir_i]\) over selected tokens only. Keep one open page in BF16 until sealing. Fit residual scales after rounding the stored centroid.

**Churn and cost.** Shared value bias no longer accumulates across many attended tokens. Per sealed page/head, centroid **512 B**, residual payload **6,144 B**, or **3.25 bits/value** before scales. Across ten layers and two heads, centroids add **160 B/context token** relative to 3-bit V. Open BF16 page capacity **655,360 B/sequence**. Per query, read **512 B/distinct selected page/head** if uncached. Fragmented selections particularly penalize Spark.

**Kill in 1 h.** Replay real selected lists at 32k. Compare against a direct V codec at matched bytes. Bucket by number of pages touched and attention mass per page. Kill if p99 output error stays flat or centroid traffic erases the fit advantage.

### ASTRA-07 · Four-Echo Engram

**Insight.** One fetched PLE fragment can change four convolution outputs. The best code for a fragment depends on its repeated contexts, its gate and its delayed echoes.

**Algorithm.** Collect occurrences of each sampled physical n-gram row. For four equal-length candidate codes, replace that row across **all** its calibration occurrences. Replay the complete PLE branch, including projected key/value, gate, normalization, direct path and causal convolution. Select code minimizing \(\sum_{\text{occurrences}}\sum_{j=0}^3\|\hat y_{t+j}-y_{t+j}\|^2\). Replay overlapping occurrences together. Retain ordinary packing for unseen rows. [PLE reference implementation](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

**Churn and cost.** Preserves a recurring identifier’s contribution over its whole local lifetime. Relative to the same packed table, both chips add **0 B host storage, 0 B GPU storage, 0 B per lookup**. Uses the checkpoint’s physical hashed fragments and concatenation order.

**Kill in 1 h.** Fit 4,096 recurring rows from code and tool traces. Hold out entire documents containing the same IDs. Kill if later echoes improve only on training contexts or exact identifier-copy \(n_{10}\) rises.

### ASTRA-08 · Tokenization Seams

**Insight.** Two legal token sequences can render identical bytes while driving different model states. Quantization can enlarge that existing difference enough to break tools or code.

**Algorithm.** Enumerate ordinary-token pairs \(a,b\) with identical decoded bytes and different segmentations. Exclude control tokens. Under identical left context and a fixed common suffix, record BF16 endpoint log-probability difference \(d=\log p_a-\log p_b\). Select equal-rate embedding-row codes minimizing \(\|(\log\hat p_a-\log\hat p_b)-d\|^2_{(p_a+p_b)/2}\), plus each path’s ordinary KL. Preserve the teacher’s genuine segmentation preference.

**Churn and cost.** Targets quote boundaries, indentation, Unicode and identifier splitting. Both chips add **0 B** at runtime. At 3 bpw, one changed 2,048-D embedding row still occupies **768 B** before scales. No retokenization during serving.

**Kill in 1 h.** Construct 512 byte-identical pairs from the actual tokenizer. Split by byte string, never by occurrence. Kill if held-out seam error falls without improving ordinary canonical-tokenizer prompts, or if JSON/tool \(n_{10}\) increases.

### ASTRA-09 · Query-Balanced State

**Insight.** When rounding a GDN state row, the current query supplies a direction along which rounding mistakes can cancel immediately.

**Algorithm.** For each state row, choose adjacent 4-bit grid points \(l_i,h_i\) bracketing each entry after scale selection. Represent choices by \(p_i\in[0,1]\). Pair fractional coordinates \(i,j\). Move along \(q_i(h_i-l_i)\Delta p_i+q_j(h_j-l_j)\Delta p_j=0\) to a feasible endpoint fixing at least one coordinate. Choose endpoint with smaller squared state error, deterministic tie break. Round the final fractional coordinate nearest. Handle zero query coefficients independently. Current query-dot error from the final rounding is bounded by \(\tfrac12|q_j|(h_j-l_j)\), absent clipping and arithmetic error.

**Churn and cost.** Removes most current-read rounding error. Future-query damage is the decisive risk. Store **66 B/128-D row** including one BF16 scale. Across 30 layers × 32 heads × 128 rows, **8,110,080 B/sequence** and **16,220,160 B/token** for one full read/write. Both chips face up to 127 pair eliminations per row. Count that dependency chain.

**Kill in 1 h.** Replay real 8k-token state trajectories. Compare nearest 4-bit and balanced 4-bit at identical bytes. Score present read, reads 1/16/256 tokens later, and wall time. Kill if present-error cancellation borrows more error from future reads than it removes.

### ASTRA-10 · Four-Branch Currency

**Insight.** Four HC branches can share a large common signal while carrying small, decision-critical disagreements. Uniform branch packing spends precision four times on the common signal.

**Algorithm.** At an HC storage boundary, apply normalized \(4\times4\) Walsh transform across branches, independently per hidden coordinate. Try fixed bit allocations \((6,2,2,2)\), \((3,3,3,3)\) and \((2,4,3,3)\). Assign contrast columns by held-out sensitivity measured on calibration only. Decode with inverse Walsh before the native mixer. Preserve all four branches and the checkpoint’s normalization order.

**Churn and cost.** Tests whether common mode or a particular disagreement drives answer loss. All allocations use **3,072 B** per \(4\times2048\) activation. Four BF16 scales per 256 hidden coordinates add **64 B**. One forward/inverse pair costs **32,768 adds/subtracts** plus power-of-two scaling. Both chips save traffic only at an actual materialized boundary.

**Kill in 1 h.** Substitute four consecutive HC boundaries on real traces. Compare against direct per-branch 3-bit storage with equal scales. Kill if branch-disagreement error improves but downstream Q worsens, or profiling shows no materialized buffer.

### ASTRA-11 · Across the Grain

**Insight.** A 256-D trellis can traverse output rows at fixed input coordinate. Input-major traversal is an implementation choice with consequences for correlated output error.

**Algorithm.** For complete \(256\times256\) down-projection tiles, compare \(Q_{\parallel}(W)\) and \(Q_{\perp}(W)=Q(W^\top)^\top\) under identical bit budgets. Score \(\operatorname{p99}_{x}\|(W-\hat W)x\|_\infty\). Choose orientation per tile. Decode into the original mathematical coordinates before multiplication. Preserve original input transform and reduction order in the comparison.

**Churn and cost.** Can break coherent output spikes that a mean-error metric tolerates. One orientation bit per 65,536 weights. All main routed down matrices contain **163,840 tiles**, so **20,480 B** metadata model-wide. Top-8 decode consults **640 B/token** of logical orientation bits across 40 layers. Both chips may pay a shared-memory transpose. [QTIP representation](https://arxiv.org/abs/2406.11235)

**Kill in 1 h.** Test 256 real tiles across 16 experts. Measure held-out peak-coordinate error and the transpose kernel separately. Kill if one global orientation matches adaptive choice or if p99 improvement disappears when the production input transform is enabled.

### ASTRA-12 · SwiGLU Rectangle

**Insight.** An expert can match each single-feature perturbation and still lose the interaction between two features. Code conditions and tool arguments often depend on exactly that interaction.

**Algorithm.** For expert \(f\), define \(R_f(x,u,v)=f(x+u+v)-f(x+u)-f(x+v)+f(x)\). Derive \(u,v\) from matched real hidden-state edits, cap their norms at the empirical edit median, and route all four evaluations through the same expert for calibration. Select legal gate/up codes minimizing output error plus \(\lambda\|R_f-R_{\hat f}\|^2\). Freeze down projection for attribution.

**Churn and cost.** Directly measures loss of nonlinear feature interaction. Serving on both chips adds **0 B, 0 reads, 0 FLOPs**. Calibration needs four expert forwards per rectangle per candidate.

**Kill in 1 h.** Use 1,024 rectangles and eight experts; hold out edit families. Test actual two-condition executable prompts with normal routing restored. Kill if synthetic rectangle error falls while real conjunction failures or Q stay flat.

### ASTRA-13 · Eight Survivors

**Insight.** A 3-bit block can describe *which coefficients exist* and give survivors four-bit amplitudes. Enumerative coding makes the support budget exact.

**Algorithm.** For each 16-weight group choose eight positions. Encode their lexicographic combination rank in 14 bits because \(\binom{16}{8}=12{,}870\). Store eight signed 4-bit amplitudes and two padding bits. Exactly **48 bits/group**. Start with largest magnitudes, then exchange one included/excluded index if calibration projection error falls. Compare in both native and existing transformed weight coordinates.

**Churn and cost.** Allocates levels to informative amplitudes in genuinely peaked groups. Dense or incoherence-flattened groups are likely kills. Both chips read **6 B/group**, same as packed 3-bit. A 16-bit support-mask LUT costs **25,740 B** resident. Decoder uses one lookup and eight placements per group. Declare scales separately and match them in the control.

**Kill in 1 h.** First measure energy retained by best eight entries in 100,000 real groups. Then pack one down projection per selected expert. Kill if held-out output KL loses to 3-bit QTIP, even if sparsity makes the microkernel faster.

### ASTRA-14 · Expert Siblings

**Insight.** Two experts can share weight structure even when they never fire together. Quantize their common and distinguishing components at different rates.

**Algorithm.** Within a layer, minimum-cost pair experts using sketch estimates of \(\|D_e-D_f\|_F^2\) for down matrices. Store \(M=(D_e+D_f)/2\) at 4 bits and \(A=(D_e-D_f)/2\) at 2 bits. Decode \(M+A\) or \(M-A\). Also test the reversed 2/4 allocation. Compare direct 3/3 packing. Pairing uses weights alone.

**Churn and cost.** Preserves distinctions using a separately scaled alphabet. Two matrices cost exactly **6 bits per coordinate pair**, same payload as control. Logical read for one sibling **786,432 B**, versus **393,216 B** direct. If both fire and share one decode, pair traffic equals control. One-byte mapping per expert adds **10,240 B** model-wide. Unpaired activations make this a particularly expensive Spark hypothesis.

**Kill in 1 h.** Pair one layer, pack 16 best and 16 median pairs, measure real co-activation and effective bytes. Kill if median pairs fail to improve Q or if measured quality gain is reproducible by direct packing at the same bandwidth budget.

### ASTRA-15 · Fork Ledger

**Insight.** A model can preserve every early greedy token yet reverse the likelihood ordering of two complete answers. A sequence-level margin exposes that failure before aggregate accuracy moves.

**Algorithm.** For prompt \(x\) and two fixed candidate continuations \(a,b\), compute \(m=\sum_t\log p(a_t|x,a_{<t})-\sum_t\log p(b_t|x,b_{<t})\), including EOS. Use equal-length tokenized branches for the first screen. Fit equal-rate QTIP candidates on one late projection, minimizing ordinary KL plus \([\max(0,\min(|m|,1)-\operatorname{sign}(m)\hat m)]^2\). Build pairs from independently scored valid/invalid outputs. Keep teacher-wrong cases separately.

**Churn and cost.** Penalizes quantization-induced reversals of teacher-supported answers. Both chips add **0 B and 0 operations** during inference. Calibration cost scales with the two divergent suffix lengths; shared prefix executes once.

**Kill in 1 h.** Fit on 256 branch pairs, hold out task templates, then generate freely on gold-scored prompts. Kill if branch ordering improves without reducing held-out free-generation losses, or if gains rely on favoring teacher-wrong branches.

## ASTRA-16..ASTRA-25 · TensorFold and Blackwell co-design

### ASTRA-16 · Exponent Postage

**Insight.** Protected BF16 projections may contain enough repeated exponent structure to compress **losslessly**. This buys bandwidth without reopening the quantization-quality decision.

**Algorithm.** For each 256-weight tile, split BF16 into eight sign/fraction bits and eight exponent bits. Store sign/fraction bytes verbatim. Encode exponents using a four-entry tile palette, 2-bit indices, a 256-bit exception bitmap and literal exceptional exponents. Choose shorter of raw and compressed payload. Use one 32-bit offset/tag per tile plus a terminal offset. Decode original BF16 bit patterns in registers, preserving NaNs, subnormals and accumulation order.

**Cost and roofline.** For \(e\) exceptions, payload \(\min(512,356+e)\) B/tile. Include 4 B/tile directory plus 4 B terminal. At \(e=8\), save **144 B/tile** amortized versus raw BF16. A million such tiles save **144 MB**, ideal **80.4 µs RTX / 527.5 µs Spark** per cold sweep. RTX must repay bit assembly at 300 W. Spark has 6.56× more time per byte saved.

**Kill in 1 h.** Histogram every real BF16 projection tile, weighted by actual calls. Kill before kernel work if net bytes fall under 10%. Otherwise round-trip a hot matrix bit-for-bit, time full GEMV, and kill if compressed GEMV loses to the same baseline with warm activations and cold weights.

### ASTRA-17 · Borrowed Row

**Insight.** A ready decode row and a ready prompt row can consume the same dense weight tile during one visit. Neither request needs to wait for a matching expert route.

**Algorithm.** At a dense layer, if a decode row and a prefill microbatch from another sequence are already ready at the same projection, append the decode row to the resident tile’s worklist. Load each weight tile once. Give each row its baseline \(k\)-order, arithmetic path and independent output address. Dispatch immediately when no partner exists. Keep causal state and request RNG independent.

**Cost and roofline.** For matrix payload \(W_B\), two cold traversals become one, saving **\(W_B\) B per successful rendezvous**. Two 32-bit row descriptors add **8 B**. A 2,048×2,048 BF16 matrix saves **8 MiB**, ideal **4.68 / 30.73 µs**. No added weight residency. RTX risk is tile compute time delaying decode. Spark has the larger reuse dividend.

**Kill in 1 h.** Replay real decode-plus-prefill arrival timestamps first. Kill if fewer than 5% of dense weight bytes see a ready partner. Otherwise replay matched real projections and reject on worse p95 decode latency, changed logits or lower aggregate throughput.

### ASTRA-18 · Finite SiLU

**Insight.** At a boundary where the production input and output are both BF16, unary SiLU is a function on 65,536 bit patterns. Exact evaluation can become a lookup.

**Algorithm.** Enumerate all BF16 inputs through the pinned production SiLU path on each chip. Store BF16 output bits indexed by the raw 16-bit input. Fuse lookup into the real gated multiply. Preserve FMA behavior, rounding boundaries and NaN treatment. Admit only call sites with an existing BF16 rounding boundary on both sides of SiLU.

**Cost and roofline.** Table **131,072 B/chip**. Eight routed experts × 512 neurons × 40 layers issue **163,840 lookups/token**, **327,680 B/token** logical table reads. Physical traffic depends on cache locality. Replaces the same number of SiLU evaluations. RTX wins only under measured special-function or instruction pressure. Spark loses quickly if lookup sectors miss cache.

**Kill in 1 h.** Inspect the active kernel’s actual casts first. Missing boundary kills the proposal for that path. Exhaustively compare all 65,536 outputs; then replay real gate histograms. Kill on any bit mismatch or no improvement in fused gate/up wall time.

### ASTRA-19 · Indexer Envelopes

**Insight.** The QSA indexer scores a compressed key by summing four rectified dot products. One conservative geometric bound can eliminate an entire group of keys without changing the 512 selected blocks.

**Algorithm.** Group 32 consecutive compressed keys. Store center \(c\) and upward-rounded radius \(r\ge\max_i\|k_i-c\|_2\), measured from the **stored** center. Bound every score by
\[
U=\frac1{\sqrt{128}}\sum_{h=1}^4\max(0,q_h^\top c+\|q_h\|_2r).
\]
Seed a threshold with 512 eligible, exactly scored keys. Prune only when an outward-rounded upper bound including dot-product rounding error is strictly below the exact threshold. Preserve ties, causal masks and partial groups. [Reference indexer scoring](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

**Cost and roofline.** BF16 center plus FP32 radius = **260 B/group**. Thirty-two BF16 keys cost **8,192 B**. For \(G\) eligible full groups and \(P\) fully pruned groups, net key-read saving **\(8192P-260G\) B** when seed reads are reused. Byte break-even **3.174%** pruned. RTX also needs enough surviving independent groups for occupancy. Spark benefits earlier in elapsed time.

**Kill in 1 h.** Replay 10,000 real queries at 32k and 128k. Compare every selected ID and tie position. Kill on one mismatch, under 10% full-group pruning, or bound computation costing more than skipped scoring.

### ASTRA-20 · Shared-Prefix KV Mailbox

**Insight.** Concurrent agents using the same cached prefix can select the same physical KV block at different attention-list positions. Fetch the block once while preserving each request’s arithmetic order.

**Algorithm.** For a small window of four selected-block slots per request, group identical physical block addresses across requests sharing immutable prefix pages. Load one block into CTA shared memory. Each consumer reads it in its original slot order. Carry straddling matches into the next window only if doing so preserves baseline reduction order. Private suffix pages have distinct identities.

**Cost and roofline.** Four-token BF16 KV block with two KV heads × 256 dimensions = **8,192 B**. For \(R\) references to \(U\) unique blocks, ideal saving **\(8192(R-U)\) B** before cache effects. One resident block costs **8 KiB shared memory/CTA**. Four address slots × \(B\) requests cost **\(32B\) B** for 64-bit addresses. Duplicate hits already served by L2 have little DRAM value on either chip.

**Kill in 1 h.** Capture actual selected physical addresses from 2–3 agents sharing a 32k prefix. Compute window-local duplicate rate and baseline DRAM misses. Kill if fewer than 5% of physical KV bytes are avoidable. Otherwise replay real attention and apply S, including bitwise output comparison.

### ASTRA-21 · Rewind Strip

**Insight.** Branching conversations need recoverable GDN states at many prefix boundaries. A sparse snapshot plus a short tape of actual update operands can reconstruct a boundary without rerunning all model projections.

**Algorithm.** Every 64 tokens, snapshot native GDN state. Between snapshots store post-normalization \(k\), \(v\), decay and update coefficients at their exact consumed precision. To fork at offset \(j\), replay \(j\le63\) updates independently per layer from the snapshot, in native order. Preserve KV references, convolution rings, PLE tails, positions and other cache-owned metadata at their own boundaries.

**Cost and roofline.** With FP32 operands, tape costs \(30\cdot4(16\cdot128+32\cdot128+2\cdot32)=\mathbf{744,960\ B/token}\). GDN-only storage per 64-token interval **110,591,?** is unnecessary to estimate: exact charge is **\(62,914,560+64\cdot744,960=110,592,000\) B**. Dense per-token snapshots would cost **4,026,531,840 B**. Against ordinary sparse snapshots, this adds tape bytes and saves projection replay. Spark pays heavily for unused tape. Admit on observed fork density.

**Kill in 1 h.** Fork 128 real prefixes at random offsets within stored intervals. Compare every state bit and subsequent logits. Replay measured branch arrivals against ordinary checkpoint-plus-prefill. Kill on mismatch, peak over budget, or lower completed branch tokens/s after charging tape writes.

### ASTRA-22 · Tail Exchange

**Insight.** Ragged MoE prefill leaves some expert CTAs finishing long after others. Exchange independent **output rectangles** among workers while keeping each output dot product owned by one worker.

**Algorithm.** After actual routing, partition each expert’s output into rectangles of 16 assigned tokens × 64 output channels. Order rectangles by descending valid row count. Persistent CTAs consume fixed-size chunks from a device queue. Each CTA executes full original \(k\)-order for its outputs. No split-\(k\) merge, route prediction or cross-request waiting. For very short queues use the existing kernel.

**Cost and roofline.** For \(J\) rectangles, 32-bit packed rectangle IDs plus one counter cost **\(4J+4\) B** resident and **\(8J\) B** descriptor write/read traffic, plus atomic transactions. Weight payload is identical; tile rereads must be counted. For \(J=4096\), descriptors cost **32 KiB traffic**. RTX target is the underfilled final wave across 188 SMs. On Spark queue contention and weight locality set break-even.

**Kill in 1 h.** Capture actual per-expert token counts at 256–2,048 prompt rows. Replay fixed scheduling, queue scheduling and an oracle rectangle schedule on identical weights. Kill if the oracle itself recovers under 5% kernel time, or queueing destroys that gain.

### ASTRA-23 · Trellis Census

**Insight.** A computed QTIP reconstruction value depends on decoder state. If multiple warp lanes request the same state, one lane can compute the value and broadcast it.

**Algorithm.** At each decoder step form a key containing **all** inputs determining the raw reconstruction value. Apply warp match on this key. Lowest active lane in each equal-key group executes the reconstruction function. Shuffle the result to peers, then apply lane-specific signs/scales. Specialize only at sites using computed reconstruction. Retain direct path for high-diversity warps.

**Cost and roofline.** For 32 active lanes and \(U\) distinct keys, **\(32-U\) lane evaluations** avoided. Weight traffic and persistent storage delta **0 B**. Add one match, leader election and shuffle per step. Predication alone may leave issued warp instructions unchanged; a win requires reduced serialized work, repeated table transactions or a cheaper compact-leader execution. High collision counts alone prove nothing.

**Kill in 1 h.** Histogram exact decoder keys on real packed experts before coding. Then compare direct and grouped decode with issued instructions, stalls, lookup sectors and elapsed time on both chips. Kill if \(U\) stays near 32 or matching fails to shorten the warp’s critical path.

### ASTRA-24 · Engram Receipt

**Insight.** Prefill knows every n-gram lookup ID after tokenization. Repeated physical IDs within one microbatch need only one host-table read, even when each appears at a different position or head.

**Algorithm.** Build physical IDs on device using native offsets, EOS boundaries and padding. Sort `(physical_id, original_slot)`, unique consecutive IDs, fetch each distinct fragment once, scatter to original slots, then run ordinary PLE. Use bounded microbatches. No future-token prediction, persistent hot cache or host synchronization.

**Cost and roofline.** Let fragment size be \(F\) B from checkpoint shape, \(N\) references and \(U\) unique IDs. Avoid **\((N-U)F\) B** of host-table payload. Two 32-bit key/slot ping-pong arrays cost **\(16N\) B**, plus **\(UF\) B** unique-fragment staging and sorter scratch. For \(N=16,384,\ U=8,192,\ F=256\), avoid **2 MiB** of table reads for **256 KiB** sort arrays and **2 MiB** staging. RTX savings occur on the measured host link. Spark savings occur on shared LPDDR and compete with sort traffic.

**Kill in 1 h.** Replay code, natural language and repeated JSON separately. Count actual physical ID duplicates and actual PCIe/LPDDR bytes, including sorting and scatter. Kill if gains occur only on repeated synthetic strings or if cold-prefill throughput declines on either chip.

### ASTRA-25 · Grammar Row Union

**Insight.** Concurrent structured-output requests often admit small, overlapping sets of vocabulary tokens. The exact target head can score the union of legal rows once per weight load.

**Algorithm.** For each ready request \(b\), obtain exact legal ordinary-token and EOS set \(A_b\) from its grammar state. Build \(U=\bigcup_b A_b\). Stream head rows in canonical vocabulary order. Evaluate row \(v\) only for requests with \(v\in A_b\). Apply the same per-token transformations, tie rules and masked sampler as baseline. Use a full-head path when a processor needs the unmasked distribution or when full raw logits are requested.

**Cost and roofline.** At 3 bpw and hidden size 2,048, head payload **768 B/row**. Dense batch sweep **190,709,760 B**. For \(|U|=4096\), read **3,145,728 B** before metadata, saving **187,564,032 B**, ideal **104.7 µs RTX / 687.0 µs Spark** per cold sweep. One full vocabulary bitset costs **31,040 B/request**. Charge grammar construction, sparse-row gather transactions and sampled normalization.

**Kill in 1 h.** Capture real tool-call grammar states, including free strings, escaped Unicode, numbers and EOS. Compare legal logits, sampled tokens and RNG consumption against full-head masked sampling. Kill on one semantic mismatch or if time-weighted union size and gather inefficiency erase the end-to-end gain. Open-string states are the decisive workload.