# Wave 10

**`1x` first.** Decode hurdle is `>606.84 / >119.8 tok/s` on `sm_120 / sm_121`. Against `303.45 / 65.85`, that takes `>2.000× / >1.819×`. First experiment worth GPU time is **W10-Z01**. It can test whether FP4 scale-group membership explains Spark’s two lost Hard-20 answers while preserving P1-B0’s instruction count.

All 14 entries are untested hypotheses. Numerical gains are conditional design points. Mechanisms screened against supplied exclusions, 36 local Wave 1–9 dossiers, three 50-idea ledgers, and local frontier writeups. No new silicon measurements.

**Budget conventions.** Rates and byte budgets use `sm_120 / sm_121` order. Every experiment has a `300.00 W` Max-Q board limit and a `140 W` GB10 SoC design budget. Record sampled maximum, mean, and joules per committed token. Record Spark wall power separately. `140 W` is NVIDIA’s CPU-plus-GPU SoC TDP. All timings include transfers, rejected work, and synchronization. [NVIDIA GB10 hardware specifications](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

**Kill-test convention.** Times below are elapsed GPU screens per chip with inputs and prototype prepared. Stop at deadline. A component screen can reject a proposal or earn an integrated run. A promotion requires pinned-seed A-B-B-A, matched prompt and generation lengths, cold-prefill accounting, and the stated end-to-end gates. Code and prose score separately.

## 1. Four universal wildcard moonshots

All four use one ordinary token stream and a CPU checker. Added GPU weight traffic, auxiliary KV, and checker FLOPs are **zero** on both chips. One completion per problem, identical token cap for control. `1x ≥0.98×` matched raw decode is the common floor, equivalent to `297.38 / 64.53 tok/s` against the supplied FP8 code controls. Task gain means **verified correct answers per elapsed second**, including checking. Each mechanism works through text I/O on dense and MoE models.

### W10-U01 · Prove impossibility by generating a polynomial identity

**Hook.** An impossible puzzle can take thousands of reasoning tokens. Sometimes its contradiction fits in six polynomial multipliers.

**Mechanism.** Encode Boolean constraints as \(f_i(x)=0\) over \(\mathbb F_2\), including \(x_j^2+x_j=0\). Model emits sparse \(g_i\) satisfying \(\sum_i g_i f_i=1\). Checker multiplies monomials and XORs identical coefficients. Constant one proves impossibility. For satisfiable instances, require an assignment and evaluate every original constraint. Generate mixed instances from independently validated encodings.

**`1x` and budget.** Raw floor above. Design point `192→96` generated tokens at equal solved count gives `2.00×` before checker cost. Cap each side at 64 active multipliers, eight monomials per multiplier and per constraint, `4,096` term products, 32 variables, `128 KiB` CPU scratch. Degree explosion kills the advantage.

**18-minute kill.** Run 32 unseen constraint systems, half satisfiable, against direct reasoning. Require `≥1.5×` verified answers/s, at least control’s solved count, zero accepted false certificates, and rejection of all 32 one-term corruptions selected to break the identity.

### W10-U02 · Recover preferences from choices, or exhibit the cycle that disproves them

**Hook.** Give the model purchase histories or resource choices. Ask for a compact witness that a single utility function could have generated every decision.

**Mechanism.** For rational prices \(p_t\) and chosen bundles \(x_t\), model emits rational \(u_t,\lambda_t>0\) satisfying Afriat’s inequalities
\[
u_s\le u_t+\lambda_t p_t^\top(x_s-x_t)\quad\forall s,t.
\]
Recover utility \(U(x)=\min_t[u_t+\lambda_t p_t^\top(x-x_t)]\). An inconsistency witness is a revealed-preference cycle of affordable alternatives with at least one strict edge. Model chooses certificate and supplies its coefficients or cycle. Checker only evaluates it.

**`1x` and budget.** Raw floor above. Target `1.5×` verified decisions/s. For 32 observations and eight goods, at most `8,192` rational coordinate products and `1,024` inequalities. Cap integer operands at 64 bits, use checked wide intermediates, allow `128 KiB` host scratch. Count oversized witnesses as failures.

**20-minute kill.** Use 40 unseen histories, including ties and a single strict edge hidden in long cycles. Require `≥36/40`, `≥1.5×` control verified decisions/s, zero false certificates. Replay with observation order shuffled. Any verdict change kills.

### W10-U03 · Count mutually avoiding histories with one determinant

**Hook.** A model asked to count several routes often enumerates them independently and double-counts collisions. Let it identify when colliding route families cancel in pairs.

**Mechanism.** Model maps a constrained routing problem to a directed acyclic graph with ordered sources \(s_i\) and sinks \(t_j\). Compute \(M_{ij}=\#\mathrm{paths}(s_i,t_j)\) by integer DP. The Lindström–Gessel–Viennot determinant counts vertex-disjoint identity-paired families when endpoints are nonpermutable. Require a checkable planar embedding with compatible boundary order and a validated mapping from problem constraints. Reject crossed or ambiguous endpoint order.

**`1x` and budget.** Raw floor above. Target `2×` verified counts/s. At four pairs, 256 vertices, 1,024 edges, charge `≤4,096` path-count additions plus a `4×4` fraction-free determinant. `256 KiB` host cap including wide integers. Cap integer size at 256 bits.

**20-minute kill.** Test 32 held-out routing stories, eight with deliberately invalid determinant shortcuts. Compare counts with exhaustive enumeration on small cases. Require `≥22/24` valid cases, `8/8` invalid shortcuts rejected, `≥1.5×` verified counts/s. Charge graph generation tokens.

### W10-U04 · Make the model discover the minimum conversation two agents need

**Hook.** Two parties each know half an input. Generate a decision protocol and a lower bound proving how many bits they must exchange.

**Mechanism.** For Boolean task matrix \(F(x,y)\), model emits a binary protocol tree. At each node one party partitions its own remaining inputs. Checker propagates rectangles \(X\times Y\) and requires every leaf monochromatic. Model also supplies a same-output fooling set \(S\). For every distinct pair in \(S\), at least one crossed input must change output. If tree depth is \(\lceil\log_2|S|\rceil\), protocol is optimal.

**`1x` and budget.** Raw floor above. Target `1.4×` verified optimal protocols/s. A `32×32` Boolean matrix takes `128 B`. Cap tree at 127 nodes, checker at `64 KiB`, work at `127×1,024` bit tests plus 496 fooling-set pairs. Single model forward stream throughout.

**22-minute kill.** Use 24 unseen matrices with independently known optima and tight fooling bounds, permuting rows and columns after construction. Require `≥18/24` certified optima, `≥1.4×` control verified optima/s, zero false lower bounds.

## 2. Two radical quantization and ultra-small sizing moonshots

**Graduation for both.** Beat `98.15%` same-top-token and `0.0151` full-vocabulary KL on matched EXL3 slices. Separately exceed both GSQ-RCO’s `84.59` three-task mean and `0.996×84.97 = 84.63012` under matched AIME25, GPQA-Diamond and LCB v6 settings. Report individual tasks, paired uncertainty, decoding budget, and host backing. The two percentages measure different outcomes. Use `32,212,254,720` routed weights and the approximately `34.53B` GSQ comparison denominator. Include resident PLE pages in peak memory, particularly on UMA. [GSQ-RCO evaluation protocol](https://github.com/IST-DASLab/GSQ-RCO-eval) · [Qwen architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)

### W10-Q01 · One bit per site, four neighboring bits per weight

**Hook.** Spend one stored bit on a weight site, then let adjacent weights read overlapping groups of four bits. Test whether joint reconstruction beats independent low-bit rounding.

**Mechanism.** A `16×16` toroidal tile stores 256 latent bits \(b_{ij}\). For each site form
\[
c_{ij}=b_{ij}+2b_{i+1,j}+4b_{i,j+1}+8b_{i+1,j+1},\qquad
\hat W_{ij}=sT_h[c_{ij}].
\]
Learn 16 signed, 16-entry tables per projection class. Fit bits by four-color coordinate descent against \(\|(W-\hat W)X\|_F^2\). A bit flip changes exactly four reconstructed weights. Warp shifts form indices. A projection’s FP16 tables occupy `512 B`. This is a new requantization alphabet.

**`1x` and budget.** Target DFlash2 code `310 / 70 tok/s`. Tile occupies `32 B` bits, `2 B` scale, `2 B` table ID and padding. Exactly `1.125` routed bpw, `4.21875 GiB` routed, `135 MiB` routed payload per plain token. With other comparison weights and tables capped at `1.75 GiB`, total is `1.48483 bpw`. Leaves `2.03125 GiB` for runtime, draft, KV and resident host pages inside `8 GiB` at 1K. About `2.01 GFLOP` routed MACs/token plus four-bit index assembly, one lookup and one scale multiplication per weight.

**24-minute kill.** Fit 4,096 real tiles stratified across gate/up/down and layer depth. Compare against production EXL3 on identical held-out routed activations. Pass only if weighted output MSE is at most control on each projection family, packed GEMV sustains the matched control’s output rows/s, and measured fixed residency fits the `8 GiB` arithmetic. Failure of any one kills the 8 GiB claim.

### W10-Q02 · Spend sign bits independently, inherit magnitudes down a shallow tree

**Hook.** Neighboring rows may disagree on nearly every sign yet share most of their magnitude pattern. Make each row pay only for the magnitudes it changes.

**Mechanism.** In a `16×64` tile, store independent signs and a root vector of 64 two-bit magnitudes. Each of 15 child rows names an earlier parent and replaces eight magnitudes using `(6-bit column, 2-bit level)` records. Encoder selects a depth-`≤3` tree and exceptions minimizing activation-weighted reconstruction loss. Decoder resolves three warp-local inheritance stages. A change in one inherited magnitude can serve multiple descendants.

**`1x` and budget.** Target DFlash2 code `315 / 72 tok/s`. Tile costs `1,024+128+15(4+8×8)=2,172 bits`. Scale and alignment bring stride to `288 B`, exactly `2.25` routed bpw, `8.4375 GiB` routed, `270 MiB` routed payload/plain token. Cap other comparison weights/tables at `1.60 GiB`, yielding `2.49700 bpw`. Remaining `5.9625 GiB` inside `16 GiB` covers draft, KV, runtime and resident host pages at 16K. Routed MACs `2.01 GFLOP/token`. Charge scatter/shuffle reconstruction and `≤2 KiB` temporary storage per tile.

**25-minute kill.** On 8,192 disjoint real tiles, first allow unrestricted parent search and optimal eight replacements under diagonal calibration weights. Kill if even this optimistic fit loses to EXL3 on held-out output MSE by `>5%`. Then enforce depth three and actual packing. Pass at `≤1.00×` control held-out MSE, `≥1.00×` packed GEMV throughput on both chips, and measured `≤16 GiB` projected peak using real fixed allocations.

## 3. Two failed-run rescues

### W10-Z01 · Rewire which GDN channels share an FP4 scale

**Hook.** P1-B0 already has the desired Spark speed. Test whether two lost answers arise because a large channel repeatedly sets the 16-lane FP4 scale for fifteen unrelated small channels.

**Mechanism.** Within each GDN value head, choose one offline permutation \(P\). Jointly permute the value-state coordinate, corresponding gate/norm parameters and output-projection columns. Before quantization, \((WP^\top)(Px)=Wx\). Fit a partition into 16-channel scale groups minimizing
\[
\sum_t\|W x_t-Q_4(WP^\top)Q_4(Px_t)\|_2^2
\]
with actual P1-B0 operand casts and calibration traces. Include upstream MXFP8 regrouping in replay. Bake permutations into tensor packing and state coordinates. Physical runtime gather fails the zero-overhead premise.

**`1x` and budget.** Spark target `≥73.16 tok/s`, `19/20`, `C4 ≥228.9`. Max-Q transfer gate `≥0.99×` its own matched P1-B0 C1. Added serving weights, traffic and FLOPs `0`; packer permutation ledger `30×32×128 B = 120 KiB` using byte indices within heads. Preserve FP4 MMA shape. Full-precision conjugacy is exact algebraically. Quantized outputs need measurement.

**26-minute kill.** First verify the coordinate change on native-precision captured states. Compare identity, random within-head permutation, and learned partition on disjoint prompts. Require Spark `≥73.16` A-B-B-A, `19/20` with both lost items restored, no previously passing item lost, `6/6+6/6` restart checks. Kill if random grouping matches learned grouping on held-out projection error or if packing introduces a gather.

### W10-Z02 · Let later queries repair earlier four-bit values

**Hook.** A cache writer quantizes a value before seeing which future queries will read it. Keep a short native shadow, observe those reads, then revise the existing four-bit codes once.

**Mechanism.** Retain native K/V for each new 128-token block through the next 32 queries. For those queries compute production attention weights \(\hat A\), old-cache contribution \(C\), and shadow outputs \(Y^\star\) obtained by replacing only the pending block with native K/V. Refit **V codes only** on the existing FWHT-16 grid:
\[
V'=\arg\min_{V'\in\mathcal Q_{\rm seal}}\|\hat A V'+C-Y^\star\|_F^2.
\]
Use one bounded coordinate sweep. Commit at a block boundary after all fitting queries complete. This lets value codes compensate for observed key-induced mass error. Fit and score future query windows separately.

**`1x` and budget.** At 262K target Max-Q `≥219.22 tok/s` (`98%` of `223.69`), Spark `≥0.98×` matched sealkv3. Target `19/20`. Charge two overlapping 160-token native windows at `10,240 B/token`, `3.125 MiB/stream`. Cap total extra allocation at `64 MiB` for C4, giving `≤22.843 GiB` from `22.78`. Four dense-equivalent contractions across ten layers and 16 query heads cost `≤10.49 MFLOP/token` amortized; charge score normalization, code search and actual DRAM separately.

**27-minute kill.** Compare ordinary FWHT, identical delayed rewrite with shuffled queries, and true causal rewrite. Require `≥25%` lower output MSE on the **following** 32 queries, `≥98%` C1, `≤24 GiB` C4@262K, and all three missing Hard-20 answers restored with no new loss. Kill if gain exists only on queries used for fitting.

## 4. Two decode speed moonshots

Both use `flashnext + DFlash2` with native FP8 or EXL3 target verification. One proposed continuation per request. Greedy exactness is relative to plain decoding of the **same target checkpoint**. Report sampled results separately. Secondary design gates `C8 ≥1,300` Max-Q and `C4 ≥229` Spark.

### W10-D01 · Couple draft slots with an invertible discrete flow

**Hook.** Eight individually plausible draft tokens can form an implausible sentence. Learn a reversible map from independent slot ranks to a jointly plausible block before paying for verification.

**Mechanism.** Freeze eight DFlash2 top-eight candidate lists. Split slot ranks into odd/even vectors \(u,v\in\mathbb Z_8^4\). Apply two additive couplings:
\[
v'=v+f(u,h)\pmod8,\qquad u'=u+g(v',h)\pmod8.
\]
Here \(h\) is the existing draft context. Train categorical base ranks by inverse-mapping teacher blocks, then optimize the greedy base choice for accepted-prefix length. Verify exactly one resulting sequence. First measure the oracle ceiling imposed by teacher tokens missing from slot lists.

**`1x` and budget.** `6.2` committed tokens per `10 / 50 ms` round gives **`620 / 124 tok/s`**. At most `10 / 9 GB` measured DRAM per round and `85 GFLOP` total. Two `256→128→32` conditioners cost `147,456` MAC-equivalent FLOPs per paired evaluation counting two FLOPs/MAC, with `144 KiB` FP16 weights before biases. Budget `≤1 MiB` extra persistent memory including feature projection. Charge top-eight extraction and actual projection time.

**25-minute kill.** Replay 512 held-out rounds per workload. Kill immediately if the top-eight oracle, divided by measured verifier-plus-drafter time, misses either absolute hurdle. Compare flow with independent calibrated slot heads of equal parameter count. Pass only at measured `>606.84 / >119.8` on code **and** prose, identical greedy SHAs, and secondary concurrency gates.

### W10-D02 · Predict which draft slots are wrong using four parity bits

**Hook.** The drafter may recognize a pattern of errors across a phrase even when it cannot locate each error independently. Ask it four global questions about the eight top-two decisions.

**Mechanism.** Let \(e_i=1\) select the second candidate at slot \(i\). Pick a full-rank \(H\in\mathbb F_2^{4\times8}\) on training data. Four auxiliary logits predict \(He\) from pooled draft features. Score all 256 masks by
\[
s(e)=\sum_i\log p_i(e_i)+\beta\sum_j\log r_j((He)_j).
\]
Normalize the scores. Choose the candidate prefix path maximizing expected committed length, \(\sum_{k=1}^8P(E_{1:k}=e_{1:k})\). Train a separate out-of-list stop probability per slot. One native verifier call. Parity predictions never authorize a commit.

**`1x` and budget.** `5.5` commits per `8.8 / 44 ms` gives **`625 / 125 tok/s`**. `≤9 / 8 GB` DRAM and `≤75 GFLOP` total per round. Four parity logits from 256 features cost `2,048 FLOPs`. Enumeration costs `3,072` score terms plus a 511-node prefix reduction. Mask/parity LUT `256 B`, extra persistent and temporary memory `≤32 KiB` with existing pooled features.

**23-minute kill.** Compute a perfect-top-two oracle using **measured full round time**. If its speed misses either hurdle, stop before training. Otherwise compare learned parity, shuffled parity, and \(\beta=0\) over 1,024 disjoint rounds. Require measured `>606.84 / >119.8` on both workloads, zero greedy SHA differences, and secondary concurrency gates. Kill if parity improves suffix prediction without increasing commits per second.

## 5. Two prefill speed moonshots

Both target **uncached** prefill. Use chip-local controls, measured eligible wall fraction \(f\), measured eligible-kernel speedup \(r\), and extra wall fraction \(o\). Projection is \(P'=P/(1-f+f/r+o)\). Native GDN state transition, initial state and full token horizon remain in both experiments. Neither budget assumes decay from `p90(alpha)≥0.9991`.

### W10-P01 · Distill dense prompt tiles into diagonal-scaled circular convolutions

**Hook.** Replace a prompt-only dense projection by an FFT convolution whose coefficients vary across input and output channels. The same structured operator can have full matrix rank.

**Mechanism.** For each eligible `256×256` linear tile, fit
\[
W\approx D(a)\,F^{-1}D(\hat c)F\,D(b)
\]
against routed calibration activations, with conjugate-symmetric \(\hat c\). Execute batched FFTs on real routed prompt rows. Accumulate tile outputs before native nonlinearity. Keep native weights for decode. Fit gate, up, down and dense projections separately, admitting tiles only on held-out error.

**`1x` and budget.** Decode target `≥0.99×` matched C1. At \(f=.65,r=3,o=.015\), cold PF design point **`22,525 / 7,609 tok/s`** from `13,102 / 4,426`. One complex-FFT accounting bound is `22,784 FLOPs/row/tile` versus `131,072` dense. Two FP16 diagonals plus full complex-FP16 spectrum cost `2,048 B/tile` versus `65,536 B` FP8. Cap prompt-only weights at `2 GiB`, FFT scratch at `128 MiB`. Data movement through FFT stages is the principal speed risk.

**26-minute kill.** Fit three separated layers. Time complete dispatch, transforms and accumulation on measured per-expert row counts. Kill if observed eligible fraction and timed kernels cannot clear `22,100 / 6,839`. Pass screen only with held-out downstream KL increase `≤0.002`, GDN state relative RMS `≤0.01` at 32K, and zero new pinned hard-prefix flips. Graduation requires actual cold PF32K on Max-Q and matched cold Spark PF.

### W10-P02 · Execute prompt projections as four Boolean matrix products

**Hook.** Use population-count matrix multiplication for ordinary signed dot products. The wager is that four binary contractions plus scaling beat the entire FP8 grouped-GEMM path on actual prompt shapes.

**Mechanism.** Quantize operands to signed two-bit planes \(w=w_0-2w_1,\ x=x_0-2x_1\), scaled per 128 input channels. Exact integer block product is \(C_{00}-2C_{01}-2C_{10}+4C_{11}\), with \(C_{ij}=\mathrm{popcount}(w_i\land x_j)\) summed along the inner dimension. Fuse activation packing and scale application. Compile and inspect native binary MMA separately on `sm_120` and `sm_121`. [NVIDIA PTX single-bit MMA semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

**`1x` and budget.** Decode target `≥0.99×` matched C1. At \(f=.70,r=2.5,o=.01\), cold PF **`22,207 / 7,502 tok/s`**. Each 128-weight group uses `32 B` planes plus `2 B` scale. Each output/group costs four 128-bit Boolean dot products, three weighted integer combines and one scaled accumulation. A `128×128` operand tile occupies `4,352 B` including 128 scales. Cap additional packed weights at `9 GiB`, scratch at `64 MiB`. Include resident native decode weights in peak.

**24-minute kill.** First disassemble and time actual grouped shapes. Kill on software emulation or inadequate measured whole-engine ceiling. Then substitute three real layers and test held-out code, prose and math activations. Require projected PF above both hurdles, downstream KL increase `≤0.002`, 32K GDN relative RMS `≤0.01`, zero new hard-prefix flips. Binary throughput without the two-bit quality gate earns no pass.

## 6. Two extreme-context and lossless-recall moonshots

### W10-C01 · Identify the causal path from a four-bit cache write to a wrong answer

**Hook.** FWHT-16 can pass a 255K needle and still lose three Hard-20 answers. Determine whether each failure starts with changed key scores, changed values, or feedback through later queries. A remedy depends on which intervention actually restores the answer.

**Mechanism.** Pair native and seal runs at identical teacher-forced prefixes. At the first damaged answer margin, capture the ten QSA layers. Replay interventions over three binary switches: native/seal K, native/seal V, frozen-native/live downstream queries. Log selected block IDs independently. For answer margin \(m\), compute the exact key–value interaction at fixed query mode,
\[
I_{KV}=m_{11}-m_{10}-m_{01}+m_{00}.
\]
The difference between frozen-query and live-query interventions measures feedback under that replay protocol. Validate causation by substituting the smallest implicated layer/window into a **free-running** failed case. Include equal-byte random-window and reversed substitutions.

**`1x` and budget.** Production target `≥223.69 tok/s` Max-Q at 262K and `≥1.00×` chip-local control on Spark because instrumentation is replay-only. Desired diagnostic gain is a sufficient rescue for `3/3` lost answers. A 256-token native FP8 intervention across all QSA layers is `2.5 MiB`; C4 adds `10 MiB` if retained, inside `22.80 GiB` from the cited baseline. Eight replays of one 256-query, 2,048-key layer with 16 heads and 256 dimensions cost up to `68.72 GFLOP` for QK and AV combined. Stream snapshots from host and charge all bytes.

**28-minute kill.** Use the three lost items plus three matched passing items. Require the predicted native substitution to restore `3/3` failures in free generation, damage `0/3` controls, and outperform equal-byte random substitutions. Repeat from fresh process. A margin recovery under frozen queries alone fails. This screen identifies a cause; a deployable `19/20` fix still needs an online rule for choosing the window.

### W10-C02 · Retrieve a needle from its ordering pattern after every literal changes

**Hook.** Ask for the payload following a sequence of readings whose calibration changed. The clue and the original can share **zero numbers** while preserving the same order and ties.

**Mechanism.** Store exact token tape, parsed scalar ranks, and offsets. For each clue position \(j\), precompute three earlier witnesses when present: equal value, greatest strictly smaller value, least strictly greater value. At candidate start \(i\), check equality or strict inequalities against those witnesses. Induction on \(j\) proves that surviving windows have exactly the clue’s weak order. GPU assigns one start per lane. Return all matching offsets, reread exact payload bytes, and surface ambiguity. Supports previously unseen clues after ingestion.

**`1x` and budget.** Target `≥0.99×` short-context decode C1 after retrieval on both chips. At `8,388,608` scalar records, three uint32 arrays take `96 MiB` for ranks, offsets and an equally long token tape. For longer tokenizations charge actual tape at `4 B/token`; payload bytes are separate. A 32-item clue needs `≤96` witness comparisons/start, zero floating FLOPs. Worst-case uncached comparison reads approach `6 GiB/query` with two 32-bit reads per comparison. Target `≤20 / 80 ms` query latency including exact payload fetch. Cap retrieval scratch at `32 MiB`. Exactness applies to this retrieval predicate and payload, independent of native positional range.

**18-minute kill.** Plant 64 needles across an 8M-token tape. Apply independent strictly increasing recalibrations, introduce repeated values, and add decoys that violate only the last comparison. Include eight genuinely ambiguous queries. Require every exact offset set and payload SHA to match exhaustive CPU reference, `8/8` ambiguities reported, and p95 latency `≤20 / 80 ms`. Kill on any false unique answer, even when returned payload happens to match.