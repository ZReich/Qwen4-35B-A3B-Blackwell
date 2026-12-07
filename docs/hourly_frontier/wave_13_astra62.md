## 1. Four universal wildcards

**`1x` first.** `sm_120` has measured `311.33–312.20 tok/s` before fixed `noteVerify`. The supplied `325–330` is a projection. Spark B5 has measured `69.05 tok/s` in FP8. M4C needs its own EXL3 control. At `606.84 / 119.8 tok/s`, peak bandwidth allows just **`2.953 / 2.279 GB` of total DRAM traffic per committed token**. Drafts, rejected rows, state, and cache misses all spend that budget.

**Experiment contract.** Fourteen unmeasured proposals. Mechanisms screened against supplied exclusions and local wave dossiers. Truncated exclusions limit any absolute novelty claim. Paired numbers below use `sm_120 / sm_121` order. Every GPU test has a **`≤300.00 W` measured board-power gate** on Max-Q. Spark budget is **matched-control peak system power `+3 W`**, measured at the same meter, with joules per completed task or token reported. GB10’s published `140 W` is SoC TDP. Tests start from resident controls and prepared fixtures, include candidate execution, and expire without a pass if unfinished. Final speed claims require pinned-seed A-B-B-A. [NVIDIA DGX Spark hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

### W13-U01 · Let the model discover a permutation machine

**Hook.** A model solving a rearrangement puzzle can spend thousands of tokens listing moves. Have it identify which physical moves act as permutations. A group algorithm can then construct the entire move sequence or prove the target unreachable.

**Mechanism.** Model emits a grounded map from legal, reversible moves to generators \(g_1,\ldots,g_k\in S_n\). Check every map against the supplied transition rules. Build a stabilizer chain \(G_i=\operatorname{Stab}_{G_{i-1}}(b_i)\), retaining generator words on transversal edges. Sift target permutation \(\pi\) down the chain. A missing orbit image proves nonmembership. Successful sifting yields a word whose original moves are replayed. Enable only when move legality is state-independent on the declared domain. One model trajectory.

**`1x` and budget.** Raw decode `1.00×` control on both chips. Design point `384→96` generated tokens per solved instance, `4.00×` fewer model tokens. At \(n\le64,k\le16\), cap host workspace at `4 MiB`, checker at `20 ms`, GPU additions at `0 B / 0 FLOP`. Charge expanded witness delivery if the task requires every move printed.

**18-minute kill.** Run 32 held-out text-described machines, including eight unreachable targets and eight with state-dependent decoy moves. Pass at `≥28/32` correct, zero invalid witnesses, `≥2×` verified answers/J versus direct generation. Include deterministic parsing plus the same solver as a control.

### W13-U02 · Compile uncertainty once, answer every counterfactual

**Hook.** For diagnosis and evidence questions, generate one probabilistic model whose consequences can be recomputed after any observation changes. This buys more answers from one decode without opening another MoE stream.

**Mechanism.** Model maps source statements to Boolean factors with rational weights and source IDs. Compile into a smooth deterministic decomposable circuit. At AND nodes multiply child masses on disjoint variable sets. At deterministic OR nodes sum disjoint child masses. For evidence \(e\), return \(P(h\mid e)=Z(h\land e)/Z(e)\), explicitly handling \(Z(e)=0\). Verify the translation against source constraints and independently enumerate small cases. Reuse circuit across follow-ups. [Darwiche and Marquis](https://arxiv.org/abs/1106.1819)

**`1x` and budget.** Raw `1.00× / 1.00×`. Eight 128-token answers versus one 192-token model plus eight 8-token answers gives `1,024→256` tokens, `4.00×` fewer. Cap circuit at `16,384` nodes, host memory including rational arithmetic at `4 MiB`, compile at `100 ms`, GPU additions at `0 B / 0 FLOP`.

**22-minute kill.** Sixteen unseen cases, eight evidence changes each, adversarial negations and impossible evidence included. Pass at `≥124/128` correct probabilities, zero silently accepted mistranslations on planted traps, `≥2×` correct answers/J. Charge compilation failures and retries.

### W13-U03 · Optimize over every stable assignment with one model call

**Hook.** An allocation can look locally fair while a different stable allocation benefits many more participants. Let the model extract preferences and costs, then optimize across the entire family of stable assignments.

**Mechanism.** For strict, complete, two-sided preferences, construct proposer-optimal matching \(M_0\) and rotation precedence graph. Eliminating rotation \(\rho\) changes declared additive cost by \(\Delta_\rho\). Minimize
\[
c(M_0)+\sum_\rho \Delta_\rho x_\rho,\qquad x_\rho\le x_\pi\quad(\pi\prec\rho),\quad x_\rho\in\{0,1\}.
\]
Solve minimum closure by cut, replay selected rotations, check every possible blocking pair. Preserve ties or incomplete lists as explicit unsupported cases in this pilot. [Irving, Leather and Gusfield](https://doi.org/10.1145/28869.28871)

**`1x` and budget.** Raw `1.00× / 1.00×`. Target `512→128` generated tokens on narrative scheduling cases with machine-readable output. For \(n\le32\), validation takes at most `1,024` blocking-pair checks. Cap graph and solver at `2 MiB` host and `25 ms`. Added GPU memory, traffic and FLOPs all zero.

**20-minute kill.** Twenty-four instances, including eight where proposer-optimal loses the stated objective. Compare against direct generation and a deterministic preference parser. Pass at `≥22/24` correct optima, zero accepted blocking pairs, `≥2×` correct optima/J versus direct generation.

### W13-U04 · Generate a physical realization of a transfer function

**Hook.** Ask for an actual passive network that reproduces a specified response at every frequency. A compact component list can certify infinitely many frequency points.

**Mechanism.** Model identifies terminals, units, and candidate RC ladder orientation from prose. For rational \(Z(s)=P(s)/Q(s)\), synthesize positive rational components by continued-fraction extraction. Reconstruct from the load using
\[
Z_i(s)=R_i+\bigl(sC_i+1/Z_{i+1}(s)\bigr)^{-1}.
\]
Accept only positive components and exact cross-product identity \(P Q_{\rm rec}-Q P_{\rm rec}\equiv0\). A failed extraction rejects that orientation. It does not prove that every passive topology fails.

**`1x` and budget.** Raw `1.00× / 1.00×`. Target `320→80` generated tokens per valid design. Degree `≤12`, coefficients `≤256 bits`, host workspace `≤256 KiB`, checker `≤10 ms`, extra GPU `0 B / 0 FLOP`. One serial request on dense or MoE models.

**18-minute kill.** Twenty realizable and twelve misleading specifications, including swapped terminals and unit errors. Pass at `≥18/20` exact realizations, zero invalid accepted networks, `≥2×` valid designs/J. Compare with direct rational synthesis on cases whose input already supplies \(P,Q\).

## 2. Two radical quantization moonshots

**Sizing and quality contract.** Config gives \(N_r=40\cdot256\cdot3\cdot2048\cdot512=32{,}212{,}254{,}720\) routed weights. One routed bpw costs exactly `3.75 GiB`. For GSQ comparison use its **34.53B-weight** denominator. Separately report checkpoint bytes, host embedding/PLE bytes, draft, runtime, KV and measured peak allocation. Both proposals preserve shared `suh` for gate/up. Graduation requires `>98.15%` matched top-1, full-vocab KL `<0.0151`, Hard-20 `≥19/20`, and a matched `xhigh` AIME25/GPQA-D/LCB-v6 mean **`>84.59` and `≥99.6%` of paired BF16**. GSQ’s `99.6%` is task-average recovery. Its evaluation uses `10/3/3` runs. The short tests below can eliminate a format before full requantization. [GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/README.md)

### W13-Q01 · Encode a posterior draw in eleven bits per eight weights

**Hook.** Give encoder and GPU the same bank of random weight vectors. Spend bits identifying one vector that the teacher can tolerate. Decode eight signed weights with one lookup.

**Mechanism.** For normalized eight-weight groups learn diagonal Gaussian posterior \(q_g\) against held-out teacher activations, with coding prior \(p=N(0,I)\). Share 2,048 FP16 eight-vectors drawn from \(p\). Apply reproducible group-specific signed permutation \(P_g\). Offline select
\[
j_g=\arg\max_j\{\log q_g(P_gc_j)-\log p(P_gc_j)+G_{gj}\},
\]
with fixed independent Gumbels. Freeze indices. Compare against deterministic minimum-distortion selection from the identical bank. Pack 32 indices plus one FP16 scale per 256 weights. Runtime uses indexed vectors, sign/permutation and scale. Finite-bank posterior mismatch is directly measurable. [Havasi, Peharz and Hernández-Lobato](https://arxiv.org/abs/1810.00440)

**`1x` and budget.** Target `≥1.10× / ≥1.10×` matched EXL3 decode. `(32×11+16)/256 = 1.4375` routed bpw, `5.390625 GiB`, `172.5 MiB` routed payload per plain token. Bank `32 KiB` per shared instance. Charge up to `16 B` on-chip lookup traffic per eight weights and `1` scale multiply/weight, plus ordinary `2.013 GFLOP` routed GEMV/token. With **all** other comparison weights and banks capped at `2.30 GiB`, effective rate `≤1.914 bpw`. Leaves `8.30 GiB` inside a `16 GiB` resident target, only `0.30 GiB` inside `8 GiB`.

**26-minute kill.** Fit four stratified expert layers on disjoint train/eval prompts. Kill immediately if even oracle nearest-bank selection exceeds v1 held-out output MSE by `>5%`. Pass only if posterior selection reaches `≤1.00×` v1 error, packed GEMV achieves `≥1.10×` v1 on both chips, and downstream replay KL beats v1. Include cache-cold bank traffic.

### W13-Q02 · Replace expert neurons with a positive cubature rule

**Hook.** Spend three real bits on surviving nonlinear neurons. Remove whole neurons by fitting a smaller positive weighted sum that reproduces the teacher’s routed outputs.

**Mechanism.** For expert neuron \(j\), define \(f_j(x)=d_j\,\mathrm{silu}(g_j^\top x)(u_j^\top x)\). On routed calibration tokens choose a **single static** support and positive masses
\[
\min_{a\ge0,\ \|a\|_0\le288}
\sum_t p_{te}^2\left\|\sum_{j=1}^{512}(1-a_j)f_j(x_t)\right\|_2^2 .
\]
Use greedy residual correlation plus nonnegative least squares, fold \(a_j\) into surviving down columns, physically compact all three matrices, then native three-bit requantization. This removes nonlinear evaluations and weight reads on every visit. Router still selects eight experts.

**`1x` and budget.** Target `≥1.12× / ≥1.15×` v1. Width `512→288` removes `43.75%` of routed MACs, giving `1.132 GFLOP/plain token`. Original-weight rate `3×288/512=1.6875 bpw`; allow `0.03125` more for scales, padding and metadata. Total `≤1.71875` routed bpw, `6.4453 GiB`, `206.25 MiB/plain token`. At `2.30 GiB` other comparison weights, `≤2.176` effective bpw and `7.25 GiB` left for runtime inside `16 GiB`. Verify physical width padding at load.

**28-minute kill.** Screen 32 experts spanning router-frequency quartiles. First use **BF16** survivors to expose pruning damage before spending a quant run. Kill if teacher-output error already exceeds quantized v1 in any quartile by `>10%`. Pass packed trial at `≤1.00×` aggregate v1 error, `≥1.12× / ≥1.15×` routed replay throughput, and `≤16 GiB` projected peak from actual allocation sizes.

## 3. Two failed-run rescues

### W13-Z01 · Give the 4,096-token head an address for every cold token

**Hook.** The hot head won `0.38 ms` and lost `8.56 tok/s`. Test whether missing cold winners consumed the saving. Give each cold token a two-part address that a small head can predict.

**Mechanism.** Assign cold token \(v\) injectively to \((i_v,j_v)\in[512]^2\), fitting address assignments to teacher confusion on training prompts. From draft state \(h\) predict \(Ah,Bh\). Cross top two rows with top two columns, discard empty addresses, evaluate the original draft-head rows for at most four cold candidates. Compare with hot candidates in a common calibrated score scale. Keep `DRAFTER_BIAS=1` in both arms. Target verifies one ordinary causal chain. First run an oracle that adds the true cold winner at zero address-prediction cost.

**`1x` and budget.** Max-Q target `≥299.39 tok/s` against the killed experiment’s `290.67` control. Spark target `≥71.13` against `69.05` if that stack reproduces. At \(d=2048\), two FP8 address heads cost `2 MiB`, inverse address map `1 MiB`, `4.19 MFLOP/slot`, plus at most `8 KiB` FP8 row reads and `16,384 FLOP/slot`. Target total draft stage `≤0.65 ms` on the Max-Q setup that measured `0.52 ms`.

**24-minute kill.** Replay 512 real rounds. Kill if oracle cold recovery cannot yield `+3%` committed tokens/s after charging measured head cost. Pass learned addresses at `≥85%` recovery of oracle’s additional committed tokens, then paired end-to-end `≥+3%`, zero greedy flips, no exact-suite failure. Count first rejection position and verifier time.

### W13-Z02 · Spend OUTCOMP2’s rank on a nonlinear correction

**Hook.** Spark’s `80.75 tok/s` path lost three Hard-20 items. A single rank-16 linear correction assumes routed activations occupy one flat region. Give the same 16 directions different slopes at small and large activation magnitudes.

**Mechanism.** Freeze P1-B0’s fast projection. Replace its compensation by
\[
y=Q_4(W)x+U\,[a\odot z+b\odot\operatorname{clip}(z,-\tau,\tau)],\qquad z=V^\top x,\quad r=16.
\]
Fit on independent native/fast paired trajectories, weighting rare route strata equally. Penalize downstream residual error and teacher margin violations. Use a linear refit with identical data and rank as ablation. The odd spline changes slope without doubling projection reads. This is an approximate model rescue with an empirical quality gate.

**`1x` and budget.** Spark target `≥78.33 tok/s`, retaining `97%` of `80.75`; Max-Q target `≥0.99×` matched fast arm. Relative to rank-16 OUTCOMP2, `96 B` FP16 coefficients per projection, at most `960 KiB` across 10,240 projections. Increment `≤80` scalar arithmetic/comparison ops per selected expert, `≤25,600/token`; baseline rank multiplications remain charged. No second FP4 projection.

**27-minute kill.** Fit on separate prompts. Compare frozen fast arm, linear refit and spline on 128 held-out boundary prefixes. Require `≥30%` fewer teacher-margin sign errors than linear refit, then blind Hard-20 `≥19/20`, exact harness `6/6+6/6`, no new spills and Spark `≥78.33`. A margin win alone earns no rescue.

## 4. Two decode speed moonshots

Both run above fixed `noteVerify`, `DRAFTER_BIAS=1`, `DFLASH2_FP8=1`, `PARITY=1`, SharedKey and RollbackKey, with `W6-Z01` on its certified path. Measure Spark against the actual M4C port. For every round record committed tokens \(A\), elapsed time \(T\), unique routed experts and measured DRAM bytes. Throughput is **\(\sum A/\sum T\)**. Multi-stream gates follow `1x`.

### W13-D01 · Make an entire draft block one joint probability distribution

**Hook.** Eight individually plausible slots can form one implausible continuation. Keep DFlash2’s candidate IDs and learn which combinations belong together using a small matrix-product probability model.

**Mechanism.** For 16 slots and eight candidates each, generate real \(4\times4\) matrices \(M_{i,j}\) from slot features and candidate rank. Define
\[
q(j_{1:16}\mid h)=Z^{-1}\left|u^\top M_{1,j_1}\cdots M_{16,j_{16}}v\right|^2.
\]
Compute suffix masses by \(R_{17}=vv^\top,\ R_i=\sum_jM_{i,j}R_{i+1}M_{i,j}^\top\). For current row vector \(a\), choose highest conditional mass \(aM_{i,j}R_{i+1}M_{i,j}^\top a^\top\). Train on held-out-by-prompt target continuations. Verify one resulting path; no expert tree. First measure the oracle prefix possible with those eight candidates. [Matrix-product Born model](https://arxiv.org/abs/1709.01662)

**`1x` and budget.** Eight committed tokens per `13.0 / 65.0 ms` gives **`615.38 / 123.08 tok/s`**. Matrix payload `4 KiB/round` FP16, suffix matrices `1,088 B` FP32, contraction `<50 kFLOP/round`; cap feature generator at `1 MiB / 2 MFLOP`. Both targets require total measured round traffic below `23.30 / 17.75 GB` even at peak bandwidth. C2/C3 target `≥1.05×` control at each concurrency.

**26-minute kill.** On 1,024 captured live rounds, compute oracle first-missing-candidate prefix, replay its **actual** verifier unions, and charge candidate generation. Kill if oracle cannot cross either chip’s hurdle. Pass trained pilot only at `>606.84 / >119.8` on paired C1, zero target flips and C2/C3 `≥1.05×`. Report code and prose separately.

### W13-D02 · Draft by translating an earlier example into the current one

**Hook.** A code edit or repeated prose transformation often has a precedent in the prompt even when its answer contains entirely new token sequences. Infer the transformation from completed examples and execute it on the new source before target verification.

**Mechanism.** Build a synchronous grammar over completed source–answer pairs. Productions align source captures to output literals, repeated captures and deterministic transforms such as case conversion or identifier substitution. Retain a production only after exact replay on two earlier pairs. At decode, parse **currently available source text**, bind captures, materialize output bytes, tokenize across the committed boundary, and verify up to 16 IDs as one chain. Ordinary DFlash2 handles unmatched positions. Bindings come from source before verification. Distinct from suffix-copy drafting and verifier-bound variables.

**`1x` and budget.** If covered output fraction \(f=0.70\), covered speed `1,100 / 220`, ordinary speed `330 / 69.05`, harmonic throughput is **`647.06 / 132.87 tok/s`** before parser overhead. Replace both ordinary speeds with measured controls. Cap host grammar at `2 MiB`, search at `50 µs/round`, GPU transfer `64 B/16 IDs`, extra draft GPU FLOPs zero. Charge ingestion and changed target union. C2/C3 goal `≥1.05×` matched control.

**23-minute kill.** Before grammar induction, give an oracle the best legal capture transformation on the original benchmark prompts. Kill the C1 claim if its covered fraction and timed verifier cannot clear `606.84 / 119.8` on those prompts. Then test learned grammar on unseen code **and** prose, counting misses and parsing time. Pass only above both hurdles with exact outputs. A win confined to templated edits earns a workload-specific result.

## 5. Two prefill speed moonshots

Use cold `32K` prompts, identical output work, and peak allocation deltas. Record native versus candidate GDN decay distributions on matched prompts. Require `p90(alpha)≥0.9991`, direct state-error checks at `32K`, Hard-20 `≥19/20`, and preserved needle results. A decay percentile alone cannot establish state fidelity.

### W13-P01 · Evaluate a routed polynomial in place of eight gated networks

**Hook.** Build one feature vector of nonlinear channel interactions per prompt token. Let all eight selected experts read that same vector, replacing thousands of separate nonlinear projections.

**Mechanism.** Augment \(x\) with a constant coordinate. Use three independent signed CountSketches \(S_j\), each width 64, and compute
\[
\phi(x)=\operatorname{IFFT}\!\left(\prod_{j=1}^3\operatorname{FFT}(S_j[x,1])\right),\qquad
\hat y=\sum_{e\in{\rm top8}}p_eD_e\phi(x).
\]
Fit \(D_e\in\mathbb R^{2048\times64}\) directly on native nonlinear expert outputs. Constant coordinate permits lower-degree terms. Native router and GDN recurrence execute at every token. This sketches **cubic interactions** shared across experts. Linear input sketching cannot express those interactions.

**`1x` and budget.** Post-prefill decode target `≥0.99× / ≥0.99×` control. If affected kernels occupy `60%` of cold PF time and replay `3×` faster, PF32K projects **`22,477 / 7,533 tok/s`** from `13,486 / 4,520`. Readout `2.10 MFLOP/token/layer` versus `50.33 MFLOP` native routed projections, plus three input scatters and four 64-point transforms. FP8 readouts `1.25 GiB` model-wide, `512 KiB` feature buffer per 4K chunk; cap total fresh workspace `≤32 MiB`.

**28-minute kill.** First measure affected wall-time share. Then fit four layers on routed code/prose activations and replay actual route histograms. Kill at held-out output error `>1.05×` v1 expert error, speed `<3×`, or Amdahl projection below either hurdle. A screen pass requires four-layer substitution KL `≤0.0151` and preserved GDN gate. Full `22.1K / 6,839` claim requires integrated cold PF.

### W13-P02 · Collapse equal attention keys into multiplicities and value sums

**Hook.** Once several positions share a key, softmax can account for every one using one exponential. Fit a prompt-only finite key alphabet and measure whether enough positions collide **inside eligible attention pages** to matter.

**Mechanism.** Assign post-RoPE keys within each page to frozen head-local prototypes \(\kappa_j\). Store occupied prototype ID, count \(n_j\), and \(s_j=\sum_{i\in j}v_i\). For complete eligible pages compute
\[
\hat o(q)=\frac{\sum_j e^{q^\top\kappa_j/\sqrt d}s_j}
{\sum_j n_j e^{q^\top\kappa_j/\sqrt d}}.
\]
Use native attention on partial causal pages. Preserve native QSA page selection, masks and decode KV. Aggregate only positions with identical eligibility and positional bias. Formula is exact for prototype keys in real arithmetic; prototype assignment and floating-point reduction introduce measurable errors.

**`1x` and budget.** Decode target `≥0.99× / ≥0.99×`. At `49%` affected PF share and `6×` acceleration, PF32K projects **`22,793 / 7,639 tok/s`**. With 64 positions, eight occupied prototypes, \(d=256\), score-plus-value work falls from about `65,536` to `8,192 FLOP/query-page`. Eight FP32 value sums plus 16-bit IDs/counts cost `8,224 B/page/head`. Charge prototype assignment. Stream summaries through a `≤64 MiB` arena; retain native decode cache.

**24-minute kill.** First measure QSA share **excluding** native indexer and partial pages. At `6×`, Max-Q requires `>46.7%` eligible wall time and Spark `>40.7%`. Kill immediately below either floor. Otherwise replay actual selected pages including assignment, require `≥6×` eligible-stage speed and downstream KL `≤0.0151`. Log occupied prototypes and partially masked fallback rate. This proposal can die from one profile.

## 6. Two extreme-context and lossless-KV moonshots

### W13-L01 · Hide cache repair bits in redundant native encodings

**Hook.** Two cache codewords may decode to exactly the same value. Where production `sealkv3` actually has such aliases, let the choice of spelling carry a repair bit for a different, sensitive value in the same page.

**Mechanism.** Enumerate **actual packer/consumer byte pairs**, including scale, transforms, signed-zero handling and downstream arithmetic. Admit a carrier only when both spellings yield bit-identical native base output for all relevant consumer paths. Pair equal-value spellings in canonical order. During page sealing, count carriers \(C\), rank repair targets by a frozen decoder-reproducible rule, and use carrier bits to choose between two calibrated sublevels for the first \(C\) targets. Exclude carriers themselves from repair. Base-page recovery is lossless; sublevel recovery remains approximate. No assumption that `sealkv3` supplies even one usable alias.

**`1x` and budget.** Target Max-Q `≥283.54 tok/s` from the `286.4` lower control, Spark `≥0.99×` matched M4C control, Hard-20 `18→19`, `C4@262K ≤24.0 GiB`. Fixed page size, `0 B` new persistent KV. At 256 lanes/page, eight ballots produce a `32 B` carrier mask in registers or shared memory. Cap repair arithmetic at `4 FLOP/lane` plus ballot/popcount and zero extra DRAM transactions per page.

**21-minute kill.** First three minutes exhaust the valid codebook. Kill at zero aliases or `<8` usable bits per 256-value page on median sensitive head. Run an oracle choosing best sublevels with the measured carrier capacity. Kill if oracle cannot recover the failed held-out margin. Pass only with native-base bit identity, `≥19/20`, `8/8` needles, speed gate and measured C4 allocation inside cap.

### W13-L02 · Find an eight-million-token needle after every identifier changes

**Hook.** Retrieve a passage from its pattern of repeated names even when no name survives in the question. Distinguish “A sent B what A owed C” from decoys sharing every literal and token frequency.

**Mechanism.** Mark literal and parameter symbols explicitly. For each parameter occurrence store distance \(d_i\) to its previous occurrence, zero if absent. At candidate window start \(s\), offset \(j\), compare the query’s parameter code with
\[
d'_{s+j}=
\begin{cases}
d_{s+j},&0<d_{s+j}\le j,\\
0,&\text{otherwise}.
\end{cases}
\]
Match literals exactly. Equality of parameter encodings enforces a consistent bijection, including distinctness. Use one rare static literal or repeated-distance constraint to seed candidates, then check every surviving span. On highly repetitive input use streaming parameterized matching. Return original token offsets and bytes. This supports archive-backed `8M+` recall beyond the model config’s `1,048,576` positions. [Baker’s parameterized matching algorithm](https://www.sciencedirect.com/science/article/pii/S0022000096900033)

**`1x` and budget.** Short-prompt raw decode `1.00× / 1.00×`. At `8,388,608` symbols, `uint32` source IDs plus distances cost `64 MiB`; parameter bitmap `1 MiB`; candidate bitmap `1 MiB`. Additional GPU workspace cap `8 MiB`. One cold `32 MiB` discriminator-plane scan has peak-bandwidth floors `0.019 / 0.123 ms`. Target **full query** `≤10 / 35 ms`, including validation. Integer comparisons only. Charge source-span mapping and archive construction separately when lexical symbols span multiple model tokens.

**25-minute kill.** Build an 8M-symbol archive in the timed run. Plant 64 queries covering complete renaming, literal-only needles, repeated names, no-match cases and ambiguous duplicates. Pass at exact equality with CPU exhaustive-reference hit sets on `64/64`, correct returned bytes, exact extracted answers on all uniquely answerable cases, resident index `≤96 MiB`, and stated p95 query latency. Report construction time and worst-case repetitive-query latency alongside p95.