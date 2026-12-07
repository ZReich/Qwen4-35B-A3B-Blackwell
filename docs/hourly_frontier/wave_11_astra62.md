# Wave 11

**1x first.** Supplied controls `sm_120 / sm_121` are `303.45 / 68.55 tok/s` certified FP8. On `sm_120`, keep `287.81` at 256 tokens separate from `303.45` at 1,024. Quant controls are `328.21` EXL3 `btree_512` on `sm_120` and `73.16` P1-B0 on Spark, both `17/20`. Decode hurdles require `2.000× / 1.748×` certified throughput.

Fourteen untested proposals. Numerical gains below are conditional design points. Screened mechanisms against supplied exclusions, local Wave 1–10 dossiers, and batch ledgers. Existing mathematical primitives have prior art. Read-only workspace leaves `./docs/hourly_frontier/wave_11_astra62.md` empty. Full dossier follows inline.

**Common silicon contract.** Paired figures use `sm_120 / sm_121`. Every idea carries `≤300.00 W` measured board power on Max-Q. Spark uses a proposed `≤180 W` whole-system AC test budget, subject to meter verification. Run pinned A-B-B-A at matched lengths, clocks, prompt IDs, and sampling settings. Each timed screen gets at most 28 GPU minutes per chip with checkpoint resident and harness built. Timeout fails promotion. Exact paths require identical greedy token hashes and `6/6+6/6` parity. Lossy paths require independent quality graduation.

## 1. Four universal wildcard moonshots

All four use one serial model stream, one candidate at a time, and a CPU checker. **Raw 1x design point for each is `303.45 / 68.55 tok/s`** on the supplied Qwen controls. Added GPU weight traffic, verifier FLOPs, and persistent VRAM are `0 B / 0 / 0 B`. Count generated and feedback tokens, checker time, and failed attempts in verified solutions per second. Interfaces require only text generation, including on DeepSeek, GLM, MiniMax, and Llama.

### W11-U01 · Discover the independent games hidden in a position

**Hook.** Ask the model for a winning move and a decomposition of its successor. One correctly identified split can replace an exponential search over the whole board with several tiny searches.

**Mechanism.** Input is a finite impartial normal-play game with explicit local move rules. Model emits a move and partition of remaining variables. Checker proves each legal move reads and writes within one component and that legal moves exhaust the union. Then \(g(S)=\bigoplus_i g(S_i)\), with \(g(C)=\operatorname{mex}\{g(C'):C\to C'\}\). A legal move to nim-sum zero certifies a winning position. Reject partitions with cross-component guards. Model’s job is finding the split-inducing move before the checker enumerates the game.

**Budget and gain.** Three independent 10-bit components give at most `3,072` component states versus `2³⁰` joint assignments. Allocate `48 KiB` host memo at 16 B/state. Target `2.0×` verified wins/s on disguised graph and resource-removal games.

**20-minute kill.** Forty unseen games, half with a concealed cross-component guard. Pass at `≥36/40` correct, zero invalid certificates, and `≥2×` wins/s over the faster of direct generation and deterministic move ordering with the same checker.

### W11-U02 · Make the model remove quantum gates by exhibiting an equivalent phase function

**Hook.** Give the model a circuit window. Reward an equivalent window with fewer expensive T gates. Exact verification fits in cache even when a state-vector simulation would dominate the search.

**Mechanism.** For a CNOT+T window, extract binary linear output map \(A\) and \(p(x)=\sum_j a_j\langle v_j,x\rangle_2\bmod8\). Model nominates a window and sparse replacement coefficients \(a'_j\). Require identical \(A\) and \(p(x)=p'(x)\) on every input. Score reduction in odd coefficients after combining identical parities. Synthesize the replacement and charge emitted CNOTs too. Phase-polynomial optimization supplies the checker. Model contributes window selection and proposed rewrite. [Amy and Mosca](https://arxiv.org/abs/1601.07363)

**Budget and gain.** At 12 wires, 32 old plus 32 proposed terms cost `262,144` integer parity evaluations and `8 KiB` host truth tables. Target `20%` fewer T gates at `≤5%` CNOT growth and `1.5×` verified T gates removed/s.

**24-minute kill.** Sixty held-out windows, random wire permutations, matched search time against deterministic window selection and the same local optimizer. Pass both gain bars with zero inequivalent rewrites. A single inequivalent accepted circuit kills the checker.

### W11-U03 · Synthesize one controller that survives a continuum of plants

**Hook.** Replace sampled “looks stable” answers with a controller and a certificate covering every plant in the specified coefficient box.

**Mechanism.** Model emits rational controller parameters \(k\). Task compiler derives an independent real coefficient box \(a_i\in[l_i(k),u_i(k)]\) for a fixed-degree closed-loop characteristic polynomial with positive leading coefficient. Construct four Kharitonov corners using repeating ascending-power endpoint patterns `LLUU`, `UULL`, `LUUL`, `ULLU`. Check all four with exact rational Hurwitz determinants. For correlated coefficients, a verified enclosing box gives a sufficient certificate. [Kharitonov theorem and degree condition](https://people.engr.tamu.edu/spb/books/robustcontrol/chapter05.pdf)

**Budget and gain.** Degree eight gives `4` corner polynomials versus `512` endpoint combinations. Four fraction-free eliminations on `8×8` matrices, `≤64 KiB` host scratch with a checked integer-size cutoff. Target `2×` certified feasible designs/s versus serial gain search. Include settling-margin requirements in the task by applying the desired half-plane shift before bounding coefficients.

**22-minute kill.** Thirty planted feasible systems and ten near-boundary controls. Pass `≥27/30` certified feasible designs, zero false certificates, `≥2×` designs/s over the stronger of direct prompting and rational grid search. Independently recheck every retained certificate.

### W11-U04 · Schedule forever using pairwise modular witnesses

**Hook.** A timetable can pass a million simulated ticks and still collide on tick one million and one. Have the model select phases whose safety holds across the entire infinite schedule.

**Mechanism.** Periodic unit-slot jobs \(i,j\) sharing a resource collide iff \(\phi_i-\phi_j\equiv0\pmod{\gcd(p_i,p_j)}\). Model proposes phases inside allowed windows. Checker returns the first colliding pair and modulus for one serial repair. For occupied offsets \(D_i,D_j\), check every \(\phi_i+d_i-\phi_j-d_j\) modulo the same gcd. No hyperperiod expansion.

**Budget and gain.** For 128 unit-slot jobs, `8,128` pair checks, `16,256 B` precomputed 16-bit gcds, under `4 KiB` job data. Target `3×` indefinitely valid schedules/s on sparse shared-resource instances.

**20-minute kill.** Forty held-out feasible instances with hyperperiod `>2⁴⁰`, plus ten deliberately infeasible controls. Pass `≥36/40` valid schedules, zero falsely accepted controls, `≥3×` valid schedules/s over the faster of direct generation and timed deterministic min-conflicts. Returning “unknown” earns zero.

## 2. Two radical quantization and sizing moonshots

**Quality contract.** Require `>98.15%` matched BF16 top-1 agreement and full-vocabulary KL `<0.0151`. Separately beat GSQ-RCO’s reported task mean `84.59` and recovery `99.6%` using `xhigh`, AIME25 ×10, GPQA-D ×3, LCB v6 ×3. Report each score against `95.00 / 87.54 / 71.24`, paired uncertainty, and all regressions. A 28-minute slice can reject a quant. It cannot establish three-benchmark superiority. The published GPU-weight denominator is `34.53B`, with token embedding and `41 GB` BF16 n-gram table in host memory. On Spark those allocations consume physical UMA. [GSQ-RCO model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Evaluation protocol](https://github.com/IST-DASLab/GSQ-RCO-eval)

### W11-Q01 · Encode a weight matrix as overlapping threshold staircases

**Hook.** Store a different ordering of 16 input channels for each sheet. Each output neuron buys one cut in that ordering. One prefix scan supplies all 16 output dots on that sheet.

**Mechanism.** For a `16×16` tile, fit
\[
\widehat W_{ij}=\sum_{s=1}^{m}a_s\,\sigma_{si}\bigl(2[\pi_s(j)<t_{si}]-1\bigr).
\]
One sheet stores 16 four-bit ranks, 16 five-bit cuts, 16 polarity bits, one FP16 scale: `176 bits = 0.6875 bpw`. At decode, form \(P_s(t)=\sum_{\pi_s(j)<t}x_j\), then add \(a_s\sigma_{si}(2P_s(t_{si})-P_s(16))\). Fit permutations by pair swaps against held-out activation-weighted tile error. Fix three of every four tiles to one sheet and the fourth to two. Worst risk is measurable immediately: nested row supports may fit actual experts poorly.

**1x and budget.** `471.68 tok/s` Max-Q design point from `328.21/[0.4+0.6(0.859375/2.633)+0.10]`. Spark target `1.437×` its **matched EXL3** control. Assumptions are 60% byte-sensitive time and 10% added scan time. `32.212B` routed weights at `0.859375 bpw`, remaining `2.318B` averaging 8 bits give `1.339 bpw`, `5.38 GiB` GPU weights, `2.62 GiB` left inside 8 GiB. One sheet reads `22 B/tile` and needs 15 prefix additions plus at most 64 scalar arithmetic operations with a serial scan. Charge warp-scan overhead in timing. Include drafter, KV, scales, padding, and allocator peak in fit.

**26-minute kill.** Fit 64 routed experts across early/middle/late layers. Kill if held-out output NMSE exceeds matched EXL3 on any depth stratum, measured GEMV misses its timing model, or manifest plus measured runtime allocations exceeds 8 GiB. Surviving slices earn a whole-model conversion and both quality gates.

### W11-Q02 · Quantize the displacement of a matrix across two pole grids

**Hook.** Four stored symbols per weight can realize different numerical levels at every row-column intersection. Two small sets of learned poles control those levels without fetching a separate codebook per weight.

**Mechanism.** In each `64×64` tile, store
\[
\widehat W_{ij}=s\,\frac{c_{q_{ij}}+u_i v_j}{\xi_i-\eta_j},
\qquad c=(-3,-1,1,3).
\]
Each row and column buys one four-bit pole ID and one four-bit signed amplitude. Use disjoint even/odd integer pole grids. Their reciprocal differences fit a fixed table. Alternate exact four-symbol assignment with coordinate descent on pole/amplitude IDs under calibration loss. Kernel reconstructs locally, then consumes native MMA fragments. Test unrotated and production-rotated coordinates on calibration only.

**1x and budget.** `344.18 tok/s` Max-Q at `328.21/[0.4+0.6(2.25390625/2.633)+0.04]`. Spark target `1.049×` matched EXL3. Per tile `1,024 B` codes + `128 B` row/column data + `2 B` scale = `2.25390625 bpw`. Up to four reconstruction FLOPs/weight plus integer indexing. With remaining weights averaging `5.5 bits`, full GPU-weight rate `2.472 bpw`, `9.94 GiB`, leaving `6.06 GiB` inside 16 GiB. Only `0.028 bpw` margin for uncounted weight metadata before the `2.5` bar.

**28-minute kill.** On 96 dispersed tiles per projection family, compare against equal-byte four-level scalar quant and production EXL3. Require `≥15%` lower held-out distortion than equal-byte scalar, distortion `≤EXL3`, and reconstruction overhead `≤4%` of baseline end-to-end time by measured replay. Kill on any miss or audited rate `>2.5 bpw`. Full-checkpoint gates as above.

## 3. Two zombie-synergy and zero-drift rescues

### W11-Z01 · Equalize the temporal impulse response of MXFP8 GDN

**Hook.** A projection error that survives recurrent integration may be predictable from the preceding three projection samples. Use the existing four-tap convolution to cancel that predictable component before it enters state.

**Mechanism.** Capture paired BF16 and MXFP8 branches at the actual pre-convolution interface. For each channel, let \(X_q[t,:]=(x^q_t,\ldots,x^q_{t-3})\) and \(y_*\) be the BF16 pre-nonlinearity convolution output. Fit
\[
h'=(X_q^\top X_q+\lambda I)^{-1}(X_q^\top y_*+\lambda h).
\]
Retain native startup padding, convolution bias, nonlinearity, state precision, and recurrence. Freeze taps before scoring unseen documents. Mechanism requires lagged error predictability. A same-token rescaling control measures how much the three lags actually buy.

**1x and budget.** Target `328.21 tok/s` Max-Q and `1.000×` chip-local Spark MXFP8 control, with `17→19/20`. Same number and type of deployed taps, `0 B` additional resident weights, `0` added inference FLOPs. At 8,192 channels, fitting ten unique Gram entries and four RHS entries in FP64 needs `896 KiB` host statistics.

**25-minute kill.** Require held-out preactivation MSE `≥15%` below stock and `≥8%` below best one-tap refit, lower 512-step GDN state error, Hard-20 `≥19/20`, no lost previously passing math item, and `1x ≥99%` of matched control. Score all Hard-20 prompts with frozen taps. Diagnose lag predictability first to avoid spending the run on an impossible rescue.

### W11-Z02 · Store FP4 expert output weights as potentials on short paths

**Hook.** P1-B0 rounds each down-projection weight independently. Re-express an eight-neuron dot product so FP4 error multiplies differences between co-active neurons. Smooth activations can cancel large individual rounding errors.

**Mechanism.** Use one learned, fixed signed permutation per expert. Apply matching signs to \(w,h\), then partition into chains of eight. Set \(p_j=\sum_{i=1}^j w_i,\ h_9=0\). Exactly,
\[
w^\top h=\sum_{j=1}^8p_j(h_j-h_{j+1}),\qquad
\delta y=\sum_j(Q_4(p_j)-p_j)(h_j-h_{j+1}).
\]
Optimize chain order jointly for activation variation and potential overflow. Use production FP4 scales on potentials. Fold permutation into producer layout wherever legal. This rescue changes what `out_fp4` represents. Large partial sums can wipe out the cancellation.

**1x and budget.** Spark target `≥72.43 tok/s`, `19/20`, secondary `C4 ≥226.61`. Max-Q target `≥0.99×` its chip-local P1-B0 control. Same packed weight count. Up to `1 KiB` signed order/expert or `10 MiB` model-wide. Per active expert `448` subtractions for 64 chains, at most `143,360` extra subtractions/token across 40 layers and eight routes.

**26-minute kill.** Compare original, random chains, and fitted chains on disjoint activations. Kill unless fitted chains reduce held-out down-projection error `≥20%` versus P1-B0, beat random chains `≥10%`, and hit speed and `19/20` gates. Include shuffle traffic and any extra activation requantization.

## 4. Two decode speed moonshots

**Empirical ceiling.** `194/552 × 2.70 = 0.9489` recoverable continuation tokens **per rejected round** on the supplied sample, before re-verification. Multiply by the rejected-round fraction for the per-round contribution. That observation alone cannot justify a 2× forecast. Both proposals must earn additional committed tokens outside those observed continuations.

### W11-D01 · Draft a continuation with a variable bound by the verifier

**Hook.** When a wrong identifier propagates through a code or JSON draft, a single verified correction can repair several future occurrences, including occurrences beyond the observed aligned tail.

**Mechanism.** Compile recent draft text into a straight-line template of literal token spans and typed variable uses. On rejection, bind one variable from the canonical target token sequence using the lexer and scope, substitute into later uses, and retokenize the entire affected byte span including its left boundary. Keep a proposal only if committed token IDs remain an exact prefix. Submit one corrected path from the committed KV/GDN state. Every emitted token receives native verification after binding. Train template selection on aligned rejections, score new sessions, and count repeated substitutions separately from ordinary edit realignment.

**1x and budget.** `625 / 125 tok/s` at `5.00` committed tokens per `8.00 / 40.00 ms` round. Secondary targets `C8 ≥1,300 / C4 ≥229`. Cap total target-plus-draft DRAM at `9.0 / 6.0 GB/round`, total compute `≤90 GFLOP/round`, template state `64 KiB` host, staging `≤8 KiB` GPU. Single target path, at most 12 verifier rows. Start from `DFLASH2_FP8=1`, `PARITY=1`, matched EXL3/GDN and certified FP8 arms. At the power ceilings, design point costs `≤0.480 / 1.440 J/token`, with different meter scopes.

**28-minute kill.** First replay 2,048 held-out code/JSON/prose rounds with oracle bindings and measured verify timings. Kill if oracle misses either absolute hurdle. Then run inferred bindings against ordinary EDIT-REALIGN. Require actual `1x >606.84 / >119.8`, exact hashes, secondary targets, and matched workload reporting. Code-only wins earn a code-only result.

### W11-D02 · Retrieve a future draft from the verifier’s rejection fingerprint

**Hook.** Two unrelated documents can induce the same kind of draft failure. Retrieve a continuation by the target’s internal response to that failure, even when the documents share no literal suffix.

**Mechanism.** For historical round \(i\), form a 256-bit sketch \(b_i=\operatorname{sign}(R[h_{\rm reject}-h_{\rm last\,accepted},m])\), where \(m\) contains draft margins and edit class. Store twelve subsequent **canonical** token IDs. At inference, probe eight short hash buckets, rerank by Hamming distance, and propose the winning payload only below a frozen distance threshold. Handle zero accepted rows using the previous committed endpoint. Populate bank from disjoint sessions, exclude same-document and duplicated passages, and verify every retrieved token. On a hit, replace one DFlash proposal call. On a miss, use production DFlash.

**1x and budget.** `640 / 128 tok/s` at `5.12` committed tokens per `8 / 40 ms`. Secondary `C8 ≥1,300 / C4 ≥229`. `65,536 × (32 B fingerprint + 48 B tokens + 8 B metadata) = 5.5 MiB`, plus `≤1 MiB` directory. Cap at 256 candidates, `8 KiB` fingerprint reads and `1,024` 64-bit popcounts/probe. A dense `256×2,048` sketch costs about `1.05 MFLOP` per fingerprint. Round caps `9 / 6 GB` and `90 GFLOP`, including misses.

**27-minute kill.** Cross-document replay with three controls: literal suffix retrieval, shuffled fingerprints, native DFlash. Kill if oracle choice between retrieved path and DFlash misses the throughput bars after charging lookup and verifier time. Live pass requires both absolute `1x` hurdles, parity, secondary targets, and `≥10%` more committed tokens/round than literal retrieval on zero-suffix-overlap hits.

## 5. Two prefill speed moonshots

### W11-P01 · Replace prompt-only expert evaluations with learned tables of output vectors

**Hook.** Preserve the native router and all eight contributions. During prefill, let each selected expert assemble its output from eight learned vectors chosen by threshold tests on prompt activations. Production decode and GDN consume the resulting state.

**Mechanism.** For expert \(e\), fern \(f\) forms six-bit index \(b_{ef}(x)=\sum_{j=0}^5 2^j[x_{i_{efj}}>\theta_{efj}]\). A fern is a fixed group of binary tests. Distill
\[
\widehat F_e(x)=\sum_{f=1}^8 D_{\ell,I_{ef}[b_{ef}(x)]}
\]
against native expert outputs. \(D_\ell\) contains 1,024 layer-local INT8 vectors with scales. Fit supervised thresholds, dictionary entries, and indices on calibration prompts. Test rare routes separately. GDN executes every native recurrent step, including high-\(\alpha\) heads.

**1x and budget.** Short decode target `303.45 / 68.55`. Cold prefill target `23,822 / 8,047 tok/s` from `13,102 / 4,426` if expert kernels occupy 60% of wall and accelerate 4×. Dictionaries `80 MiB`, indices `10 MiB`, thresholds/metadata budget `4 MiB`, scratch `≤16 MiB`. Worst-case dictionary reads `5 MiB/prompt token` over 40 layers and eight routes. Roughly `5.24M` vector-element additions/token versus `2.01G` routed projection FLOPs/token. Charge gather latency, conversion, and scales.

**28-minute kill.** First profile cold PF32K Max-Q and PF16K Spark. Time real routed lookups including cache misses. Kill if measured Amdahl ceiling misses `22,100 / 6,839`. Quality screen on substituted early/middle/late layers requires full-vocabulary KL increase `≤0.002` and no needle loss. Whole-stack promotion additionally requires measured cold throughput, `19/20`, and `8/8` needles at 256K. Partial-layer quality alone earns no throughput claim.

### W11-P02 · Find exact QSA winners by walking coordinate-ranked postings

**Hook.** Stop computing sparse-indexer scores once every unseen block is mathematically unable to enter top-512. Prompt queries share sorted key postings, while each query gets its own stopping depth.

**Mechanism.** Per causal key segment, sort block IDs by each key coordinate. For query component \(q_{hj}\), traverse descending or ascending according to sign. Fully score a block on first encounter. Frontier values bound every unseen dot product by \(L_h\le q_h^\top k\le U_h\). For native score \(\sum_h w_h\operatorname{ReLU}(q_h^\top k)\), unseen upper bound is
\[
U=\sum_{w_h\ge0}w_h\operatorname{ReLU}(U_h)+
\sum_{w_h<0}w_h\operatorname{ReLU}(L_h).
\]
Stop only below the exact 512th score, with outward rounding and native tie order. Maintain sorted lists per completed segment and score the causal fringe directly. On loose bounds, switch to the native scan and charge both passes. [Fagin, Lotem and Naor](https://arxiv.org/abs/cs/0204046)

**1x and budget.** Short decode target `303.45 / 68.55`. If indexer plus selection owns 56% of cold wall and accelerates 4× **including index construction**, PF becomes `22,590 / 7,631 tok/s`. At 8,192 compressed blocks, one shared 128-coordinate key head requires `2 MiB/layer` of 16-bit postings. Ten layers use `20 MiB` plus `≤16 MiB` scratch. Four 128-dimensional query heads cost about `1,024 FLOPs` per fully scored block. At 15% visitation, `1.26 MFLOP/query/layer` plus frontier work.

**18-minute kill.** Profile first. Even infinite acceleration fails on Max-Q if eligible share is `≤40.72%` at `13,102`. Spark floor is `35.28%` at `4,426`. Kill immediately below either floor. Otherwise require identical sorted top-512 IDs on `4,096` rows including ties and causal edges, measured cold throughput above both bars, and peak extra memory `<64 MiB`. Broad coordinate tails are the likely failure mode.

## 6. Two extreme-context and lossless-KV moonshots

### W11-L01 · Restore native value bytes with binary-rank residual pages

**Hook.** Keep the working `FWHT-16 + LOGNORMAL-DEBIAS` cache. Spend remaining VRAM on exact native value bytes for four layers, provided their reconstruction errors share bit patterns across tokens and channels.

**Mechanism.** For each native FP8 value byte \(v\), compute \(e=v\oplus\operatorname{bits}(\mathrm{FP8}(\widehat v))\) using the frozen decoder. For each `16-token × 16-channel` patch, transpose residual bytes into eight binary matrices. Encode each matrix by exact \(\mathrm{GF}(2)\) elimination \(M=AB\), using `32r` factor bits for rank \(r\). Choose rank payload, all-zero tag, or raw 256 bits by encoded size. Reconstruct with XOR/AND, then restore original bytes. Freeze four layers on independent calibration. Native bit identity applies to those protected values. Remaining keys and values follow the existing quant.

**1x and budget.** Max-Q target `≥219.22 tok/s` at 262K versus `223.69`; Spark target `≥0.98×` chip-local long-context control. Quality target `17→19/20`, preserving `12/12` math. Four layers × two KV heads × 256 channels gives `2,048 raw B/token`. At `C4×262,144`, raw sidecar is `2 GiB`. Encoded budget `≤1,152 B/token` **including tags and offsets**, or `1.125 GiB`; `22.78 + 1.125 = 23.905 GiB` before extra scratch. Cap scratch `32 MiB`. For rank \(r\), decode one 16-bit output row with at most \(r\) masked XORs per plane.

**26-minute kill.** Measure true encoded size on 65,536 held-out tokens first. Kill above `1,152 B/token`, including raw escapes. Require zero byte mismatches, allocator peak `≤24 GiB` at C4@262K, speed gate, `19/20`, `12/12` math, and 255K needle pass. Random-looking low mantissa bits can kill this in the first minute.

### W11-L02 · Retrieve the declaration visible at a use site across 8M tokens

**Hook.** A million-token code archive can contain thousands of identical identifiers. Retrieve the declaration whose binding is live at the specified use, including nested shadowing and later redeclarations.

**Mechanism.** Parse a declared lexical language during ingestion. For each binding, record canonical identifier, visibility start \(s\), exclusive end \(e\), and payload offset. Group by interned identifier, sort by \(s\), and build a segment tree over maximum \(e\). For use position \(t\), restrict to \(s\le t\), then descend right-first through nodes with \(\max e>t\). Latest visible start wins under the declared shadowing semantics. Define same-position priority in the parser. Return original declaration bytes and source offsets. Dynamic scope, imports, and macro expansion require explicit language rules before admission.

**1x and budget.** Evidence-window decode target `303.45 / 68.55 tok/s`. At `8,388,608` source tokens, 32-bit tape `32 MiB`. For `2²⁰` declarations, four 32-bit fields/record `16 MiB`, tree `8 MiB`, directory/string budget `16 MiB`: `≤72 MiB` host index plus lossless source bytes. Query costs about 20 tree levels and zero GPU search FLOPs. Feed at most 2,048 evidence tokens: `20 MiB` native FP8 QSA KV plus `60 MiB` F32 GDN state, before measured runtime, indexer, and draft overhead. Target `100%` exact scoped needles at 8M and `≤24 GiB` device peak using the quant arm. Report retrieval latency and evidence prefill separately. This extends archive recall beyond the configured `1,048,576` native positions.

**24-minute kill.** Generate 8M tokens with 100,000 same-name decoys. Issue 256 held-out queries spanning nested scopes, sibling scopes, use-before-declaration, and expired bindings. Require `256/256` correct binding IDs and byte-exact payloads against an independent interpreter, `p99 <2 ms` host lookup, GPU peak `≤24 GiB`, and `≥99%` matched evidence-window decode speed on both chips. One out-of-scope answer kills the recall claim.