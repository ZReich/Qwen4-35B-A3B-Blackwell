## 1. Universal wildcard moonshots

All 14 entries are hypotheses. No Wave 8 silicon measurements. Chip pairs below are always `sm_120 / sm_121`. Every `1x` figure means one request on one device. Power budgets throughout are `≤300.00 W` GPU board power / `140 W` GB10 SoC design envelope. Measure Spark wall power separately, especially when CPU or storage participates. GPU screens have a 25-minute limit per chip with fixtures and kernels prepared. A timeout fails the screen. [NVIDIA DGX Spark hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

**W8-U01 · Sample an object by its construction history**

- **Hook.** Ask the model to describe how an object can be built. Let an integer sampler generate arbitrarily many valid examples, including sizes absent from the prompt.
- **Algorithm.** One `B=1` response emits a size-decreasing, unambiguous grammar. For product rule \(A\to BC\), tabulate \(N_A(n)=\sum_iN_B(i)N_C(n-i)\). Draw integer \(u\in[0,N_A(n))\), locate its production and split by cumulative counts, then recursively unrank both children. Distinct derivations must denote distinct objects. Check against independently enumerated small cases.
- **1x gain / budget.** Target `2.0× / 2.0×` objects/s on 32-object jobs. Generate ≤256 grammar tokens once versus ≥512 baseline output tokens. Additional GPU traffic, FLOPs and VRAM `0`. CPU cap `16 MiB`, \(O(|P|n^2)\) integer multiply-adds through size \(n=128\). Charge compilation and sampling to latency.
- **25-minute kill.** Run 24 grammar-to-generator tasks on one dense and one MoE model, sequentially. Require exact enumeration through size 8, zero duplicates in exhaustive unranking, ≥22/24 valid generators and ≥`2×` median end-to-end throughput on both chips. Ambiguous grammars fail even when sampled outputs look valid.

**W8-U02 · Generate a bidirectional editor with an undo law**

- **Hook.** A model often edits a rendered configuration correctly while silently deleting settings hidden from that view. Make preservation executable.
- **Algorithm.** One response emits a typed lens composed of field selection, unique-key joins, reorder and map. Interpreter implements `get(source)` and `put(source, edited_view)`. Require `put(s,get(s)) == s` and `get(put(s,v)) == v` over the declared edit domain. Preserve unmapped bytes using source spans. Reject duplicate keys, overlapping writable spans and unsupported insertions.
- **1x gain / budget.** Target `1.6× / 1.6×` completed edits/s across eight edits to one format. Budget 160 generated tokens for the lens versus 32 per ordinary edit. Added GPU `0 B`, `0 FLOPs`, `0 VRAM`. CPU work \(O(|s|+|v|)\) per edit, ≤`4 MiB` scratch for 1 MiB fixtures.
- **25-minute kill.** Twenty held-out formats, eight edits each, including invisible fields, reorderings and deletion. Require byte-exact preservation outside authorized spans, ≥152/160 correct edits, and ≥`1.6×` speed including failed compilations. One silently altered hidden field kills.

**W8-U03 · Make the model schedule memory with physical pebbles**

- **Hook.** For tensor programs that exceed memory, ask the model which intermediates to recompute. A cheap interpreter can prove the peak allocation before running the program.
- **Algorithm.** Extract the dependency DAG from the supplied program. Model emits `compute(v)` and `release(v)`. Interpreter allows computation only with all parents live, charges measured operator time on every execution, and counts output plus operator workspace before releasing inputs. Optimize recomputation time subject to a hard byte limit. Compare against both framework scheduling and greedy last-use release.
- **1x gain / budget.** Target `1.25× / 1.25×` completed workloads/s on spill-bound DAGs. For baseline time \(T\), require eliminated transfers minus recomputation and planning ≥`0.20T`. Planner ≤192 generated tokens, amortized over 16 executions. Additional planner VRAM `0`, CPU ≤`2 MiB`. Executor may spend ≤`15%` extra FLOPs to cut peak live bytes ≥`30%`.
- **25-minute kill.** Twelve unseen DAGs with measured workspaces and GPU memory capped at 70% of baseline peak. Require ≥10/12 feasible schedules, identical outputs, and ≥`1.25×` median wall-clock speed against the faster feasible control. Charge model planning and physical transfers.

**W8-U04 · Prove a whole sum by generating its boundary term**

- **Hook.** For symbolic sums, one short witness can replace thousands of generated arithmetic steps.
- **Algorithm.** For supplied rational or hypergeometric \(f(k)\), model emits rational \(r(k)\). Checker verifies \(r(k+1)f(k+1)/f(k)-r(k)=1\) by clearing denominators and exact polynomial arithmetic. Sum equals \(r(b+1)f(b+1)-r(a)f(a)\). Check original domain, poles and endpoint limits independently. Single trajectory, no expert-union expansion.
- **1x gain / budget.** Target `2.5× / 2.5×` solved instances/s on the eligible family. Budget 96 witness tokens versus 240 derivation tokens. Additional GPU `0 B`, `0 FLOPs`, `0 VRAM`. Cap polynomial degree at 16, coefficient width at 512 bits, checker memory at `2 MiB`.
- **25-minute kill.** Forty-eight unseen sums including 12 pole traps or instances outside the witness family. Require zero false proofs, ≥30/36 valid witnesses on eligible inputs, and ≥`2.5×` solved instances/s with abstentions charged.

## 2. Aggressive quantization and ultra-small sizing

Two distinct quality gates apply. Token agreement must exceed `98.15%` on the same held-out prefixes. Task recovery must exceed `99.6%` under matched `xhigh` settings. Using the published rounded base average `84.97`, that requires a three-task mean above `84.6301`. The source uses ten AIME25 runs and three each for GPQA-D and LCB v6. Both proposals budget against `34.53B` transformer weights. Both retain the separate `40.96 GB` BF16 n-gram table and `1.02 GB` token embedding in host memory. On Spark those bytes count toward physical UMA usage. The `8/16 GiB` targets refer to accelerator working sets. [GSQ-RCO model card and evaluation protocol](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

**W8-Q01 · Encode weight magnitude in the distance between sign changes**

- **Hook.** Give each routed weight one explicit sign bit. Make the spacing of nearby sign changes carry magnitude information as well.
- **Algorithm.** Pack 256 signs per row segment. For position \(i\), let \(d_i=\min(3,\text{distance to nearest opposite sign})\), using distance 3 when none exists. Decode \(\hat w_i=s_i a_{\min(d_i,3)}\), with three FP16 magnitudes per segment. Fit signs and magnitudes jointly against held-out activation-weighted reconstruction. A sign flip changes only its radius-two neighborhood. GPU computes distance classes by shifted XOR/OR masks, then selects magnitudes in registers. No latent-image decoder or per-weight magnitude plane.
- **1x gain / budget.** Plain decode target `150 / 45 tok/s`; `+8.9%` against `137.7` on server1. Routed rate `1+48/256=1.1875 bpw`. With `32.21B` routed weights, the remaining `2.32B` must average ≤`5.79 bpw` including metadata to stay at `1.497 bpw` overall. Weight cap `6.02 GiB`, leaving `1.98 GiB` for all GPU runtime allocations at short context. About `150 MB` routed payload per plain token at `1.007B` active routed weights, plus dense traffic. Original GEMV FLOPs, ≤12 added integer mask operations per 32 weights.
- **25-minute kill.** Fit eight routed experts from each of four separated layers. Require hardware unpack ≥`75%` of native EXL3 effective weight/s, packed inventory ≤`1.497 bpw`, and held-out projection error no worse than the existing 2.633-bpw pack on at least 28/32 experts. Kill immediately if fitted sign runs carry no more magnitude information than shuffled runs. Full-pack promotion additionally requires both quality gates and measured peak ≤`8 GiB`.

**W8-Q02 · Pair opposite SwiGLU gates and store the gate once**

- **Hook.** Two expert neurons can share one gate dot product while retaining different input features and output directions. The identity \(\mathrm{SiLU}(-g)=\mathrm{SiLU}(g)-g\) makes the second activation cheap.
- **Algorithm.** Within each expert, minimum-cost-match neurons by calibrated cost of replacing \(g_i,g_j\) with \(g,-g\). Fit the shared gate and two independent up/down pairs against teacher expert outputs. Physically reorder matched neurons offline. Store five vectors per pair instead of six. Keep an ordinary unpaired tile whenever matching costs more than its assigned distortion budget. Preserve original routes.
- **1x gain / budget.** Plain target `155 / 48 tok/s`; `+12.6%` on server1. Fully paired 2.25-bit vectors cost `1.875` effective routed bpw. At 80% pairing, routed payload is `1.95 bpw`, about `245 MB` per plain token before metadata. Save one sixth of paired routed projection FLOPs, about `0.27 GFLOP/token` at 80% pairing. Whole-pack cap `2.35 bpw = 9.45 GiB`, leaving `6.55 GiB` for runtime under `16 GiB`.
- **25-minute kill.** Match 32 experts across early, middle and late layers. Require ≥80% viable pairing, ≥`1.12×` routed kernel speed on both chips, and no increase in held-out expert-output RMS versus existing EXL3 on ≥28/32 experts. Full-pack promotion requires both quality gates, `Hard-20 ≥19/20`, and measured peak ≤`16 GiB`. Randomly paired gates provide the negative control.

## 3. Failed-run zombie synergies and zero drift

**W8-Z01 · One decode graph with a device-resident call frame**

- **Hook.** The failed graph path paid for 122 captured variants. Move changing addresses and lengths into data so one executable can replay multiple shapes.
- **Algorithm.** Allocate fixed-address call frames containing row count, page-table pointer, valid mask, strides and destination epoch. Capture once per genuinely different kernel topology. Each kernel reads its frame and dispatches the original arithmetic specialization internally. Inactive CTAs return before any state access. Publish frames in stream order and recycle only after the completion event. Cap executable count at four.
- **1x gain / budget.** If eliminated launch gaps are 8% of wall time and frame handling costs 1%, `1/0.93 = 1.075×`, or `323 / 70.8 tok/s` from certified C1. Four `256 B` frames, executable-memory cap `32 MiB`, ≤`256 B` descriptor traffic per launch, zero added model FLOPs. Original row-specific accumulation order is part of the contract. [NVIDIA CUDA graph execution and update semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- **25-minute kill.** Alternate every supported verify width, page rollover and rejection position for 2,048 rounds. Require ≤4 executable graphs, zero stale-frame writes, six matching token SHAs, `19/20` with identical item outcomes, and ≥`5%` C1 gain on each chip. If a width needs a fifth topology, the proposed bound fails.

**W8-Z02 · Restore the exact bits discarded by INT8 GDN state**

- **Hook.** The INT8-state run accumulated `21.7×` drift because discarded bits entered the next recurrence. An exact integer residual can cancel that error before every update.
- **Algorithm.** For 32 FP32 state cells, store power-of-two scale, 32 INT8 predictions \(q_i\), and signed differences \(d_i=O(s_i)-O(2^e q_i)\), where \(O\) maps IEEE words bijectively to ordered integers. Zigzag-pack differences at the tile’s maximum width. Raw tile escape handles expansion, signed zero and exceptional values. Restore with integer addition and \(O^{-1}\) before the original FP32 recurrence. Induction gives identical state words if the update kernel preserves its arithmetic.
- **1x gain / budget.** Target `1.02× / 1.04×` C1 against an **FP32-state control**. At ≤`28 bits/cell` including header and escapes, each read/write of the 60 MiB FP32 state saves ≥`15 MiB` per complete read-plus-write cycle. Recurrence FLOPs unchanged. Budget ≤12 integer ops/cell each way and ≤`2 MiB` offsets/scratch. Also time against the certified packed-state path.
- **25-minute kill.** Replay 4,096 recorded state transitions, including long-context states. Require zero reconstructed-word mismatches, ≤`28 bits/cell`, both speed gains versus FP32, and C1 at least equal to the certified path before promotion. Require zero restart flips and identical `19/20` outcomes. High residual entropy alone can kill this idea.

## 4. Decode speed breakthroughs

Both use one DFlash2 candidate path with the existing target verifier. Let \(A\) be **committed** tokens per round, including any correction token, and \(t\) total round time including drafting, rerank, rollback and synchronization. `1x = ΣA/Σt`. At assumed sustained bandwidth `1,520 / 232 GB/s`, round bytes divided by bandwidth give a necessary timing floor. A headline win requires matched workload, output length, precision disclosure and power. Code and prose get separate rows.

**W8-D01 · Let confident suffix tokens help draft an uncertain prefix**

- **Hook.** A closing delimiter or phrase ending can be easy to predict before the preceding token. Feed those confident future guesses back to the drafter once, while the target still verifies left to right.
- **Algorithm.** First DFlash2 pass predicts eight masked positions. Freeze up to three nonadjacent positions with highest calibrated correctness, including at least one beyond position four. A distilled two-layer width-256 masked refiner updates remaining positions conditioned on those anchors and draft hidden states. Submit exactly one eight-token path. Train with deliberately wrong anchors so one bad suffix guess need not poison the prefix.
- **1x gain / budget.** Stretch point `620 / 125 tok/s` at \(A=5.0\), \(t≤8.06/40.00\) ms, about `2.06× / 1.90×` certified C1. Round DRAM caps `9.0 / 7.0 GB` leave `2.14 / 9.83 ms` beyond the bandwidth floor. Refiner cap `24 MiB`, `0.20 GFLOP/round`, zero extra target expert rows versus ordinary width-eight verification. Secondary targets `C8 1,320 / C4 210` aggregate tok/s.
- **25-minute kill.** Replay 4,096 disjoint code/prose rounds. First use oracle-correct suffix anchors with measured refiner latency. Kill if even that ceiling misses `606.84 / 119.8`. With predicted anchors, require live `1x >606.84 / >119.8`, matching greedy SHAs, no regression on either workload, and secondary throughput above certified `862.0 / 194.9`. Charge both draft passes.

**W8-D02 · Make common continuations single drafter decisions**

- **Hook.** Predicting six common tokens as six separate decisions compounds errors. Let a small phrase head win or abstain before ordinary DFlash2 verification.
- **Algorithm.** Mine overlapping 3–12-token phrases from training data disjoint from evaluation. Keep 8,192 phrases ranked by held-out accepted tokens per byte. A width-256 projection scores complete phrases plus abstention from the current draft state. On a hit, expand one phrase into native token IDs and verify causally. On abstention, run ordinary DFlash2. Target vocabulary, tokenizer and correction logic stay canonical. Phrase admission uses expected **verified prefix length**, so a bad last token still has a well-defined cost.
- **1x gain / budget.** Stretch point `625 / 125 tok/s` at workload-average \(A=5.5\), \(t≤8.8/44.0\) ms including misses. FP16 phrase matrix `4 MiB`, token table ≤`384 KiB`, head `4.19 MFLOP/attempt` plus input projection. Round DRAM caps `9.5 / 7.5 GB`, including the actual expert union. Secondary targets `C8 1,310 / C4 215`.
- **25-minute kill.** On 100K unseen generated tokens per domain, compute an oracle that picks the longest eligible phrase at each visited prefix. Replay its actual round widths and union costs. Kill if the oracle misses either target. Learned selector must then exceed `606.84 / 119.8` live on the matched benchmark, keep all six SHAs, and beat certified secondary throughput. Report phrase hit rate and overall \(A\) separately.

## 5. Prefill speed breakthroughs

Cold, single-request prefill. Charge PLE, routing, indexer, state writes and final logits. Compare `32K / 16K` on server1 / Spark and publish both lengths on both chips. From `13,102 / 4,523`, reaching `22,100 / 7,000` needs at least `1.687× / 1.548×`; use actual matched-length controls when applying those gates. [Basalt workload and release configurations](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)

**W8-P01 · Balance sparse weights across both axes of every tile**

- **Hook.** Independent 2:4 pruning can repeatedly damage the same input channel. Force every four-row group to preserve each input twice, then refit surviving weights.
- **Algorithm.** In each `4×4` weight tile, choose binary mask \(M\) with every row and column sum equal to two. Solve the 16-edge maximum-weight bipartite b-matching using calibrated deletion costs. Refit eight survivors against original layer outputs. Apply to eligible **dense and routed** projections. Compile static sparse FP8 MMA weights ahead of time. Router, recurrent arithmetic and indexer remain canonical. [NVIDIA structured sparse MMA formats](https://docs.nvidia.com/cuda/cusparselt/types.html)
- **1x gain / budget.** Target `22,500 / 7,150` prefill tok/s. Sparse FP8 payload approximately `10 B` per original 16-weight tile at four metadata bits per quartet, before scales/alignment. Half the eligible multiply-adds. At measured sparse kernel speedup `1.9×`, Amdahl requires eligible fractions ≥`88.2% / 77.6%` of baseline time for those point estimates. Packed weights replace originals during prefill. Scratch cap `256 MiB`.
- **25-minute kill.** Profile cold baseline first. Kill if eligible time misses either fraction, even with perfect quality. Otherwise replay real grouped shapes and six converted layers. Require weighted kernel speedup ≥`1.9×`, held-out mixed-model KL ≤`0.015`, and no needle miss. Only a full converted run above `22.1K / 7K`, with `Hard-20 ≥19/20`, clears the end-to-end gate.

**W8-P02 · Narrow the prompt residual stream while keeping native decode-state dimensions**

- **Hook.** Shrink the vector carried between prompt layers. Keep every selected expert, KV head and GDN state dimension so the original decoder can consume the result.
- **Algorithm.** Train a prompt-only student with residual width \(r=1024\) versus \(d=2048\), including four narrower HC streams. Fit embeddings and all residual-facing maps at width \(r\). Keep native Q/K/V, GDN key/value widths, expert intermediate widths and state tensor layouts. Distill block outputs and state trajectories on disjoint calibration prompts. At handoff, use the native target for the final 128 prompt tokens and all generation. Student-produced state is approximate.
- **1x gain / budget.** Target `22,400 / 7,100` prefill tok/s. Maps with one residual axis halve FLOPs; maps with two quarter them. Fixed QSA/GDN state work remains. BF16 four-stream residual saves `8 KiB/token` per materialization, or `256 MiB` per 32K buffer. Budget ≤`18 GiB` extra resident student weights, ≤`512 MiB` scratch. Full weighted timing must retain ≤`58.5% / 63.7%` of control time including native tail.
- **25-minute kill.** Run a shape-identical random-weight student first. Kill if its cold timings miss `22.1K / 7K`; training cannot fix a shape ceiling. With a trained four-layer splice, require GDN relative RMS ≤`0.02` at 512 tokens, ≤`0.05` at 32K, router Jaccard ≥`0.95`, and 8/8 planted needles. Full student must repeat those checks and retain `19/20`.

## 6. Extreme long context and KV

**W8-C01 · Send attention queries to the archived values**

- **Hook.** Once QSA selects old tokens, moving their KV back to the GPU can cost more than returning the attention result. Execute the selected dot products beside the archive.
- **Algorithm.** GPU computes canonical indexer selections. Send selected IDs and query heads to CPU workers owning position-striped KV slabs. Each worker computes per-tile maximum, denominator and weighted-value numerator. Reproduce the reference tile boundaries and reduction order, including ties, rounding and exponent implementation. Return partials for the final merge. Any arithmetic mismatch fails the exact path. On Spark, charge CPU and GPU contention against the same LPDDR bandwidth.
- **1x gain / budget.** At `8,388,608` tokens, target `40 / 15` decode tok/s and ≥`1.15×` an exact host-gather control. Ten layers × two KV heads × 256 dimensions × K/V cost `80 GiB` at one byte/component, before scales; BF16 doubles that. A one-byte, 128-dimensional index key per four positions costs another `2.5 GiB` across ten layers. At 2,048 selected tokens/layer, baseline gather reads `20 MiB/token`; attention costs about `0.336 GFLOP/token` for 16 query heads. GPU archive-working-set cap `3.5 GiB`. On Spark, full FP8 KV plus BF16 PLE, weights and OS exceed practical UMA capacity. Budget cold slabs or PLE on SSD and charge every physical read.
- **25-minute kill.** Replay captured queries against physically populated 8M slabs, randomized across depth, with the actual storage tier enabled. Require zero attention-output word mismatches over 1,024 queries, p95 full-token latency ≤`25 / 66.7 ms`, and ≥`1.15×` over gather. Separately require identical `19/20` and fresh 5/5 needles at 8M before claiming recall. Native config stops at `1,048,576`; archive capacity alone establishes no positional extrapolation.

**W8-C02 · Find the first threshold crossing even after millions of reversals**

- **Hook.** Retrieve the original record where a running balance first exceeded a threshold chosen **after** ingestion. Negative adjustments defeat ordinary binary search on prefix totals.
- **Algorithm.** For each block of 256 signed records store \((s,m)\), total delta and maximum nonempty prefix sum. Compose adjacent blocks as \((s_1+s_2,\max(m_1,s_1+m_2))\). To find the first crossing from any starting record, scan the partial block, then descend the segment tree into the earliest subtree whose entering balance plus \(m\) exceeds the threshold. Verify the winning record against original bytes. Feed its source window to the model. Use ordinary native context for queries outside this typed operation.
- **1x gain / budget.** Target `1.5× / 1.5×` completed supported queries/s versus rescanning an 8M-record ledger, including answer generation. At `2²³` records, `32,768` leaves, fewer than `65,536` nodes, two signed 128-bit fields/node: `<2 MiB` tree. `32 MiB` for 32-bit source offsets when archive <4 GiB. Query ≤`2×256` boundary records plus \(O(\log n)\) summaries. Host index, zero index VRAM, zero added model FLOPs, ≤2,048 evidence tokens of native KV. An 8M-record fixture covers at least 8M tokens.
- **25-minute kill.** Build from raw input once. Run 1,000 hidden queries with reversals, equal thresholds, crossings inside records near block boundaries and no-crossing cases. Require `1,000/1,000` exact source offsets against a signed-128-bit scan, 20/20 exact quoted payloads, `Hard-20` item-for-item unchanged through ordinary dispatch, and ≥`1.5×` end-to-end over 100 queries **including ingestion**. This result applies to threshold-crossing needles; unrestricted 8M model recall remains a separate experiment.