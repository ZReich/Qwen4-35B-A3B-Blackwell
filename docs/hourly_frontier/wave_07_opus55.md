never write state.
- **Determinism.** Each row's dot products keep the original reduction order. Only the cross-shard norm sum changes order, and it uses a fixed tree.

**HC fold.**
- **Prologue.** In the in_proj prologue, every CTA redundantly computes this sublayer's dynamic-HC scalars from `H ∈ R^{n×2048}`: input mix α, write gains β, and the RMS of `x = αᵀH`. That is a 16 KB read and about 65K MACs.
- **Epilogue.** The out_proj epilogue writes `H'[s, j] = Σ_r A[s,r] H[r,j] + β_s y_j` for its column tile. Standalone HC kernels drop to zero.

**Gain and budget (C1 plain, 8.21 ms/token).**
- GDN drops from 2.68 to about 0.40 ms (126 MB at ~1.2 TB/s, plus 30 × ~10 µs latency).
- HC drops from 0.87 to about 0.08 ms.
- Total falls to about 5.15 ms: plain goes from 122 to about 195 tok/s, and DFlash2 C1 from 226 to about 340-360.
- **sm_120:** J/token falls about 25%, staying inside the 192-244 W band.
- **sm_121:** 48 SMs already host 32 CTAs (67%). 64 shards give about 1.5× on GDN, and the BFP15 floor is 0.23 ms per token. Expect +10-15% decode.

**Kill test (20 min).** Microbench one GDN layer at T=1 and T=8 against `fn_gdn_fused`.
- **PASS:** at least 4× lower latency, max |Δ| ≤ 2 ulp, end-to-end plain C1 +30%, EXACT_SMOKE 0/4.
- **KILL:** under 2× kernel speedup, a cluster barrier costing more than 3 µs per layer, or any flip.

### W7-D02 · PROBE-GUILLOTINE: cut doomed verify positions halfway through the network

**Hook.** A draft position that will be rejected still pays for its experts in all 40 layers. A one-dot-product probe at layer 12 or 20 predicts rejection. Dropping the doomed tail from the remaining layers is lossless, because earlier positions never depend on later ones.

**Lossless argument.** Positions before the cut `c` depend only on positions before `c`: attention is causal, GDN is causal and MoE is per-token. Cutting positions `≥ c` at layer m leaves their logits exact. The engine emits `min(A, c)` accepted tokens plus the exact target token at that point. The output distribution equals the target's; only acceptance length can shrink. Bit-identity additionally requires row-count-invariant GEMMs, so EXACT_SMOKE is the gate.

**Probe at m ∈ {12, 20, 28}.**
- **Features:** logit-lens score `z_j = w_{d_j}ᵀ RMSNorm(h_j^m)` (one 2 KB lm_head row), drafter confidence `p_j^D`, position j, and the previous position's `z`.
- **Model:** logistic `P(accept_j)`, with survival `Σ_j = Π_{i≤j} P_i`.
- **Union-priced cut:** `c* = argmax_c (Σ_{j<c} Σ_j + 1) / Bytes_{>m}(c)`, where `Bytes_{>m}(c) = Σ_{ℓ>m} |U_ℓ(<c)| × 3 MiB + non-expert bytes`.

**Gain and budget.** Example: T = 8, mean acceptance 3.2, |U(8)| = 34 and |U(4)| = 21, cut at m = 12. That saves 28 × 13 × 3 MiB = 1.09 GB of about 5.7 GB per step, or −19% bytes.
- **sm_120:** +18-24% DFlash2. 226 rises to about 270 alone, and to about 420 stacked on D01. Probe cost is about 48 KB per step.
- **sm_121:** this platform is more bandwidth-bound, so expect about +18-20%.
- **Honest gap:** D01 and D02 together do not reach 606.8. That target still needs NVFP4- or EXL3-class byte reduction.

**Kill test.**
1. **Offline (10 min).** Log 2K verify steps and train on 1.5K. **PASS:** rejection AUC ≥ 0.85 at m = 20, and simulated bytes per accepted token −15% with acceptance loss ≤ 3%.
2. **Online (15 min).** **PASS:** C1 +12% with greedy outputs unchanged on 200 prompts. **KILL:** AUC under 0.75, net gain under 5%, or any output change.

---

## 5. Prefill speed

### W7-P01 · WIDTH-HORIZON: distant prompt tokens get fewer experts

**Hook.** The last few thousand prompt tokens decide the answer; token 3,000 of a 64K prompt only needs to be good enough to be found and read. Give far tokens a narrower expert set chosen by gate mass, and keep decode exactly top-8.

**Mechanism.**
- **Width rule.** For a prompt token at distance `δ = N − p`: `k(p) = min{k ≥ k_min : Σ_{i≤k} g_(i) ≥ π(δ) Σ_{i≤8} g_(i)}`.
- **Schedule.** `π = 1` for `δ ≤ 4096`. Beyond that, `π = 0.90` with `k_min = 4`. Kept gates are renormalized, and the shared expert always runs.
- Grouped GEMM is unchanged; there are simply fewer rows.

**FLOP math.** Per token, experts take 2.3 GFLOP, GDN projections 2.0 and attention projections 0.26, about 4.5 GFLOP total. An average of k = 5.2 on far tokens cuts experts 31%, about −16% of total.
- **sm_120:** 12.6K rises to about 14.5-15K tok/s. The 300 W cap turns saved tensor work into clock headroom. This does not reach 25K alone; it stacks with FP4-SWEEP and H-STAGE-FP4.
- **sm_121:** small chunks are weight-read-bound, so expect only 5-8% unless chunks are 8K or larger.

**Kill test (25 min).** Prefill 20 RULER-style prompts at 32K, 64K and 131K, plus the 262K needle. Then decode 64 tokens exactly.
- **PASS:** +12% prefill, first-64-token decode KLD ≤ 0.005 against exact prefill, needle PASS, and the multi-hop subset within −1.
- **KILL:** KLD above 0.01, any needle miss, or under 8% gain. That last case means prefill is not expert-bound, so profile it first.

### W7-P02 · REFINE-BEHIND: approximate prefill now, exact prefill in the tool's shadow

**Hook.** Agents spend seconds waiting on tools while the GPU idles. Prefill each tool output with a fast approximate path and start decoding immediately. Then swap in exact KV and state during the next tool wait, so every later turn runs on exact context.

**Mechanism.**
1. Fast-prefill the append `[s, s+n)`, using WIDTH-HORIZON with `k_min = 2`, FP4-SWEEP, or both. Mark it provisional, along with the tokens this turn generates.
2. In the next idle window, restore the turn-boundary GDN snapshot (30 MiB BFP15). Exact-prefill `[s, now)` into a shadow KV/state buffer, then swap pointers atomically.
3. If no idle window arrives in time, merge the refinement into the next prefill. That never costs more than an exact-only baseline.

**Gain and budget.**
- Critical-path prefill is 1.5-2× faster. Effective tok/s goes from 12.6K to about 20-25K on sm_120 and from 4.6K to about 7-9K on sm_121.
- Total GPU work rises by about 50-60% of prefill, all in idle time.
- VRAM: about 40 MiB of shadow KV per 4K append, plus the snapshot.
- After refinement, state is bit-identical to an exact pipeline, verified by hash.

**Kill test (30 min).** Use 20 recorded agentic sessions with real tool latencies, plus a 15-task replay.
- **PASS:** median critical-path prefill −35%, post-refinement hashes equal to an exact run, and solved count unchanged.
- **KILL:** idle windows cover under 60% of refinement work, or provisional turns change 2 or more task outcomes.

---

## 6. Extreme long context (1M to 8M)

### W7-L01 · INDEXER-EQUALIZER: undo the sparse indexer's distance bias

**Hook.** The QSA block indexer acts like a channel that attenuates far content. Needles beyond the trained range score lower and fall out of the top-B set even when attention would find them. Measure the attenuation with synthetic needles and equalize the scores, the way a modem equalizes a phone line.

**Mechanism.**
- **Sweep.** Place needles at log-spaced distances from 1K to 2M, using the deployed position-extrapolation rule to reach 2M-8M. For each indexer head, record the needle-block score `μ_s(Δ)`, its spread `σ_s`, and the non-needle spread `σ_n`.
- **MMSE equalizer.** Piecewise-linear in `log Δ` over 32 knots: `b(Δ) = ρ(Δ)[μ_s(Δ_ref) − μ_s(Δ)]`, with `ρ = σ_s²/(σ_s² + σ_n²)` so noise is never boosted. It is isotonic-constrained, and selection uses `s + b`.
- **Optional second equalizer** `b_attn` on the attention logits of selected blocks.
- Fit on half the needle templates and test on the rest.

**Gain and budget.** It uses under 10 KB of tables and one add per scored block on both GPUs. FP8 QSA KV, F32/BFP15 GDN state, DFlash2 and B are all unchanged, so bandwidth does not rise.
- **sm_120:** 2M tokens of KV is about 20 GiB.
- **sm_121:** 8M is about 80 GiB plus 21 GiB of EXL3, which fits in 128 GB (tight).
- Target: hit@B +15-30 pp at 1M-8M.

**Kill test (30 min).** Insert 200 distinct needles into one 2M haystack and prefill once (about 200 s). Re-score the indexer for all 200 queries and run 20 full decodes.
- **PASS:** hit@B +15 pp at 1M-2M, no regression above 1 pp at 128K or less, and at least 18 of 20 decodes exact.
- **KILL:** under +5 pp, or gains that vanish on held-out templates.

### W7-L02 · MOCKINGJAY-KV: Belady-imitating KV residency with exact KV always available

**Hook.** At 8M tokens the exact FP8 KV is 80 GiB. Keep all of it in host memory and keep the 15-20% that will be reused soon in VRAM. Choose that slice the way modern CPU caches do: learn from what Belady's optimal policy would have kept.

**Mechanism.**
- **Unit.** One 64-token block per layer and KV head, 64 KiB of FP8 K+V.
- **OPTgen.** Simulate Belady's MIN over the last 256 steps of QSA selections, and label each past access cache-friendly or cache-averse.
- **Predictor.** A hashed-perceptron table of 256 entries, updated online from OPTgen labels. Features: indexer-score EMA and slope, age, hit count, layer, head, a rare-or-numeric-token bit, and distance since the last hit. Output is an 8-bit reuse distance.
- **Evict** the block with the largest predicted time to next use. Averse insertions go straight to the eviction candidates.
- Prefetch from DFlash2 draft unions is complementary; this idea is the replacement policy.

**Gain and budget.**
- **sm_120:** a 16 GiB VRAM pool plus an 80 MB score index, with 80 GiB in pinned host RAM. Each step reads about 1,280 blocks. At a 98% hit rate, the misses are 1.6 MB, about 33 µs over PCIe5 and under 1% of a step. LRU at 90% would cost 164 µs.
- **sm_121:** 8M fits in LPDDR, so the tiers become LPDDR versus NVMe at 16M+.
- Needle exactness is unchanged; only latency varies.

**Kill test (30 min).** Record traces for 4 sequences of 2M tokens with 1K decode steps each. Simulate LRU, ARC, OPT and MOCKINGJAY at 5%, 10% and 20% capacity, then run the online prototype at 10%.
- **PASS:** closes at least 50% of the LRU-to-OPT miss gap, and online decode is at least 90% of all-in-VRAM speed.
- **KILL:** OPT does not have at least 2× fewer misses than LRU, or the predictor closes under 25% of the gap.

---

## Dedup map

| Idea | Nearest prior | Distinction |
|---|---|---|
| U01 STRIKE-RECORD | CDCL-DECODE, W5-EPS-SPAN, SM-UNDO | Keeps the correction and deletes only the error, to change behavior. Not a rewind, and not compression. |
| U02 GUIDE-STAR | CBF-LOGIT, FRONTDOOR | Closed-loop steering of the residual stream from verifier verdicts within one session. |
| U03 MACRO-MINT | Commuting Actions, Theorem Leases | MDL anti-unification mints new tools mid-session. |
| U04 EBBINGHAUS-PIN | INDUCTION-PIN | Attention-mass-triggered rehearsal that must beat an equal-cost fixed-interval control. |
| Q01 TIDE-REFINE | SIGNIFICANCE-SPLIT | Session working-set cache of refinement planes, with no per-token PCIe streaming. |
| Q02 NGRAM-ERRATA | MEAN-FIELD-BIAS, Token ROM | Error correction indexed by bigram rather than by expert. |
| Z01 SINK-PATCH | TAP-ALIGN, E21 | Learned sink KV and GDN `S_0` as a query-dependent bias channel. Weights untouched. |
| Z02 ACCUMULATOR-LEDGER | GROUP-TEST TRIAGE, LOOP-GAIN | Targets non-weight numerics; GDN state precision tiered by time constant. |
| D01 ROW-CLUSTER GDN | DSM-PINNED, W6-P02 | Row separability changes parallelism from 32 to 256 CTAs; HC is deleted algebraically, not re-laid out. |
| D02 PROBE-GUILLOTINE | UNION-ELASTIC, L35-ASYNC | Lossless cut decided mid-forward from the target's own hidden states. |
| P01 WIDTH-HORIZON | PRECISION-HORIZON, GATE-GRADED-FP4 | Distance grades the routing width, not the precision. |
| P02 REFINE-BEHIND | REMAT-FAULT | Exactness restored in idle time from approximate prefill; critical-path latency. |
| L01 INDEXER-EQUALIZER | CRT-FOLD-ROPE, HILBERT-AABB | MMSE equalization of indexer selection bias. |
| L02 MOCKINGJAY-KV | UNION-STREAM-KV, CERT-PAGE | Belady-imitation replacement policy; exact KV always reachable. |

## Run order by expected value per GPU-hour

1. **Z02**: 25 min, and its result decides whether Hard-20 needs weight bits at all.
2. **D01**: the largest measured bottleneck, deterministic, about 1.6× decode.
3. **D02**: lossless; the offline AUC check takes 10 min.
4. **Z01**, then **L02**, **Q01** and **L01**.
5. **U01** through **U04** run in parallel on capability benches.
6. **Q02** and **P01** last. They have the lowest priors, but their kill tests are cheap.