# Hourly Frontier Research Wave 1

Shared basis for every byte count below. Public `Qwen/Qwen3-30B-A3B` `config.json` (retrieved this session), used as the stand-in for `Qwen4-35B-A3B`. Swap in the real `config.json` before a run. Thresholds are ratios, so they survive the swap. Absolute bytes scale with parameter count (`35/30.54 ≈ 1.15×` if the new model is 35B with the same shape family).

| Symbol | Value | Role |
|---|---|---|
| \(d\) | 2048 | hidden size |
| \(m\) | 768 | `moe_intermediate_size` |
| \(L\) | 48 | layers, every layer is MoE (`decoder_sparse_step = 1`) |
| \(E, K\) | 128, 8 | experts, `num_experts_per_tok` |
| \(n_{kv}, d_h\) | 4, 128 | GQA |
| \(V\) | 151936 | untied `lm_head` |
| Expert tensor | \(3dm = 4{,}718{,}592\) | gate, up, down |
| All experts | \(29.00\)B | |
| Attention | \(0.906\)B | Q, K, V, O |
| Embed + lm_head | \(0.622\)B | |
| **Total** | **\(30.54\)B** | |
| **Active / token** | **\(2.731\)B** | 8 experts + all attention + routers |
| bf16 KV | **96 KiB/token** | \(L \cdot 2 \cdot n_{kv} \cdot d_h \cdot 2 = 98{,}304\) bytes. 128 Ki tokens = 12 GiB. 2 Mi tokens = 183.1 GiB |

Weight-only decode ceiling, active weights, ignoring KV:

\[
B(b) = 2.731\times 10^9 \cdot b / 8
\]

| bpw | bytes/token | sm_120 cap (1792 GB/s) | sm_121 cap (273 GB/s) |
|---|---|---|---|
| 2.0 | 682.8 MB | 2624 tok/s | 400 tok/s |
| 1.5 | 512.1 MB | 3499 tok/s | 533 tok/s |

KV reads dominate once the context is long. At \(T\) tokens the bf16 KV read is \(T \times 96\) KiB. At 32 Ki tokens that is 3.0 GiB/token: sm_120 cap 597 tok/s, sm_121 cap 91 tok/s, before weights.

Definitions used by every kill test:

- \(\mathrm{KLD}_{net} = \frac{1}{N}\sum_t \mathrm{KL}\big(\mathrm{softmax}(z^{fp16}_t)\,\|\,\mathrm{softmax}(z^{cand}_t)\big)\), natural log, teacher-forced on the fp16 token.
- \(n_{10} =\) fraction of those tokens whose fp16 argmax is outside the candidate top-10.
- Hard replay: 50 GSM8K + 20 MATH items, capped at 256 teacher-forced tokens, fp16 logits cached on the first pass. Reuse the cache across ideas.
- Baseline quant: the current TensorFold EXL3/QTIP checkpoint. "Same bytes" means measured parameter bytes within 1%.

Each test has a Gate A that is allowed to kill the idea before any long GPU run. Hybrid linear+softmax models use the same formulas with \(L_{full}\) in place of \(L\) for KV, and may feed CGSSA landmarks from the linear gate. Qwen3-30B-A3B has no linear gate and no sliding window.

Dedup, nearest catalog neighbor only: HCRS ≠ EXP-191 / QTIP bit-planes; NST ≠ NEON-06; BKSC ≠ server NOWAIT logit bias; TNRC ≠ NEON-14; EAHM ≠ DIFF-MIRROR; RLA ≠ Jaccard tile-packing and ≠ FREE_RIDE; CGSSA ≠ SWA shrink; LMWS ≠ `PROMPT_ROWS=8192` and ≠ the 4-layer megakernel; SGEA ≠ ANCHOR2 and ≠ ASTRA-24; ECPKV ≠ 128B interleaved KV and ≠ BFP15 GDN; KLJ and RTEA have no catalog neighbor. Stack nothing until an idea passes alone.

---

## Axis 1 — Ultra-small quant (≤ 12–16 GiB, ≤ 2 bpw)

### W1-Q1 — HCRS (Hot-Column Residual Spikes)

**Hook.** A 1.5 bpw store of \(W\) is wrong mostly on the input coordinates that are large *right now*. Those coordinates are a few percent of \(d\), and they change every token, so a static outlier channel (the usual fix) spends bits on columns that are cold on this token. HCRS stores, per column, the \(B\) biggest reconstruction residuals and adds them back only for the hot columns. The gather is far too small to move decode bandwidth. It applies to every GEMM in every open MoE (the expert and the attention projections). It is untried here because sparse residual stores have been treated as a bandwidth tax. The tax is under 0.1% of expert traffic, which removes that objection.

**Math.** For \(W \in \mathbb{R}^{m \times d}\), \(y = Wx\), \(\Delta = W - W_q\). Column \(j\): keep the \(B=4\) row indices with largest \(|\Delta_{ij}|\), each as `uint16` index + `int8` residual.

\[
c = \sum_{j \in H} \sum_{i \in S_j} e_i \, \Delta_{ij} \, x_j, \qquad y_{out} = y_q + c
\]

\[
H = \{ j : |x_j| \ge q_{1-\eta}(|x|) \}, \quad \eta = 0.10
\]

Remaining error, evaluated not estimated:

\[
\|e\|_2 \le \sum_{j \in H} |x_j|\,\|\Delta_{:j,\,S_j^c}\|_2 + \sum_{j \notin H} |x_j|\,\|\Delta_{:j}\|_2
\]

Storage per expert: gate \(24{,}576\) + up \(24{,}576\) + down \(9{,}216\) = \(58{,}368\) bytes = **0.099 bpw** on expert tensors. Model-wide spike table: \(128 \times 48 \times 58{,}368 = 342\) MiB. A 1.50 bpw base on 30.54B is 5.72 GB. With spikes: **6.06 GB**. Active-byte overhead at runtime: \(0.10 \times 8 \times 58{,}368 = 46\) KB/token, against ~512 MB of 1.5 bpw active weights (**0.009%**).

**Gain and cost.** Quality at a 6.1 GB weight footprint (fits 12 GiB cards with several GiB left for KV). sm_120 and sm_121 both pay the same 46 KB/token. No extra GEMM. Decode ceiling stays on the 1.5 bpw row of the table above. sm_121 does not grow a PCIe path: spikes live next to the expert.

**30-minute kill.** Gate A, 64 calibration vectors, CPU, on 32 experts: median realized \(\|e\|_2/\|y\|_2 \le 0.02\) and hot-column captured \(\|\Delta\|^2 \ge 80\%\). Kill otherwise, no GPU. Gate B: same-byte EXL3/QTIP vs HCRS on the hard replay. Pass: \(\mathrm{KLD}_{net}\) down ≥ 25% relative, \(n_{10}\) down ≥ 20% relative, GSM8K exact-match drop vs fp16 ≤ 1.5 points on these 50 items. Negative control: apply the same number of residual bytes to the *coldest* columns. That control must *not* match the hot-column KLD drop (require hot ≤ 0.7 × cold KLD). If cold matches hot, the "hot column" claim is false and the idea dies even if KLD moved.

### W1-Q2 — NST (Lag-4 Noise-Shaped Ternary)

**Hook.** Ternary \(\{-1,0,1\}\) is 1.585 bits of information and packs in a 2-bit container. Plain magnitude rounding throws the error at whatever coordinate the weight happened to sit on. NST shapes that error with a 4-tap filter along each row, after sorting coordinates by the top eigenvector of the *activation* Gram, so the error lands where this layer's inputs are weak. Convert-time only. Inference is a dense 2-bit GEMV. Universal across expert and attention GEMMs.

This is the low-variance cousin of a direction this lab already killed. NEON-06 fit a truncated lag-24 Bode Hessian and died of estimator variance. NST fits **four scalars per tensor**, on the activation Gram, and does not form a loss Hessian, an LDLQ pass, a \(g_{scale}\), or an E8 lattice.

**Math.** Stream \(G \approx FF^\top\), \(F \in \mathbb{R}^{d \times 32}\), from 512 sequences. Power-iterate the leading eigenvector \(v\) (20 steps). Reorder every row's input axis by argsort(\(v\)). One permutation per layer, `uint16[2048]`, 4 KiB, shared by all experts. Stored layout is the permuted layout, so inference has no gather.

Quantizer, causal along the permuted row, 4 taps \(a \in \mathbb{R}^4\) shared per tensor:

\[
q_i = s \cdot \mathrm{clip}\big(\mathrm{round}((w_i - \textstyle\sum_{k=1}^{4} a_k e_{i-k})/s),\,-1,\,1\big), \quad e_i = q_i - w_i
\]

\(s\) is one bf16 scale per row (overhead \(16/2048 < 1\%\)). Fit \(a\) by coordinate descent to minimize \(\|(W-Q)F\|_F\) on a 10k-row sample. Inference ignores \(a\) and \(e\). Container is 2.00 bpw: **7.63 GB** for 30.54B.

**Gain and cost.** Versus a 4 bpw store, weight traffic halves and the decode ceiling doubles (sm_120 ~5248 tok/s, sm_121 ~800 tok/s, weights only). Versus an existing 2 bpw QTIP, the claim is KLD at matched bytes, not a smaller file. Both chips run the same kernel: unpack 2-bit to int8 in SRAM, int8 MMA. sm_121's 273 GB/s makes the 2-vs-4 bpw traffic cut the whole game; sm_120 has the same cut and more room for the unpack.

**30-minute kill.** Gate A, 32 experts, no model load: NST output MSE ≤ 0.70 × magnitude-rounding ternary MSE, and ≤ 0.85 × "round each row independently with its own scale" MSE. Kill if the 4 taps don't beat magnitude rounding by that 15%. Gate B, hard replay at matched 2.00 bpw vs current EXL3/QTIP: pass if \(\mathrm{KLD}_{net} \le 0.80\) × QTIP and \(n_{10} \le 0.02\) absolute and ≤ QTIP's \(n_{10}\). Kill if \(\mathrm{KLD}_{net} > 0.08\) absolute against fp16. Negative control: shuffle \(v\) before the argsort. Shuffled NST must be ≥ 10% *worse* in Gate A MSE than real NST. If the shuffle matches, the permutation is cargo and the idea dies.

---

## Axis 2 — Zero drift (\(\mathrm{KLD}_{net} \to 0\), \(n_{10} \to 0\))

### W1-Z1 — BKSC (Boundary-KL Sylvester Corrector)

**Hook.** Almost all of \(\mathrm{KLD}_{net}\) on a hard set sits on tokens where fp16 itself is unsure. High-confidence tokens are cheap to match and do not decide a proof. BKSC fits a rank-8 residual correction \(h \leftarrow h + ABh\) using only tokens whose fp16 top-1 probability lies in \([0.3, 0.7]\), and it is accepted only if non-boundary tokens stay put. Eight linear layers, closed form, no backprop through the model. Applies to any residual MoE, quantized or not.

Nearest catalog entry is the killed server NOWAIT *output* logit bias. BKSC never touches logits. It is a hidden-state map fit offline.

**Math.** Boundary index set on the calibration split:

\[
\mathcal{B} = \{ t : 0.3 < p_{fp16}(y_t \mid \text{ctx}) < 0.7 \}
\]

Per corrected layer, \(A \in \mathbb{R}^{d \times 8}\), \(B \in \mathbb{R}^{8 \times d}\), \(32{,}768\) parameters. Four alternating least-squares sweeps on the teacher residual \(\rho_t = h^{fp16}_t - h^{q}_t\):

- Fix \(B\), set \(u_t = Bh_t\), solve \(A\) in \(\min \sum_{t \in \mathcal{B}} \|Au_t - \rho_t\|^2\) (ridge \(10^{-3}\)).
- Fix \(A\), solve \(B\) the same way.
- Apply on all tokens at runtime: \(h \leftarrow h + ABh\). Correct only the 4 layers with the largest calibration boundary KL. Total \(128\) Ki parameters, \(0.5\) MiB.

The fit target is hidden MSE. The accept/reject target is holdout KLD. Those are different on purpose.

**Gain and cost.** One extra \(d \times 8\) GEMV per corrected layer per token: \(4 \times 2 \times 2048 \times 8 = 1.3\times 10^5\) FLOPs, invisible next to a 2.7B-active GEMV. Bytes: \(0.5\) MiB resident on both chips. Expected movement is on \(n_{10}\) and boundary KLD, not on weight-bound tok/s.

**30-minute kill.** Fit on the first half of the hard replay, score the second half. Pass all three: holdout \(\mathrm{KLD}_{net} \le 0.60\) × uncorrected, holdout \(n_{10} \le 0.70\) × uncorrected, non-boundary KLD rises ≤ 5% relative. Kill if any fails. Negative control: same parameter count, fit on a random token set of equal size. Boundary-fit must cut *boundary-only* holdout KLD by ≥ 2× the random-fit's cut. If the random fit matches, drop the boundary claim and kill the idea (a generic rank-8 patch is a different, weaker result).

### W1-Z2 — TNRC (Tube-Newton Residual Clamp)

**Hook.** Quantization error that matters is the error that walks the residual out of the tube fp16 actually occupies. TNRC watches a 32-d Johnson–Lindenstrauss sketch, and only when the Mahalanobis distance clears the \(\chi^2_{32}\) 0.999 quantile does it apply the minimum-norm hidden correction that puts the sketch back on that sphere. The other 2016 coordinates are untouched. No token test, no logit table, no quantizer-origin edit.

Nearest neighbors: NEON-14 (a top-16 McNemar–Fisher *token-set* pullback) and ASTRA-01 (a static origin move inside the quantizer). TNRC fires on a precomputed Gaussian tube in a 32-d sketch, at runtime, past one threshold.

**Math.** Fixed \(R \in \mathbb{R}^{32 \times d}\), \(R_{ij} = \pm 32^{-1/2}\). \(u = Rh\).

From fp16 calibration, per layer: mean \(\mu\), covariance \(\Sigma\), precision \(\Lambda = (\Sigma + 10^{-3}I)^{-1}\).

\[
d^2 = (u-\mu)^\top \Lambda (u-\mu), \quad \tau = F^{-1}_{\chi^2_{32}}(0.999)
\]

Compute \(\tau\) with `scipy.stats.chi2.ppf(0.999, 32)` (about 62.49). If \(d^2 > \tau\):

\[
u' = \mu + (u-\mu)\sqrt{\tau/d^2}, \quad h \leftarrow h + R^\top(u'-u)
\]

\(RR^\top \approx I_{32}\), so this is the min-norm \(h\)-step that lands \(u\) on the sphere. Store \(\mu\) and \(\Lambda\): \(48 \times (32 + 32^2)\) floats ≈ \(200\) KiB.

**Gain and cost.** Sketch is a \(32 \times 2048\) matvec per layer, ~\(3\times 10^6\) FLOPs/token, under 0.1% of active FLOPs. Same cost on sm_120 and sm_121. Bandwidth unchanged. The win is \(\mathrm{KLD}_{net}\) if excursions are the drift.

**30-minute kill.** Pass: holdout \(\mathrm{KLD}_{net} \le 0.75\) × uncorrected, \(n_{10} \le 0.75\) × uncorrected, and the clamp fires on ≤ 30% of tokens. Kill if the KLD ratio is > 0.90, or the fire rate exceeds 30% (the tube is eating real reasoning). Negative control: replace \(R^\top(u'-u)\) with a random vector of equal norm. The random pull must deliver at most half the real KLD reduction. If it matches the real pull, the direction is irrelevant and TNRC dies.

---

## Axis 3 — Decode speed (1792 GB/s at 300 W, 273 GB/s on Spark)

### W1-S1 — EAHM (Exact Activation-Hash Memo)

**Hook.** Copy-drafting memos *tokens*. The same token id has many hidden states, so that cache lies. The pre-MoE activation *is* the MoE's entire input. Hash it. On a hit, the expert output is bitwise exact, drift is exactly zero, and the expert weights stay in HBM. Agent and code loops repeat activations. Prose may not. The kill test is the hit rate, measured, not hoped.

Nearest catalog entry is DIFF-MIRROR / JSON-DUAL copy drafting. EAHM caches \(y = \mathrm{MoE}(x)\) under `xxh3` of the quantized pre-MoE \(x\). A hit cannot change a logit.

**Math.** After RMSNorm, quantize \(x\) to int8 with the tensor's own scale (already bounded), fingerprint with 64-bit xxh3. Per layer, LRU of \(M = 128\) entries: key, and the MoE *layer* output (the sum of the K expert outputs), bf16, \(2048 \times 2 = 4\) KiB. Resident: \(48 \times 128 \times 4\) KiB = **24 MiB**.

Hit: skip every expert GEMV in that layer, write the cached \(y\). Miss: compute, insert. Attention and router always run. KV is untouched.

Let \(h\) be the hit rate and \(f_E = 1.8125/2.731 = 0.664\) the expert share of active bytes. Weight bytes per token scale by \(1 - f_E h\).

**Gain and cost.** At \(h = 0.30\): weight bytes × \(0.80\), weight-bound tok/s × \(1.25\). sm_120: 2624 → ~3280 tok/s at 2 bpw if still weight-bound. sm_121: 400 → ~500 tok/s. KV-bound long context does not move. Power on the 300 W cap moves only with bytes, so joules/token on expert traffic track \(1 - f_E h\). A hit is exact, so \(\mathrm{KLD}_{net}\) and \(n_{10}\) stay at the uncached quant's values on hits and are unchanged on misses.

**30-minute kill.** Run on **sm_121** (tighter bus), 200-token generations, three workloads: GSM8K, a JSON tool loop, a Python repair loop. Pass: mean \(h \ge 0.15\) on at least one workload, measured expert-byte reduction ≥ \(10\%\) (CUPTI or the kernel's own byte counter), and bit-exact match of cached \(y\) vs recomputed \(y\) on 1000 random hits. Kill if every workload has \(h < 0.05\). Negative control: hash a counter instead of \(x\). Hit rate must collapse to ~0. If it does not, the cache is keying the wrong thing.

### W1-S2 — RLA (Row-Leverage Abort)

**Hook.** The tail columns of an expert are a known fraction of \(\|W\|_F\). The current \(x\) is already on chip before those columns are loaded. So the tail's contribution is bounded *before the load*:

\[
\|W_{tail} x_{tail}\|_2 \le \|W_{tail}\|_F \,\|x_{tail}\|_2
\]

If that bound is small next to the partial GEMV, skip the load. This is a certificate, not a router tweak and not an expert prune. FREE_RIDE drops experts from the model. Jaccard tile-packing repacks tiles. RLA keeps every expert and sometimes does not fetch its tail.

**Math.** Column leverage \(\ell_j = \|W_{:j}\|_2^2\). Pack columns in decreasing \(\ell_j\). One `uint16` permutation per layer, fused into the stored layout (the matching permutation hits \(x\) once per layer). Head fraction \(\beta = 0.25\).

Always load the head of all \(K=8\) active experts. Then

\[
\mathrm{bound}_e = \|W^{(e)}_{tail}\|_F \,\|x_{tail}\|_2
\]

Skip the tail load when \(\mathrm{bound}_e \le \varepsilon \,\|y^{(\beta)}_e\|_2\) with \(\varepsilon = 0.02\). The skipped contribution is ≤ that bound by Cauchy–Schwarz. Tail energy is a pack-time constant.

Byte cut, if a fraction \(f\) of active experts abort:

\[
\text{expert bytes} \times \big(1 - 0.75 f\big)
\]

Experts are 66% of active bytes, so total active bytes scale by \(1 - 0.50 f\).

**Gain and cost.** If \(f = 0.50\): active bytes × \(0.75\), weight-bound tok/s × \(1.33\). sm_120: ~3490 tok/s at 2 bpw. sm_121: ~530 tok/s. If the chip is TDP-bound rather than bus-bound, fewer GDDR/LPDDR reads are the power cut; do not claim a clock bump without the joule counter. Certificate compare is a handful of FLOPs.

**30-minute kill.** Gate A, all experts, CPU: mean fraction of \(\sum_j \ell_j\) sitting in the top 25% of columns. Kill if that fraction is < 0.40 (the certificate can never fire cleanly). Gate B on **sm_121**: pass if byte reduction ≥ 20% at \(\varepsilon = 0.02\) and hard-replay \(\mathrm{KLD}_{net}\) rises ≤ 0.005 absolute vs the same weights with aborts off. Kill if the reduction at that KLD cap is < 8%. Negative control: abort a random 25% of columns with no bound. KLD must jump by more than the certified abort's KLD. If random matches certified, the ordering is doing nothing and RLA dies.

---

## Axis 4 — Prefill speed (2.4K → high on sm_120, 1.4K → high on sm_121)

Honest ceiling before the ideas. A 10.4× jump (2.4K → 25K) at 2.731B active is \(2 \times 2.731\times 10^9 \times 25{,}000 = 137\) TFLOP/s. That is inside an sm_120 FP8/FP16 tensor-core budget, so 25K is a software number, not a physics number. It happens only when the term that dominates the profile is cut by ~10×. These two ideas cut different terms. Neither one, alone, is a promise of 25K.

### W1-P1 — CGSSA (Certified Gate-Spike Sparse Attention)

**Hook.** Fixed sliding windows are already in the kill list because they drop mass with no bound. CGSSA attends a local window plus a thin landmark set, then *checks* a per-query upper bound on the missing softmax mass. If the bound is over \(\varepsilon\), it splits the worst block and attends it for real. Worst case is full attention. The error is bounded on every query that returns.

On a hybrid model the landmarks are the linear layer's gate spikes (free, already computed) plus a coverage floor. On Qwen3-30B-A3B there is no gate: the landmark is the max-\(\|k\|\) token in each block of 256, plus a local window of 128. The certificate does not care which proposal produced the landmarks.

**Math.** Attended set \(A =\) local window \(\cup\) landmarks. Block size \(B = 256\). During K projection, store \(k^{\max}_b = \max_{j \in b} \|k_j\|_2\). For query \(q\), attended numerator \(N_A = \sum_{j \in A} \exp(q\cdot k_j)\) (exact, already computed). Missing-numerator upper bound:

\[
U = \sum_{b \cap A = \emptyset} |b| \exp(\|q\|_2 \, k^{\max}_b)
\]

Since \(N_{miss} \le U\) and \(t \mapsto t/(N_A+t)\) is increasing,

\[
\mathrm{missing\ mass} \le \frac{U}{N_A + U}
\]

Accept if that is ≤ \(\varepsilon = 0.01\). Else split the block with the largest \(|b|\exp(\|q\| k^{\max}_b)\) and repeat, capped at a full attend. Output error on an accepted query:

\[
\|o_{full} - o_{sparse}\|_2 \le \frac{\varepsilon}{1-\varepsilon}\big(\max_j \|v_j\|_2 + \|o_{sparse}\|_2\big)
\]

For \(n = 8192\), \(|A| \approx 128 + 32 = 160\), about **51×** fewer attention scores than a dense causal mask, on queries that accept.

**Gain and cost.** Let the profile fractions be \(a\) attention, \(m\) MoE, \(o\) other, and let \(r_a\) be the realized attention-FLOP ratio (dense/sparse) after fallbacks. Speedup \(= 1 / (a/r_a + m + o)\). Worked example, labeled as an example to be replaced by the first profile: \(a=0.60, r_a=8, m=0.30, o=0.10\) gives **3.1×** (2.4K → ~7.4K on sm_120). Reaching 25K needs \(a \ge 0.85\), \(r_a \ge 15\), and non-attention remainder ≤ 0.06 of baseline. If the profile says otherwise, 25K is not this idea's to claim. sm_121 at 1.4K with the same 3.1× is ~4.3K, under the 6K flag, so Spark still needs a weight-side cut (W1-P2). Certificate extra traffic: one scalar per block per query, \(O(n^2/256)\), cheap beside the GEMM. Landmark index: \(n/256\) ints.

**30-minute kill.** sm_120, one 8K prompt family (10 prompts). Pass: ≥ 70% of queries accept at \(\varepsilon = 0.01\) with ≤ \(n/16\) keys, hard-replay \(\mathrm{KLD}_{net} \le 0.02\) absolute vs dense attention, measured prefill tok/s ≥ 1.8×. Kill if > 40% of queries expand past \(n/2\) keys (the certificate is refusing, and the FLOP win is gone). Negative control: same sparsity, landmarks = random tokens, certificate ignored. Certified KLD must be ≤ 0.5 × the random pattern's KLD. If random matches, the landmarks and the bound are not the cause.

### W1-P2 — LMWS (Layer-Major Weight-Stationary Prefill)

**Hook.** Chunked prefill reloads every expert once per chunk. A layer-major sweep runs the router for the whole prompt, histograms token→expert once, then loads each expert once and applies it to its whole group. Weight bytes fall from \(\lceil n/C\rceil W\) to \(W\). The kill-list item `PROMPT_ROWS=8192` is a kernel tile constant. LMWS is a schedule with an explicit fit check, and it never uses that tile constant as the lever. The 4-layer megakernel fuses a different axis (persistent layers). This changes the loop nest.

**Math.** \(W =\) bytes of all expert weights in one layer (at 2 bpw, \(128 \times 4{,}718{,}592 \times 2/8 = 151.0\) MB/layer). Activation working set for one layer, all tokens, bf16: \(n \cdot d \cdot 2\) bytes.

\[
n_{\max} = V_{free} / (d \cdot 2)
\]

If \(n \le n_{\max}\), one grouped GEMM per expert over the full prompt (ragged groups from the histogram). If \(n > n_{\max}\), use the largest chunk \(C \le n_{\max}\). On a 96 GiB card with weights resident, \(V_{free}\) is tens of GiB, so \(n_{\max}\) is millions of tokens. On a 16 GiB card with a 6 GB model, \(V_{free} \approx 8\) GiB and \(n_{\max} \approx 2\)M tokens of *one layer's* activations (\(8\times 10^9 / 4096\)), which still covers the target. The OOM case is keeping all layers' activations, which this schedule does not do.

Weight bytes per token, all experts loaded once: \(7.25\,\mathrm{GB} / n\). At \(n = 8192\): **0.885 MB/token**. Spark ceiling from weights alone: \(273 / 0.000885 \approx 3.1\times 10^5\) tok/s. Today's 1.4K is ~100× under that, so either the current loop reloads experts many times, or prefill is not weight-bound. Gate B distinguishes those.

**Gain and cost.** If the current chunk count is \(c = \lceil n/C\rceil\), weight traffic becomes \(1/c\) of chunked traffic. A move from \(c=8\) to \(c=1\) is an 8× weight-byte cut, which is enough to put Spark's 6K target inside the bus (6K needs ≤ 45.5 MB/token; 0.885 MB/token is far under). sm_120 is more often compute-bound, so the same byte cut can return a smaller tok/s ratio. Histogram: \(n \times 128\) binning, negligible. No new math on the GEMM.

**30-minute kill.** sm_121 first, one 8192-token prompt, CUPTI DRAM bytes on expert GEMMs, chunk-512 vs layer-major. Pass: DRAM expert bytes ≤ \(1/3\) of chunk-512 and tok/s ≥ 2.0×. Kill if tok/s < 1.15× (weights were already amortized or the run is compute-bound; keep the byte number in the log either way). Then the same binary on sm_120: report the ratio, do not require 2×. Negative control: layer-major schedule with the histogram replaced by 128 equal random groups (wrong tokens per expert). Logits must collapse (KLD ≫ 1). If they do not, the grouped GEMM is ignoring the histogram and the speed number is not attributable to LMWS.

---

## Axis 5 — Extreme context (256K → 2M, needle, tiny VRAM)

bf16 KV at 2 Mi tokens is **183 GiB**. No 16–96 GiB card holds that next to the weights. Two different mechanisms, one budget: average ≤ **2.0 bits/element**, which is 12.5% of bf16, **12 KiB/token**, **24 GiB at 2 Mi tokens**. That fits sm_120 (96 GiB) and Spark (128 GiB) beside a ~6 GB model. It does not fit a 16 GiB card. The 16 GiB stretch, not required to pass, is ≤ 0.8 bits/element (≤ 9.6 GiB at 2 Mi).

Information-theoretic constraint, stated so nobody "fixes" it later: full attention has no constant-size exact sufficient statistic. The minimal exact store of a 2 Mi context is the token tape (uint32, **8 MiB**). Anything smaller than the tape that still answers arbitrary queries is lossy. Both ideas keep the tape.

### W1-C1 — SGEA (Surprisal-Gated Exact Arena)

**Hook.** During the prefill you already paid for, the model emits \(-\log p(x_t \mid x_{<t})\) and still holds exact KV. Tokens that surprised the model, dilated by a short window, stay in an exact arena. Everything else goes through the repo's current KV quant at 1 bit. A future needle the arena missed is detected on the token tape and rebuilt by an exact prefix recompute. Quality does not silently degrade. The breakthrough is the hit rate: classic passkeys are surprising, so they should be in the arena, and the recompute should almost never run.

ANCHOR2 is an anchor KV scheme. ASTRA-24 dedups repeated host engrams. SGEA keeps surprising tokens exact and uses the tape only as a miss path.

**Math.** Surprisal \(s_t = -\log p(x_t\mid x_{<t})\) from the prefill logits. Choose \(\tau\) so the raw escape rate is the largest rate whose dilation still fits the byte budget. Dilation: if \(t\) escapes, tokens \([t-w, t+w]\) are exact too. Realized exact fraction after merging intervals: \(\phi\).

\[
\bar{b} = \phi \cdot 16 + (1-\phi)\cdot b_{bulk}, \quad b_{bulk} = 1
\]

\(\bar{b} \le 2.0\) forces \(\phi \le (2-1)/(16-1) = 6.7\%\). That is the pack-time constraint. Arena entry is the bf16 K and V that prefill just computed (exact, prefix included). Bulk is the current EXL3/QTIP KV coder at 1 bit, not a new quantizer. Miss path: Aho–Corasick over the uint32 tape for a cue of ≥ 4 tokens, then exact prefill from token 0 through the span, streaming prefix KV away and keeping only the span. That path is bitwise the original model.

**Gain and cost.** At the pass line, 2 Mi KV = 24 GiB on both chips (unified memory on sm_121, device memory on sm_120). Tape is 8 MiB. A hit costs a normal decode against a 24 GiB cache. A miss costs one full prefill (at 2.4K tok/s, 2 Mi tokens ≈ 14 min; this is why the hit rate is the product). 256 Ki tokens at 2.0 bits ≈ 3.0 GiB.

**30-minute kill.** Gate A, one 8K document: measure \(\phi\) and \(\bar{b}\). Kill if no \((\tau, w)\) with \(w \in \{0,16,32\}\) achieves \(\bar{b} \le 2.0\). Gate B, sm_120, 128 Ki context, 100 passkey needles (random digit strings): pass if ≥ 95/100 are inside the arena with **no** miss-path, all 100 match fp16 accuracy (miss-path covers the rest), and a 200-token non-needle continuation has \(\mathrm{KLD}_{net} \le 0.03\). Kill if arena hits < 90/100. Report separately, do not gate: 20 common-word needles ("the special color is blue"). Negative control: arena = 6.7% *random* tokens at the same \(\phi\). Passkey hit rate must be ≥ 2× the random arena. If random matches, surprisal is not selecting needles and SGEA dies (the tape fallback still exists, but it is ordinary recompute and is not a pass).

### W1-C2 — ECPKV (Escape-Coded Predictive KV)

**Hook.** Store the inverse-RoPE content key, predict it from the previous content key plus a 256-bin token-class bias, and store the residual. Large residuals escape to bf16. A keyframe every 64 tokens resets the chain so a gather decodes at most 63 steps. This is a coder, not a retention policy. It does not use GDN state (BFP15 already covers that) and it does not interleave bytes (128B interleaved KV is killed).

**Math.** Content key \(c_t = R(-\theta_t) k_t \in \mathbb{R}^{128}\) per KV head. One \(A \in \mathbb{R}^{128\times 128}\) per layer, shared across the 4 heads (1.5 MiB model-wide). One codebook \(b[256, 128]\) per layer (3.1 MiB).

\[
\hat{c}_t = A c_{t-1} + b[\,x_t \bmod 256\,], \quad r_t = c_t - \hat{c}_t
\]

If \(\|r_t\|_\infty > \tau\), store \(c_t\) in bf16 and set an escape bit. Else store \(r_t\) at 1 bit per coordinate plus a bf16 per-head scale. Every 64th token is an exact keyframe regardless. Fit \(A\) and \(b\) by one ridge regression on 8K calibration tokens per layer. Random access: from the previous keyframe, replay ≤ 63 residuals. The 30-minute test reconstructs into a normal cache. A fused on-the-fly decoder is future work and is not claimed.

Average bits per element \(\bar{b}\) includes keyframes and escapes. Bytes/token \(= 49{,}152 \times \bar{b} / 8\). At 2.0 bits: 12 KiB/token, 24 GiB at 2 Mi.

**Gain and cost.** sm_120 and sm_121 hold the same 24 GiB resident store. Decode gather of a local window is 63 sequential steps of a 128-d update, nothing beside a GEMV. Full-attention prefill in this test materializes reconstructed bf16 KV, so peak VRAM equals a normal cache. The resident win shows up only once the fused kernel exists. Gate B therefore certifies rate and reconstruction error, and explicitly does **not** certify 2 Mi tok/s.

**30-minute kill.** Gate A, 8K tokens, all layers: \(\bar{b} \le 2.0\) and relative Frobenius \(\|C-\hat{C}\|_F/\|C\|_F \le 0.02\). Kill if \(\bar{b} > 3.0\). Gate B: write reconstructed KV into a standard cache, 128 Ki context, 50 passkey needles. Pass: accuracy drop ≤ 1/50 vs bf16, and continuation \(\mathrm{KLD}_{net} \le 0.03\). Kill if the drop is ≥ 3/50. Negative control: \(A = 0\), codebook only. \(\bar{b}\) must be ≥ 20% higher than full ECPKV at the same Frobenius target. If the codebook alone matches, the linear predictor is dead weight and the idea dies.

The 30-minute test does not prove 2 Mi needle accuracy. Rate extrapolates because the coder is streaming. Accuracy does not. Say that in the log.

---

## Axis 6 — Wildcard moonshots

### W1-M1 — KLJ (Koopman Layer Jump)

**Hook.** Treat the MoE residual as a discrete dynamical system in a 64-d random-feature coordinate. Where a fitted Koopman map predicts the next MoE update inside a holdout tolerance, skip the expert loads and add the predicted residual. Attention always runs, so KV stays exact. This is a test-time speed lever with a hard KLD budget. Koopman analyses of transformers exist as papers. A skip gate that leaves the KV path untouched, with a pre-registered negative control against "skip the smallest residuals," is the untried part. Applies to any pre-norm MoE. On a hybrid model, skip only the MoE, never the linear-attention state update.

**Math.** \(\psi(h) = \tanh(Ph)\), \(P \in \mathbb{R}^{64 \times d}\) fixed, \(P_{ij} = \pm 64^{-1/2}\). For each MoE site, fit \(K \in \mathbb{R}^{64\times 64}\) and \(R_{back} \in \mathbb{R}^{d \times 64}\) by ridge regression on calibration tokens:

\[
\psi(h^{+}) \approx K\psi(h), \quad h^{+} - h \approx R_{back}\big(K\psi(h) - \psi(h)\big)
\]

Offline, a layer is eligible only if holdout \(\|h^{+} - \hat{h}^{+}\| / \|h^{+} - h\| < 0.10\). Ineligible layers never skip. Runtime, even on eligible layers: skip only if \(\|\psi(h) - \bar{\psi}\|\) is within 3 standard deviations of the calibration cloud. Otherwise run the real MoE.

Storage: per eligible layer, \(K\) is 16 KiB and \(R_{back}\) is \(2048\times 64\times 2 = 256\) KiB. Worst case all 48 layers: ~13 MiB.

**Gain and cost.** A skip removes that layer's expert bytes (66% of a layer's active bytes; attention still moves). At skip fraction \(s\) across layers, expert bytes scale by \(1-s\), active bytes by \(1 - 0.664 s\). At \(s = 0.15\): active bytes × \(0.90\), weight-bound tok/s × \(1.11\). Small on purpose. The idea dies if the only way to get a real speedup breaks KLD. sm_120 and sm_121 see the same byte cut. Extra arithmetic on a skip is one \(64\)-d map plus one \(d \times 64\) multiply, far under a skipped expert.

**30-minute kill.** Fit on 2K calibration tokens (CPU, minutes). GPU: hard replay. Consider the Pareto point with the largest \(s\) such that \(\mathrm{KLD}_{net}\) rises ≤ 0.005 absolute and \(n_{10}\) rises ≤ 0.005 absolute. Pass if that \(s \ge 0.15\). Kill if \(s < 0.05\). Negative control, same \(s\): (i) skip random eligible layers, (ii) skip the layers with smallest mean \(\|\mathrm{MoE\ residual}\|\). Koopman KLD must be ≤ 0.80 × the better of those two controls. If the small-residual control wins, ship nothing and kill KLJ: the dynamics story is false, and "skip small layers" is a different idea that did not earn its own claim.

### W1-M2 — RTEA (RLS Tool-Error Adapter)

**Hook.** Agentic coding spends its budget on the second and third attempt, after the compiler or the test has already said what is wrong. Backprop through a 30B MoE to absorb that signal is the wrong tool. RTEA runs recursive least squares on a rank-8 adapter at the last layer, using the hidden residual between the failed continuation and a corrected continuation. No gradient through the model. The adapter is spectrally clipped so a bad update cannot take over the residual stream. Universal: it needs hidden states and a tool residual, not a particular architecture.

ASTRA-25 grammar-row union constrains logits with a grammar. RTEA learns a session-level residual from tool outcomes. Different mechanism.

**Math.** Fixed \(P_{proj} \in \mathbb{R}^{8 \times d}\), \(\psi = P_{proj} h\). Adapter \(W \in \mathbb{R}^{d \times 8}\), initialized at 0. Inverse-covariance \(P \in \mathbb{R}^{8\times 8}\), initialized at \(10^{2} I\).

On a pair \((h_{fail}, h_{fix})\) recorded by one extra teacher-forced forward of the corrected continuation:

\[
\begin{aligned}
k &= P\psi / (1 + \psi^\top P \psi) \\
W &\leftarrow W + (h_{fix} - h_{fail} - W\psi)\, k^\top \\
P &\leftarrow P - k \psi^\top P
\end{aligned}
\]

After each update, if \(\|W\|_2 > 0.1\), replace \(W\) by \(0.1\, W/\|W\|_2\). Apply as \(h \leftarrow h + W\psi(h)\) at the last layer only. \(W\) is 64 KiB. \(P\) is 256 bytes. UD factorization of \(P\) if a diagonal entry goes non-positive; if that refactor fails, drop the update and count a numerical fault.

**Gain and cost.** Per accepted tool result: one extra forward (the corrected continuation) and an \(O(d \cdot 8)\) update. Next attempt pays one \(d \times 8\) GEMV. Wall-clock budget: ≤ 1.05× the unadapted second attempt, because the extra forward is the thing to watch. Same on both chips. Intelligence claim is repair accuracy, not tok/s.

**30-minute kill.** A frozen 30-bug repair suite (small Python functions, one failing test each, corrected continuation known). Protocol per bug: generate, observe failure, RLS-update from the known fix, generate once more on a *held-out* bug that shares the same fault class. Pass: second-attempt pass@1 rises ≥ 10 points absolute vs no adapter, numerical faults on < 1% of updates, clip hits on < 50% of updates, wall-clock ≤ 1.05×. Kill if the pass@1 gain is < 3 points, or clip rate ≥ 50%, or any non-positive \(P\) that the UD refactor does not repair. Negative control: feed RLS a *random* \(h_{fix}\) of the same norm. Pass@1 must not rise. If random matches the real fix, the adapter is a bias term and RTEA dies.

---

## What a pass is worth next session

| ID | If Gate B passes | If Gate A kills |
|---|---|---|
| W1-Q1 HCRS | Convert-time spike tables in the EXL3 packer | Stop. Cold-column control already ran |
| W1-Q2 NST | 2-bit container as a QTIP peer at matched bytes | Stop. Taps did not beat magnitude rounding |
| W1-Z1 BKSC | Four-layer adapter, boundary tokens only | Stop. Do not widen to all tokens |
| W1-Z2 TNRC | Runtime clamp, 200 KiB tables | Stop. Do not lower \(\tau\) to force fires |
| W1-S1 EAHM | 24 MiB LRU on agent/code routes only | Stop for prose. Do not grow \(M\) past 128 to chase hits |
| W1-S2 RLA | Tail pages as a second load | Stop if leverage is flat. Do not lower \(\beta\) below 0.25 in this wave |
| W1-P1 CGSSA | Sparse prefill with the certificate left on | Stop. A fixed window without the bound is SWA, which is killed |
| W1-P2 LMWS | Layer-major schedule when \(n \le n_{\max}\) | Stop. The profile is compute-bound; a new loop nest will not invent FLOPs |
| W1-C1 SGEA | 1-bit bulk + exact arena, tape miss-path kept | Stop the arena. Tape-only replay is ordinary recompute, not a result |
| W1-C2 ECPKV | Rate and NIAH only. Fused decoder is a later session | Stop. Do not add a second predictor |
| W1-M1 KLJ | Skip gate on eligible MoE sites | Stop. Do not ship "skip small residuals" under this name |
| W1-M2 RTEA | Last-layer adapter inside the repair loop | Stop. Do not backprop the 30B to rescue it |

Run order if one GPU-half-hour is all this wave gets: **W1-Q1 Gate A, W1-S2 Gate A, W1-C1 Gate A, W1-P2 Gate B.** Those four kill or confirm the claims that the rest of the wave depends on (residual energy, column leverage, surprisal mass, and whether Spark prefill is actually reloading experts).