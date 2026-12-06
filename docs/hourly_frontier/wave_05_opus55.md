# Hourly Frontier Research Wave 5 (Moonshot Focus)

## 0. Ground Truth Used By Every Idea

**Assumed `Qwen4-35B-A3B` shape.** The shape follows the Qwen3-Next style. Replace these values with `./config.json` before any kill test.

| Field | Assumed value | Derived cost |
|---|---|---|
| Layers | 40 (30 GDN + 10 full-attention QSA), `d=2048` | n/a |
| MoE | 256 routed experts, top-8, plus 1 shared; `d_ff=512` | Each expert holds 3.15M params. Routed experts total 32.2B params. |
| Active params | Routed ~1.0B; non-routed ~1.7B; `lm_head` 0.31B | At ~3.0 bpw EXL3, a decode step reads **~1.12 GB/token** of weights. |
| GDN state | 30 layers × 32 v-heads × 128×128 | 63 MB in fp32 and 31 MB in bf16. The state is read and written every token. |
| QSA KV | 10 layers × 2 KV heads × 256 dims × (K, V) | **10 KB/token at fp8**. 1M tokens = 10 GB. 8M tokens = 80 GB. |
| Prefill FLOPs | ~4.8 GFLOP/token | 60K t/s needs ~290 TFLOPS sustained. |

**Silicon facts the panel prompt got wrong.** `sm_120` and `sm_121` have **no WGMMA, tcgen05 or TMEM**. Those are `sm_90` and `sm_100` features. Consumer Blackwell uses `mma.sync`, extended with FP8/FP6/FP4 block-scaled kinds, plus TMA and PDL (`griddepcontrol`). The 3090 is `sm_86` and has **no FP8 MMA**. Every idea below respects these limits.

**Ceilings.** These are pure bandwidth bounds, not achieved rates:

| Device | Decode ceiling | Compute-to-bandwidth ratio |
|---|---|---|
| `sm_120` | ≈ 1.79 TB/s ÷ 1.25 GB ≈ 1,400 t/s | ~170–280 flop/byte |
| `sm_121` | ≈ 218 t/s | ~460 flop/byte |
| 3090 | n/a | **~76 flop/byte** (fp16 tensor) |

The low 3090 ratio matters for ideas W5-Z1 and W5-D2.

**Metric definitions.**
- `n_10` counts items the reference got right and the candidate got wrong.
- `STT` is the same-top-token rate versus the reference.
- `KLD_net` is the mean KLD versus BF16 on a fixed set of 256 × 2K-token traces (code, math and chat).
- Every speed bar uses real EXL3 QTIP kernels, full `GDN+QSA+HC+MoE` layers, and Nsight-measured `dram__bytes_read.sum`.

---

## 1. Universal Wildcard Moonshots

### W5-U1 · SMOOTH-CERT: Routing-Frozen Randomized-Smoothing Answer Certificates

**1. Hook.** This idea imports the certified-robustness math of randomized smoothing (Cohen et al. 2019) into decoding. Each answer token gets a *certified radius*: how much hidden-state noise it survives before the argmax can flip. A small radius is a calibrated signal to fork, verify or abstain. This matters for agentic and math reliability, and it works on any LLM.

As far as we know, smoothing has only been used as a defense against adversarial inputs, never as a decode-time confidence certificate. Two pieces are new here:
- **Freezing MoE routing** across the noise batch, so the expert union stays exactly top-k.
- **Comparing noisy rows to a clean replay row inside the same batched kernel.** This bakes in the MQ3A lesson.

**2. Exact math.**
1. Run the normal `rows=1` decode. It emits token $y_0$ and records the routing $R=\{E_\ell(t)\}_\ell$.
2. At smoothing layer $\ell_s = L/2$, build a batch of $K+1$ rows, with $K=15$ so the batch pads to 16:
   - Row 0 is a clean replay.
   - Rows $i \ge 1$ are $h_{\ell_s} + \sigma \cdot \mathrm{RMS}(h_{\ell_s})\,\varepsilon_i$, with $\varepsilon_i \sim \mathcal N(0,I)$.
3. Every MoE layer $\ell > \ell_s$ uses **forced routing** $E_\ell(t)$, so no new experts are read.
4. Let $n_A = \#\{i : \arg\max f_i = \arg\max f_0\}$. Then:
   - $\underline{p_A} = \mathrm{Beta}^{-1}(\alpha;\, n_A,\, K-n_A+1)$ (Clopper–Pearson, $\alpha=0.05$).
   - The radius is $r = \sigma\,\Phi^{-1}(\underline{p_A})$ when $\underline{p_A} > 0.5$, else $r = 0$.
5. The answer-span certificate is $R_{ans} = \min_{t \in \text{answer}} r_t$. If $R_{ans} < \tau$, trigger the fork or verifier path.

**Scope, stated honestly.** The certificate covers the *frozen-route suffix function* $f_{\ell_s \to L}$. It does not certify the full model.

**3. Gain and cost.**
- Expected gain: AUROC of correctness prediction rises +0.04 to +0.08 over the logprob margin. That buys fewer silent wrong answers in agent loops.
- Weight bytes stay ×1.00 because the expert union is frozen. GDN state is read once and shared; noisy-row state writes are discarded. KV writes come from row 0 only.
- Compute is ×16 on layers above $\ell_s$. That is free at 170+ flop/byte on `sm_120` and `sm_121`.
- The certificate runs only on answer-span tokens (after `\boxed{` or a `"final"` key), so amortized overhead is under 1%.
- VRAM: 16 × activation buffers, about 4 MB.

**4. 30-min kill test.**
- Setup: EXL3 3.0 bpw, real kernels.
- Items: 150 GSM-Hard + 80 MATH-500 L5 + hard-20 = 250 items.
- Sweep $\sigma \in \{0.05, 0.1, 0.2\}$ on a 100-item dev split. Evaluate on 150 held-out items.
- **PASS:**
  - $\Delta$AUROC$(R_{ans})$ ≥ +0.04 versus min answer-token logprob margin.
  - Gated overhead ≤ 5% t/s on `sm_120`.
  - Row-0 replay matches the `rows=1` token on ≥ 99% of steps. If not, report the divergence rate; it is itself an MQ3A measurement.
- **KILL:** $\Delta$AUROC < 0.03.

### W5-U2 · ABSINT-DRAFT: Abstract-Interpretation Drafts Plus a ⊥-Guard for Code

**1. Hook.** An incremental abstract interpreter tracks the code being emitted: scopes, delimiters, the parser's expected category, and local signatures. It does two jobs:
- It produces **zero-cost draft tokens** wherever the abstract state forces a unique continuation, such as a unique in-scope identifier completion, a forced closer or forced indentation.
- It **vetoes semantically dead tokens**, such as an undefined name or an arity mismatch with a local def, when the model's top-2 margin is small.

Grammar-constrained decoding uses syntax, and type-constrained decoding prunes. The new part here is using a semantic lattice as a *drafter*. This works for every coding LLM.

**2. Exact math and data structures.**
- Abstract state: $\sigma_t = (D, I, S, C)$.
  - $D$ is the delimiter stack and $I$ the indent level.
  - $S$ is the scope chain, a map from name to (kind, arity, type) built from tree-sitter incremental edits.
  - $C$ is the expected-category set from the parser lookahead.
- Identifier completion: build a token-level trie $\mathcal T_S$ of in-scope identifiers using the model's BPE. When $C=\{\text{ident}\}$ and the typed prefix $p$ has exactly one completion $n$ in $\mathcal T_S$, draft the remaining tokens of $n$.
- Forced syntax: when $C$ is a singleton closer or newline-indent, draft it.
- Draft length cap: 15.
- ⊥-guard: if $\sigma(t^*) = \bot$ with error class in {undefined-name, local-arity}, and $\log p(t^*) - \log p(t_2) < \delta = 1.0$ nats, and $\sigma(t_2) \ne \bot$, then emit $t_2$.

**3. Gain and cost.**
- Expected gain: +0.5 to +1.5 accepted tokens per verify on identifier-heavy code, which is +20% to +45% code t/s. pass@1 should rise +0.5 to +2 points from the guard.
- CPU cost is 50–200 µs/token and overlaps the GPU step. VRAM: 0.
- Verify uses ≤ 16 rows. The verify is bitwise lossless **only together with W5-Z1**. Without W5-Z1, the verify kernel's numerics define the output, which is the MQ3A hazard.
- MoE union growth is limited to draft tokens. Draft identifiers route similarly, so measure the union factor.

**4. 30-min kill test.**
- Items: 164 HumanEval+ + 100 LiveCodeBench-recent, greedy decoding, `sm_120`, EXL3 3.0 bpw.
- **PASS:**
  - ≥ +0.6 accepted extra tokens per step.
  - ≥ +20% end-to-end code t/s, with expert-union bytes counted.
  - pass@1 no worse than baseline, and the guard yields net-positive flips (count them).
- **KILL:** acceptance < 0.4, or a pass@1 regression of more than 1 problem.

### W5-U3 · BTS-VOTE: Surprisingly-Popular Answer Selection (Peer Prediction for LLM Samples)

**1. Hook.** Majority vote fails exactly when a seductive wrong answer dominates. Mechanism design solved this for human crowds: the Bayesian Truth Serum and the "surprisingly popular" rule (Prelec et al., *Nature* 2017) pick the answer that is **more popular than the crowd predicts**.

Samples that reached the right answer often recognize the trap and predict that others will fall into it. This needs no model change, works on any open model, and costs about 5% of sampling.

**2. Exact math.**
1. Phase 1: draw $K$ samples and cluster them into answers $\mathcal A$ with empirical shares $f(a)$.
2. Phase 2: for each sample $i$, reuse its own KV and GDN state and append: *"Other solvers' answers: [𝒜]. Estimate the % choosing each."*
3. Parse $q_i(a)$ and compute $\bar q(a) = \frac1K \sum_i q_i(a)$.
4. Select $\hat a = \arg\max_a \log\frac{f(a)}{\bar q(a)}$ (the SP rule).
5. Tiebreak with the BTS information score $\sum_i \mathbb 1[a_i=a] \cdot \log\frac{f(a_i)}{\bar q(a_i)}$.
6. Fall back to majority vote when $|\mathcal A| = 1$, or when $\max_a f(a) > 0.8$ and $\bar q$ agrees within 0.1.

**3. Gain and cost.**
- Expected gain: +2 to +5 items per 100 on trap-heavy sets (AIME, GPQA, hard-20) over majority vote.
- Cost: $K \times \sim 30$ extra decode tokens, with prefixes reused from cache.
- Bandwidth is identical to standard self-consistency. The batch-of-K expert union is unchanged because the Phase 2 prompts route like Phase 1 tails.
- VRAM: the K sample caches are already resident.

**4. 30-min kill test.**
- Items: hard-20 + AIME-2025 (30) + GPQA-diamond (50) = 100 items.
- $K=12$, temperature 0.7, max 2K tokens. That is ~2.4M tokens at ≥ 3K t/s batched on `sm_120`, about 13 minutes.
- **PASS:** SP − MV ≥ +3 items, with discordant pairs favoring SP by at least 2:1.
- **KILL:** SP ≤ MV.

### W5-U4 · GROUP-TEST TRIAGE: Disjunct-Design Compressed Sensing That Locates Quantization Damage

**1. Hook.** Our evidence says losses concentrate. `HEAD_FP8` cost 1 point, `GDN_FP4` cost 2 points, and `DENSE_FP8` cost 0. Hypothesis: quantization damage is **s-sparse** over roughly 10K units, where a unit is one expert (gate, up and down together), one mixer block or the `lm_head`.

Do not guess which units matter. Locate them with a non-adaptive **group-testing / compressed-sensing design** (Kautz–Singleton RS-concatenated disjunct matrices). Each test restores a random unit subset to BF16 through a pointer table, so nothing is copied. This works for any quantized MoE and adds zero runtime cost. It turns "which experts broke hard reasoning?" into an $O(s\log N)$ measurement.

**2. Exact math.**
- $N \approx 40 \times 258 + 1 = 10{,}321$ units.
- Design matrix $A \in \{0,1\}^{M\times N}$: Bernoulli($1/(s+1)$) rows, or an RS-concatenated $d$-disjunct code.
- Test $j$ swaps units $\{u : A_{ju} = 1\}$ to BF16 and measures the continuous outcome $y_j = \mathrm{KLD}_{\text{EXL3}} - \mathrm{KLD}_j$ on 64 fixed hard traces × 512 tokens. This is prefill-only, about 2 s.
- Model: $y \approx A\beta + \eta$. This first-order additivity assumption is itself tested.
- Solve with Lasso or OMP, taking the top-$s$ units with $s \approx 50$.
- Protect the top-$s$ units at +2 bpw.
- Required tests: $M \approx 2s\log(N/s) \approx 530$.

**3. Gain and cost.**
- VRAM during triage: 70 GB BF16 copy + 13 GB EXL3 = 83 GB. This fits `sm_120` (96 GB) and `sm_121` (128 GB). Consumer GPUs consume the shipped map.
- Shipping cost: 50 units × ~1.2 MB = **+60 MB**.
- Expected gain: recover ≥ 40% of the `KLD_net` gap and the lost hard-20 points. It also yields a reusable damage map for W5-Q1, W5-Q2 and W5-Z2.

**4. 30-min kill test.**
- Run $M=400$ tests on `sm_120`, about 14 minutes. Fit the top 50.
- **PASS:**
  - Restoring the top 50 recovers ≥ 40% of the held-out `KLD_net` gap.
  - That recovery is ≥ 2× the recovery from restoring the 50 most-visited experts.
  - hard-20 ≥ BF16 − 1.
- **KILL:** recovery ≤ 2× the most-visited heuristic. That means damage is dense and the units are not additive.

---

## 2. Ultra-Small Quant Sizing (≤ 8–12 GiB)

**Constraint stated honestly.** After the random Hadamard transform, QTIP sits within ~0.1–0.2 dB of the Gaussian rate–distortion bound. Sub-1.5 bpw wins can only come from three sources: (a) better *statistics* about what matters, (b) bytes **not stored at all**, and (c) cross-unit redundancy. Wave 4's SHARED-ROWSPACE already covers (c). W5-Q1 attacks (a), and W5-Q2 attacks (b).

### W5-Q1 · MOE-LEDOIT-RD: Visitation-Shrunk Expert Hessians Plus Gate-Mass Water-Filling

**1. Hook.** LDLQ per expert uses a Hessian estimated from *only the tokens routed to that expert*. Rare experts get tiny samples, so their $\hat H_e$ is rank-deficient and LDLQ overfits the calibration noise. At 1.3 bpw this noise dominates.

Statistics fixed this decades ago with Ledoit–Wolf shrinkage. Shrink each expert's Hessian toward the layer-pooled Hessian by a data-driven $\lambda_e$, then water-fill bits by the expected squared gate mass. This differs from Mia's rejected Hessian `g_scale`: here there is no global scaling, only per-expert, sample-size-driven shrinkage.

**2. Exact math.**
- Layer-pooled Hessian: $\bar H = \sum_e \pi_e H_e$, with visitation probability $\pi_e$.
- Shrunk Hessian: $\tilde H_e = (1-\lambda_e) H_e + \lambda_e \bar H$.
- Shrinkage weight: $\lambda_e^* = \min\left(1,\ \frac{\frac{1}{n_e^2}\sum_t \|x_t x_t^\top - H_e\|_F^2}{\|H_e - \bar H\|_F^2}\right)$.
- Rate allocation: with distortion $D_e(b) = c_e\, w_e\, 2^{-2b}$, $w_e = \mathbb E[g_e^2 \mid \text{selected}] \cdot \pi_e$ and $c_e = \mathrm{tr}(\tilde H_e^{1/2} \Sigma_W \tilde H_e^{1/2})$:
  $b_e = \bar b + \tfrac12 \log_2 \frac{w_e c_e}{\left(\prod_e w_e c_e\right)^{1/256}}$, clipped to $[0.75, 3.0]$, with experts at $\bar b = 1.30$.

**3. Gain and VRAM.**
- Experts: 32.2B × 1.30/8 = 5.2 GB.
- Non-expert: 2.5B at 4 bpw = 1.25 GB.
- `lm_head`: 0.31B at 5 bpw = 0.19 GB.
- **Total ≈ 6.7 GiB**, which fits 8 GB consumer GPUs with ~1 GB left for KV.
- Expected gain: `KLD_net` at 1.30 bpw ≤ the `KLD_net` of uniform EXL3 at 1.55 bpw. The converter pays 2–3 extra minutes; runtime cost is 0.

**4. 30-min kill test.**
- Convert 4 representative MoE layers per configuration, then splice them into an otherwise EXL3 3.0 bpw model so the test still runs on full layers.
- Configurations:
  - (A) real EXL3 at 1.30 bpw;
  - (B) shrinkage only;
  - (C) shrinkage plus water-fill at the same total packed bytes.
- Measure `KLD_net` and packed bytes with `stat`.
- **PASS:** C reduces spliced `KLD_net` ≥ 15% versus A at equal bytes, with B ≥ 7%.
- **KILL:** B < 3%. Small-sample Hessian noise is then not the bottleneck.

### W5-Q2 · CEA: Closed-Form Cold-Expert Absorption for Task-Profiled Deployments

**1. Hook.** For a fixed workload (an agentic coding box), expert visitation skews hard even under load balancing. Bytes not stored beat any codec.

Delete the bottom 25% of experts per layer by visitation on the target workload. Redirect their router mass to their nearest surviving expert plus a **closed-form least-squares rank-r BF16 absorber**, fitted on exactly the tokens that used to route there. Expert pruning exists in the literature. The new parts are the zero-training closed-form absorber, the per-layer budget, and the hard-20 guard. A pruned expert is never silently dropped.

**2. Exact math.**
- For cold expert $c$ with routed tokens $X_c$, pick the nearest survivor $n = \arg\min_{e'} \mathbb E_{x \in X_c}\|E_c(x) - E_{e'}(x)\|^2$.
- Residual: $\Delta(x) = E_c(x) - E_n(x)$.
- Absorber: $L_c = \arg\min_{\mathrm{rank}\le 16} \|\Delta(X_c) - L X_c\|_F^2$, a truncated SVD of $\Delta(X_c) X_c^\top (X_c X_c^\top + \epsilon I)^{-1}$.
- Runtime: logit $c$ maps to $n$ (gates summed if both are selected), and $y \mathrel{+}= g_c L_c x$.
- Absorber storage: 16 × (2048 + 2048) × 2 B = 131 KB, versus 3.15M × 1.6/8 = 630 KB for the expert at 1.6 bpw.

**3. Gain and VRAM.**
- Experts: 32.2B × 0.75 × 1.6/8 = 4.83 GB.
- Absorbers: 2,560 × 131 KB = 0.34 GB.
- Non-expert: 1.45 GB.
- **Total ≈ 6.6 GiB.** Survivors can run at a higher 1.6 bpw within the same bytes as 1.25 bpw everywhere.
- Decode bytes per token drop slightly, because absorbers are cheaper than experts.
- On-domain quality should rise. Out-of-domain loss must be reported, not hidden.

**4. 30-min kill test.**
- Profile visitation on 2K coding-agent traces. Absorb the bottom 25%.
- Compare against real EXL3 at matched total packed bytes (≈ 1.25 bpw everywhere).
- **PASS:**
  - On-domain `KLD_net` is lower than matched EXL3.
  - hard-20 ≥ reference − 1.
  - Out-of-domain (chat/multilingual) `KLD_net` degradation is reported, with ≤ +25% allowed.
- **KILL:** on-domain KLD is worse than matched EXL3.

---

## 3. Zero-Drift and Anti-Intelligence-Loss

### W5-Z1 · ORDER-LOCK: One Instruction Path, One Reduction Tree, for `rows=1` and `rows>=16`

**1. Hook.** The MQ3A gap (0.170–0.581 logprob; STT fell from 98.12% to 88.03%) is the signature of **two different arithmetic paths**: CUDA-core FMA GEMV at `rows=1` versus `mma.sync` tiles at `rows>=16`. `PIN_SK1` fixed split-K ordering but cannot fix instruction-level divergence, and that is the hypothesis this test checks first.

The fix makes decode run *the same MMA instruction*, with weights as operand A and tokens padded to N=8, the same k-tiling and the same scale placement. An e-graph search over schedules **forbids** floating-point associativity and commutativity rewrites, so every schedule it extracts is bit-exact by construction. Batch-invariance as a concept is known. Forcing it into trellis-dequant quant kernels with a sound e-graph is the new part.

**2. Exact math.**
- Canonical form: $y_r = s_r \cdot \mathrm{fl}\Big(\sum_{g=0}^{G-1} \mathrm{fl}\big(\mathrm{MMA}_{k16}(\hat W_{r,g}, x_g)\big)\Big)$.
- The fixed left-fold over 16-wide k-groups uses the fp32 accumulator in identical order. Per-row scale $s_r$ applies once, after accumulation. There is no split-K, or a fixed split with a fixed binary tree.
- Decode maps one token to an N=8 column with 7 zero columns. Prefill maps 8 tokens per N-tile.
- E-graph rules allowed: loop interchange over independent outputs, tile-shape changes in M and N only, and software pipelining.
- E-graph rules forbidden: any reassociation over k.
- Extraction cost: Nsight-measured bytes plus cycles.

**3. Gain and cost.**
- Expected gain: bit-identical logits between prefill and decode, so STT returns to ≥ 98.1% and W5-U2/W5-D2 speculation becomes bitwise lossless.
- Compute intensity at 3 bpw: 16 flop/weight, about 43 flop/byte.
  - 3090 (76 flop/byte): ≤ 4% decode cost.
  - `sm_120` and `sm_121`: ≈ 0%. W5-D2 then turns the 7 wasted columns into free verify rows.
- VRAM: 0.

**4. 30-min kill test.**
1. Microbenchmark: confirm that `mma(A,B)` is bitwise equal to the transposed-operand variant. If not, lock the weights-as-A orientation everywhere.
2. Teacher-force 4,096 positions. Compare each layer's hidden state from the `rows=1` path against the `rows=64` path.
- **PASS:**
  - Max absolute difference is exactly 0 at all 40 layers.
  - STT ≥ 98.1% on the MQ3A set.
  - Decode t/s regression ≤ 3% on `sm_120`, ≤ 5% on `sm_121`, ≤ 5% on 3090.
- **KILL:** any non-zero difference that survives orientation locking.

### W5-Z2 · QUOTIENT-HESSIAN: Quantize Only What the Downstream Can See (`lm_head` Softmax Gauge, GDN L2-Norm Quotient)

**1. Hook.** Naive `HEAD_FP8` (17/20) and `GDN_FP4` (16/20) quantized coordinates the network *cannot see* just as carefully as coordinates it can, then ran out of precision. Two exact invariances fix this:

- **Softmax shift invariance.** For any vector $c$, $W - \mathbf 1 c^\top$ yields identical softmax. That is a free $d$-dimensional gauge at **zero bytes**: choose $c$ to minimize quantization error.
- **GDN q/k L2-normalization.** Error along $k$ is annihilated, and error in low-norm tokens is amplified. Quantize in the quotient metric.

Also keep the tiny $\beta$ and $\alpha$ gating projections (2048×32) in BF16, because their errors compound through time.

This differs from Wave 2's GAUGE-ORBIT, which used MoE permutation and scale symmetries. Here the invariances are *output-side quotients* of softmax and L2Norm.

**2. Exact math.**
- `lm_head`:
  - $c^* = \arg\min_c \mathcal Q\text{-err}(W - \mathbf 1 c^\top)$, initialized at the column mean. Run 20 alternating rounds: quantize, then refit $c$ by least squares on the error.
  - Fisher row weights $\omega_v = \mathbb E_h[p_v(1-p_v)]$ choose row-group bit rates (6 / 4 / 2.5 bpw by $\omega$ quantile).
- GDN keys: $k = \mathrm{L2N}(\phi(W_k x))$ gives $\delta \hat k \approx \frac{(I - \hat k \hat k^\top)\,J_\phi\,\Delta W_k x}{\|\phi(W_k x)\|}$.
  - Per-head LDLQ Hessian: $H_h = \mathbb E\left[\frac{x x^\top}{\|\phi(W_{k,h} x)\|^2}\right]$, which reweights low-norm tokens.
  - The same applies to $q$.
- $W_\beta$ and $W_\alpha$ stay BF16 (0.13 MB/layer).

**3. Gain and cost.**
- Expected gain: restore 18/20 at the bytes of naive `HEAD_FP8` and `GDN_FP4` (−50% head bytes, −4× GDN projection bytes versus FP16). `KLD_net` should drop ≥ 30% at equal bytes.
- Runtime cost: 0 (the gauge is folded in) plus 4 MB for the BF16 gates.
- Kernels are unchanged, so W5-Z1 invariance holds.

**4. 30-min kill test.**
- (a) `lm_head` at naive-FP8 bytes with $c^*$ plus Fisher row groups. (b) GDN at FP4 with quotient Hessians and BF16 gates.
- Use full model, real EXL3 elsewhere.
- **PASS:**
  - hard-20 = 18/20 for both, with `n_10` = 0 versus `DENSE_FP8=safe`.
  - `KLD_net` within +10% of `DENSE_FP8`.
  - Packed bytes ≤ the naive variants.
- **KILL:** either variant stays ≤ 17/20.

---

## 4. Decode Speed

### W5-D1 · PDL-HAZARD-FILL: Stream Routing-Independent Bytes Into Every Dependency Bubble

**1. Hook.** At batch 1, each layer is a chain of small kernels: norm, projection, GDN or QSA, router, top-k, expert gather, shared expert, combine. Every edge carries a DRAM ramp-down and ramp-up bubble of ~2–5 µs. Across 40 layers × ~10 kernels this can reach **20–35% of token time**.

The router→expert edge is a *true hazard*: addresses are unknown until top-k finishes. Fill every bubble with bytes whose addresses are known, using Programmatic Dependent Launch:
- The next kernel launches early.
- Its prologue issues `cp.async.bulk.prefetch.L2` for routing-independent tensors (shared expert, next layer's norm/GDN projections).
- Only then does it execute `griddepcontrol.wait`.

Also compute router logits *first* after the mixer, so expert addresses resolve while the shared expert streams. This is not predictive prefetch, so it differs from the killed causal expert-gravity. It is not persistent pinning, so it differs from the killed L2-Pin. It is not graphs, so it differs from cataloged CUDA Graphs.

**2. Exact algorithm.**
- For layer DAG $G_\ell$, each kernel $K_i$ has known-address bytes $B_i^{\text{fix}}$ and hazard bytes $B_i^{\text{haz}}$.
- Reorder to: mixer → router → {shared-expert ∥ top-k} → experts → combine.
- At each edge $(K_i \to K_{i+1})$, prefetch $\min\left(\sum_{j>i} B_j^{\text{fix}},\ \beta \cdot L2_{\text{free}}\right)$, with $\beta = 0.25$ so the working set is not thrashed.
- Objective: maximize $\int \text{DRAM util}\, dt$ over the token.

**3. Gain and cost.**
- Expected gain: +8% to +20% decode t/s on `sm_120`. On `sm_121`, LPDDR5X latency is higher, so bubbles are larger: +10% to +25%.
- Bytes read are unchanged; this only raises utilization. VRAM: 0. L2 use on GB10 is smaller (query `cudaDeviceProp.l2CacheSize`), so set $\beta$ per device.

**4. 30-min kill test.**
- Nsight Systems DRAM-throughput timeline over 256 decode tokens at a 2K context, full layers, real EXL3.
- **PASS:** average DRAM utilization rises ≥ 10 pp, t/s ≥ +8% on both `sm_120` and `sm_121`, and logits are bit-identical (scheduling only).
- **KILL:** measured bubble fraction < 8% before the change, or the gain is < 4%.

### W5-D2 · PAD-ROW FREE VERIFY: W5-Z1's Wasted MMA Columns Become Bitwise-Lossless Speculation

**1. Hook.** With W5-Z1, decode already pays for an N=8 (or 16) MMA tile. Fill the empty columns with **free drafts**: W5-U2 identifiers and closers, prompt-lookup n-grams, and tool-output copy spans.

Because the `rows=1` and `rows=N` paths are the same instruction stream, accepted tokens are **bit-identical** to plain decode. Standard batched-verify speculation cannot claim that on EXL3 today, per MQ3A.

Non-routed bytes (~0.74 GB/token) are shared across all rows, and on Spark that is the dominant cost. Routed bytes grow only by the expert-union factor, capped per layer.

**2. Exact math.**
- Bytes per accepted token: $\frac{B_{\text{nr}} + B_{\text{r}} \cdot u(m)}{1 + a(m)}$, where:
  - $u(m)$ is the measured top-8 union factor for $m$ rows;
  - $a(m)$ is the accepted draft count.
- Progressive truncation: at MoE layer $\ell$, if $|\bigcup_{i \le j} E_\ell(i)| > U = 14$, drop drafts $j+1, \dots$ for the rest of the step. This is safe because dropped rows only lose speculation, never correctness.
- Example with $a = 1.2$ and $u(3) = 2.3$: (0.74 + 0.38 × 2.3)/2.2 = 0.73 GB versus 1.12 GB, a **1.5× speedup**.

**3. Gain and cost.**
- `sm_121`: +30% to +60% t/s on agentic and code traces. `sm_120`: +25% to +50%.
- 3090: limited to N=8, and compute-tight at 43 flop/byte versus 76, so expect +15% to +30%.
- VRAM: draft KV rows only, under 1 MB.

**4. 30-min kill test.**
- Run 200 agent traces (code edits plus tool-output echo) on `sm_121` and `sm_120` with W5-Z1 enabled.
- **PASS:**
  - Output is byte-identical to non-speculative decode on all 200 traces.
  - Measured $u$ and $a$ give ≥ +25% t/s with full layer bytes counted.
- **KILL:** $a < 0.5$, or any byte mismatch.

---

## 5. Prefill Speed

### W5-P1 · STAGE-ONCE MXFP8: Trellis → MXFP8 Staging as the *Canonical* Numerics for Both Paths

**1. Hook.** At 4.8 GFLOP/token, 60K t/s needs ~290 TFLOPS sustained. Fused trellis-dequant FP16 MMA cannot reach that on a 300 W Max-Q card, and the GB10 FP16 ceiling (~125 TF) caps Spark near 15K t/s.

The plan:
- Per layer and prefill chunk, decode each expert's trellis **once** into an MXFP8 scratch (E4M3 values with E8M0 scale per 32).
- Run FP8 block-scaled `mma.sync` at 2× the FP16 rate.
- **Decode applies the identical in-register rounding**, so the canonical model is "EXL3 → MXFP8". `rows=1` versus `rows>=16` invariance holds by construction (with W5-Z1).

Dequant-then-GEMM for large batches is known. Making the FP8 rounding *canonical for decode too* is what makes it MQ3A-safe.

**2. Exact math.**
- Stage: $\tilde w = \mathrm{RNE}_{E4M3}\left(\hat w / 2^{e_g}\right)$, with $e_g = \lfloor \log_2 \max_{i \in g}|\hat w_i| \rfloor - 8$ over 32-groups $g$.
- Activations get the same MX quantization per token per 32.
- Added error: E4M3 RMS ≈ 3.6% relative, on top of QTIP's ~12.5% at 3 bpw. Combined MSE rises ≈ +8%, roughly equivalent to −0.06 bpw.
- Scratch per layer: 256 × 3 × 512 × 2048 × 1 B ≈ 0.81 GB. Write plus read = 1.6 GB ≈ 0.9 ms per layer on `sm_120`, amortized over a 16K-token chunk whose per-layer GEMM time is ~6 ms. On `sm_121` the same costs 5.9 ms versus ~20 ms of GEMM.
- Not applicable on 3090 (no FP8 MMA). Keep FP16 canonical there.

**3. Gain and VRAM.**
- `sm_120`: 30K → 45–55K t/s full-layer. `sm_121`: 10K → 15–18K t/s.
- +0.81 GB scratch, single-buffered per layer.

**4. 30-min kill test.**
- Prefill 64K tokens, full model, real EXL3 baseline.
- **PASS:**
  - End-to-end prefill t/s ≥ +40% on `sm_120` and ≥ +35% on `sm_121`.
  - `KLD_net` increase ≤ +10%.
  - hard-20 ≥ 18/20.
  - Decode-versus-prefill hidden states are bit-identical with W5-Z1.
- **KILL:** `KLD_net` ≥ +15%, or the gain is < 20%.

### W5-P2 · CFL-HORIZON: Domain-of-Dependence Truncation Turns Short-Memory GDN Heads Fully Sequence-Parallel

**1. Hook.** Chunked GDN prefill is parallel within chunks but **sequential across chunks per head**. With 32 heads at batch 1, the inter-chunk pass occupies 32 CTAs on a 188-SM `sm_120`, about 17% occupancy.

Fluid dynamics answers this with the domain of dependence (the CFL condition). Information older than the decay horizon cannot reach the current cell. For heads whose data-dependent decay makes the transported state numerically invisible after $W$ chunks, the chain can be cut: each segment restarts from zero state with a $W$-chunk warm-up overlap, so segments become independent and spread across all SMs.

**2. Exact math.**
- The delta-rule transition is $S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$, with $\|k_t\| = 1$, $\beta_t \in (0,1)$, so $\|I - \beta k k^\top\|_2 \le 1$.
- The contribution of state from more than $W$ chunks back is bounded by $\prod_{t \in \text{window}} \alpha_t \cdot \|S\|$.
- Cut at segment boundary $b$ when $\log_2 \prod_{t=b-64W}^{b} \alpha_t < -25 + \log_2 \frac{\|S_{\text{local}}\|_{\min}}{\|S\|_{\max}}$, which is below fp32 half-ulp. This is checked online from the already-computed gates.
- The cut is bitwise-exact with high probability, not by guarantee: a tiny addend can still flip an LSB. Verify by bitwise diff.
- Chunked prefill and recurrent decode already differ algorithmically, so this adds no new class of drift.

**3. Gain and cost.**
- Occupancy for heads with short horizons rises from 32 CTAs to ≤ 188.
- Expected end-to-end gain: +3% to +8% on `sm_120` for ≥ 32K prompts (inter-chunk ≈ 6% of the layer budget at 60K t/s). `sm_121`: +2% to +5%.
- Warm-up recompute overhead is ≤ $W/\text{segment}$, about 3%. VRAM: 0.

**4. 30-min kill test.**
- Measure the per-head horizon histogram on 2K real prompts. Prefill 64K tokens, full layer.
- **PASS:**
  - ≥ 40% of heads are cuttable at $W \le 4$ chunks.
  - Final GDN states are bitwise-equal (or max relative difference ≤ $2^{-24}$) versus uncut.
  - End-to-end prefill ≥ +3%.
- **KILL:** < 25% of heads are cuttable.

---

## 6. Extreme Long Context (1M → 8M+)

### W5-L1 · ROUTE-INDEX: MoE Routing Signatures as a Free 16 MB Inverted Index for 8M Tokens

**1. Hook.** Every prefill token already computes an 8-of-256 expert set at every MoE layer. That set is a learned, semantic sparse code that today is thrown away.

Store per-page expert bitmaps for 4 mid-depth layers. At decode, the current token's own routing (computed before the QSA layers that need retrieval) scores pages by IDF-weighted overlap. Top pages, the local window and attention sinks then get exact QSA attention. The index costs bytes we already pay for; only the bitmaps are new. This works for any MoE with interleaved attention. Prior hash and sketch indexes used key geometry; this uses *routing semantics*.

**2. Exact math.**
- Page size 64 tokens. Index layers $\mathcal S$: 4 MoE layers below the first retrieving QSA layer.
- Bitmap per page: $\mathbf b_{p,\ell} \in \{0,1\}^{256}$, set when expert $e$ appears ≥ 2× in the page.
- Score: $s_p = \sum_{\ell \in \mathcal S} \sum_{e \in E_\ell(q)} \mathrm{idf}_{\ell,e} \cdot \mathbf b_{p,\ell}[e]$, with $\mathrm{idf} = \log \frac{\#\text{pages}}{\#\text{pages using } e}$.
- Attend exactly over the top $P = 256$ pages (16K tokens) plus window plus sinks.
- Index size: 8M/64 × 4 × 32 B = **16 MB**. Scoring reads 16 MB per token (AND plus popcount).

**3. Gain and VRAM.**
- `sm_121` (128 GB UMA): 80 GB fp8 KV resident. Decode attention reads 16K tokens × 10 KB = 164 MB instead of 80 GB, giving ~150 t/s-class decode at 8M.
- 24 GB consumer GPUs: KV lives in host RAM. Top pages cost ~21 MB/token over PCIe 4.0 (~0.85 ms).
- Exactness is *empirical recall*, not certified. Pair with W5-L2 for certified bounds.

**4. 30-min kill test.**
- RULER/NIAH multi-key plus code-retrieval tasks at 128K, 1M and 4M on `sm_121`.
- Ground truth: the top-$P$ pages by exact full-scan attention mass on the QSA layers.
- **PASS:** recall@256 pages ≥ 0.97 of true attention mass, needle-exact accuracy within 1 point of full attention at 1M, and index plus scoring time ≤ 5% of a decode step.
- **KILL:** recall < 0.85, meaning routing is not retrieval-semantic.

### W5-L2 · ROPE-MERA KV: RoPE-Commuting Pair Disentanglers With a Certified Residual Bound

**1. Hook.** This applies MERA-style disentanglers *across adjacent tokens*. It exploits the strong token-to-token correlation of pre-RoPE key channels (consistent outlier and low-frequency bands). Coarse coordinates stay on device; exact residuals go to host or UMA.

The trick is commuting with RoPE. The disentangler acts **per rotary plane on token pairs** (a 4×4 orthogonal per plane, from closed-form PCA of the pair covariance). Scoring therefore stays a cheap per-plane contraction, and the residual norm gives a **certified** score bound: rotations preserve norm. Prior certified KV schemes (CERT-PAGE, ENVELOPE, HULL-KILL) bounded keys *individually*. This one compresses *across tokens* with a certificate.

**2. Exact math.**
- For plane $i$ and pair $j$: $u = [k_{2j,i};\, k_{2j+1,i}] \in \mathbb R^4$ (pre-RoPE).
- $Q_i = \mathrm{eig}(\mathbb E[u u^\top])$. Keep $r_i \in \{1, 2, 3, 4\}$ coarse coordinates $z_{j,i} = Q_{i,:r_i}^\top u$, with the residual $\rho_{2j}, \rho_{2j+1}$ as 1-byte norm codes on device.
- Coarse score: $\hat s_t = \sum_i \left(A_{i,t}^\top R_{\theta_i t}^\top q_i\right) \cdot z_{j,i}$, where $A_{i,t}$ is the top or bottom half of $Q_{i,:r_i}$. That costs ~6 flops per plane.
- Bound: $|s_t - \hat s_t| \le \|q\| \cdot \rho_t$. Fetch the exact keys and values from host only for tokens with $\hat s_t + \|q\|\rho_t \ge \tau_k$, where $\tau_k$ is the running k-th best lower bound $\hat s - \|q\|\rho$.
- Multi-level MERA extends this to 4-token blocks, with plane-wise disentanglers between neighboring pairs.

**3. Gain and VRAM.**
- If the mean $\sum_i r_i / (2 \cdot 128) \approx 0.5$, device-side keys shrink 2×.
- 8M context on `sm_120` (96 GB): 40 GB coarse K on device plus values and residuals on host via pinned zero-copy.
- On `sm_121`: everything is resident with 2× fewer scanned bytes.
- Needle-exactness is **certified**: no token whose true score can enter the top-k is skipped.

**4. 30-min kill test.**
- Measure per-plane pair-PCA energy compaction on real QSA keys from 1M-token traces. Then run NIAH multi-key at 1M on `sm_121`.
- **PASS:**
  - Mean retained-dimension ratio ≤ 0.6 at ≥ 99.5% energy.
  - Certified fetch set ≤ 2% of tokens.
  - Needle accuracy identical to full attention.
  - End-to-end decode bytes per token ≤ 0.6× the full fp8 scan.
- **KILL:** ratio > 0.8, meaning adjacent pre-RoPE keys are not correlated enough.

---

## 7. Dependency and Priority Map

| ID | Category | Depends on | First run on | Kill bar (summary) |
|---|---|---|---|---|
| W5-Z1 ORDER-LOCK | Zero-drift | none | 3090 + `sm_120` | any non-zero layer difference |
| W5-U4 GROUP-TEST | Universal | none | `sm_120` (83 GB) | recovery ≤ 2× most-visited |
| W5-Z2 QUOTIENT-HESSIAN | Zero-drift | W5-U4 map (optional) | `sm_120` | ≤ 17/20 |
| W5-D1 PDL-HAZARD-FILL | Decode | none | `sm_121` | bubble < 8% |
| W5-D2 PAD-ROW VERIFY | Decode | W5-Z1, W5-U2 | `sm_121` | $a < 0.5$ or byte mismatch |
| W5-U2 ABSINT-DRAFT | Universal | W5-Z1 for losslessness | `sm_120` | acceptance < 0.4 |
| W5-P1 STAGE-ONCE MXFP8 | Prefill | W5-Z1 | `sm_121` | KLD ≥ +15% |
| W5-U1 SMOOTH-CERT | Universal | none | `sm_120` | ΔAUROC < 0.03 |
| W5-U3 BTS-VOTE | Universal | none | `sm_120` | SP ≤ MV |
| W5-L1 ROUTE-INDEX | Long context | none | `sm_121` | recall < 0.85 |
| W5-L2 ROPE-MERA KV | Long context | none | `sm_121` | dimension ratio > 0.8 |
| W5-Q1 MOE-LEDOIT-RD | Quant | none | `sm_120` | shrinkage gain < 3% |
| W5-Q2 CEA | Quant | none | `sm_120` | on-domain KLD worse than matched EXL3 |
| W5-P2 CFL-HORIZON | Prefill | none | `sm_120` | < 25% of heads cuttable |

**Run order.** Start with W5-Z1, because it fixes the live MQ3A STT collapse and unlocks W5-D2, W5-P1 and W5-U2. Then run W5-U4, whose damage map feeds W5-Z2 and both quant ideas. Next run W5-D1 and W5-D2, which are the cheapest decode wins. The moonshots (W5-U1, W5-U3, W5-L1, W5-L2) each fit a single 30-minute slot.