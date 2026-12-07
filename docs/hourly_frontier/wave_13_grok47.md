Wave 13 is fourteen new bets. Anchors are the live numbers: verified Full FP8 `1x` C1 is **311.33–312.20 tok/s**, noteVerify projects **~325–330**, Spark `M-FP2-B5` `1x` C1 is **69.05**, EXL3 `1x` C1 is **286.4–290.9**. Every speed below is a design point with a kill bar, not a silicon claim. Short-prompt `1x` is stated first on every idea. Hot-path flags `DRAFTER_BIAS=1`, `W6-Z01`, `DFLASH2_FP8=1`, `PARITY=1`, and `RollbackKey` stay on.

## 1. Universal wildcards

### W13-U01 · EHRHART-COUNT

**Plain-English Hook.** When the model claims a loop or a linear policy has exactly \(N\) integer settings, count the integer points of the polyhedron it emits and accept the claim only if the count matches.

**Exact Math.** The model emits \(A \in \mathbb{Z}^{m \times d}\), \(b \in \mathbb{Z}^m\), \(d \le 4\), \(m \le 16\), entries bounded by \(20\). The feasible set is \(P = \{x \in \mathbb{R}^d : Ax \le b\}\). For \(d = 2\), Pick’s theorem gives the exact count \(|P \cap \mathbb{Z}^2| = \mathrm{Area}(P) + B/2 + 1 - h\), with \(B\) the boundary lattice count and \(h\) the holes. For \(d = 3,4\), the Ehrhart quasipolynomial \(L_P(t) = |tP \cap \mathbb{Z}^d|\) has degree \(d\). The host checks the claimed \(N\) by exact enumeration inside the bounding box when \(|\mathrm{box}| \le 8 \times 10^6\), which covers the kill set. A claim is accepted only on equality.

**Exact Expected Gain and Budget.** `1x` C1 stays **311.3–330 tok/s** on `sm_120` and **69.05 tok/s** on `sm_121`, because the counter runs on the host after generation. Extra VRAM is **0**. Extra GPU energy is **0 J/token**. The win is integer-count items: design point is the tool path solving the cases the bare sampler misses, at under 15% more generated tokens.

**Distinct from** Induction Motor, which jumps a loop by guessing. Here the host counts.

**Kill test, under 30 min.** Twenty-five integer-count problems with boxes the harness can brute-force. **PASS** if the tool path matches brute force on at least **24/25**, the bare model scores at most **14/25**, and a feature-off `1x` C1 replay stays within **1%** of **311.33**. **KILL** if tool agreement is under **20/25**, the bare model already scores at least **22/25**, or `1x` drops more than **2%**.

### W13-U02 · TRANSFER-POW

**Plain-English Hook.** When the model claims “this grammar, tiling, or path family has \(N\) objects of length \(n\)”, it emits a transfer matrix and the host evaluates \(T^n\) exactly, then checks \(T\) against a short dynamic program.

**Exact Math.** The model emits \(T \in \mathbb{Z}^{k \times k}\), \(k \le 8\), plus \(u, v \in \mathbb{Z}^k\). The claimed count is \(N = u^\top T^n v\). The host computes \(T^n\) by exponentiation by squaring in \(O(k^3 \log n)\) integer arithmetic. Soundness is the finite check \(u^\top T^{t} v = \mathrm{DP}(t)\) for every \(t \le 20\). If any \(t\) disagrees, the matrix is rejected and the model may repair once. For \(n > 20\), acceptance requires the DP check plus exact \(T^n\).

**Exact Expected Gain and Budget.** `1x` C1 stays **311.3–330 / 69.05 tok/s** (`sm_120` / `sm_121`). VRAM **0**, GPU watts **+0**. A \(k=8\) power at \(n = 10^6\) is a few thousand integer ops, under **50 µs** on the host. Design point: exact counts on path and regex families where the bare sampler drifts once \(n\) leaves the range it can unroll.

**Distinct from** Berlekamp–Massey, which discovers a recurrence from samples. Here the model proposes \(T\) and the host evaluates and audits it.

**Kill test, under 30 min.** Twenty counting problems (paths, tilings, regular languages), \(n\) up to \(10^6\), with a DP oracle. **PASS** if host plus model is exact on at least **18/20**, the bare model is exact on at most **10/20**, and feature-off `1x` C1 stays within **1%**. **KILL** if a well-formed \(T\) appears on under half the prompts, or exact matches are under **14/20**.

### W13-U03 · ELLIPSOID-CUT

**Plain-English Hook.** On a packing or scheduling LP, the model does not emit the solution. It emits one violated linear inequality per round, and the host shrinks an ellipsoid until the center is feasible.

**Exact Math.** Variables \(x \in \mathbb{R}^n\), \(n \le 40\). Start from a Euclidean ball \((c_0, H_0)\) large enough to contain the feasible box. At round \(k\) the host sends the center \(c_k\). The model returns \(a \in \mathbb{R}^n\) and \(\beta\) with \(a^\top H_k a = 1\) and the cut \(a^\top x \le a^\top c_k - \beta\), \(\beta > 0\), or it certifies feasibility. The shallow-cut update is
\[
c' = c - \frac{1+\beta}{n+1} H a, \qquad
H' = \frac{n^2(1-\beta^2)}{n^2-1}\left(H - \frac{2(1+n\beta)}{(n+1)(1+\beta)} Haa^\top H\right).
\]
Stop at feasibility, at \(15\) cuts, or when the ellipsoid volume drops below the reference optimality gap of **5%**.

**Exact Expected Gain and Budget.** `1x` C1 unchanged at **311.3–330 / 69.05**. The SDP-free update is host arithmetic on a \(40 \times 40\) matrix, under **1 ms** per cut. GPU cost is one short generation per cut. Design point: at most **40%** of the tokens of a generate-the-whole-assignment baseline, on packing instances whose optimum a host LP solver can score.

**Distinct from** Dual Bid, which asks for prices, and from EIG oracles, which pick questions. The host state is an ellipsoid.

**Kill test, under 30 min.** Ten packing LPs with \(n \le 40\) and a reference optimum. **PASS** if at least **7/10** finish within **5%** of optimal, total model tokens are at most **40%** of the unconstrained baseline, and feature-off `1x` stays within **1%**. **KILL** if **6/10** or more never receive a valid separating plane, or token savings are under **10%**.

### W13-U04 · LEHMAN-SWITCH

**Plain-English Hook.** A plan that only works if every dependency survives is fragile. The model emits the dependency graph, and the host plays the Shannon switching game: the plan is kept only if the short player can reconnect the terminals against an optimal cutter.

**Exact Math.** The model emits an undirected multigraph \(G=(V,E)\) with \(|V| \le 64\), two terminals \(s,t\), and edge set equal to the plan’s dependencies. Lehman’s criterion reduces the undirected switching game to a matroid-partition test: the short player wins if and only if \(G/\)(the terminal identification used by the game) contains two edge-disjoint spanning trees. The host runs matroid partition, \(O(|V|^2|E|)\). Failure returns the bridge certificate (a cut of one edge). The model may add one redundant edge and resubmit, at most three times.

**Exact Expected Gain and Budget.** `1x` C1 unchanged at **311.3–330 / 69.05**. Graph state is under **8 KB** on the host. GPU watts **+0** on the hot path. Design point: code and tool plans that are connected but have a bridge get one extra edge and a recheck, instead of a full regeneration.

**Distinct from** the multicast-code designer, which invents a code for a broken link. Here the host is the adversary, and the test is two disjoint spanning trees.

**Kill test, under 30 min.** Twenty dependency graphs from real tool traces, plus ten planted bridges. **PASS** if every planted bridge is found, at least **4** previously failing repair tasks pass after one added edge, extra tokens are at most **15%**, and feature-off `1x` stays within **1%**. **KILL** if more than **40%** of emitted graphs are ill-formed, or fewer than **2** repairs change the outcome.

## 2. Radical quantization

### W13-Q01 · MP-BULK-SEED

**Plain-English Hook.** A weight matrix’s bulk singular vectors are noise-like once they fall inside the Marchenko–Pastur sea. Store the spikes exactly, and replace the bulk by a seed plus one variance.

**Exact Math.** For an expert \(W \in \mathbb{R}^{m \times n}\) with \(m=768\), \(n=2048\), aspect \(\gamma = m/n = 0.375\), rescale rows to empirical entry variance \(\sigma^2\). The Marchenko–Pastur upper edge is \(\lambda_+ = \sigma^2(1+\sqrt{\gamma})^2\). Compute the SVD and let \(r = |\{i : \lambda_i > \lambda_+\}|\), capped at **32**. Store the spike factors \(U_r, \Sigma_r, V_r\) in FP16, one bulk variance \(\sigma_b^2 = \frac{1}{mn-r}\sum_{i>r}\lambda_i\), and a 64-bit seed \(s\). Reconstruction used at matvec time is
\[
Wx \approx U_r \Sigma_r V_r^\top x + \sigma_b\, G_s x,
\]
where \(G_s\) is a seeded Gaussian matrix with entries \(N(0,1/n)\) applied by a two-pass structured multiply (seeded \(\pm 1\) Hadamard diagonal, then a diagonal of \(\sigma_b\)), never materialized. This is a spike-plus-bulk code, not a trellis fold and not a rank-256 hash collapse. If the spectrum is power-law and \(r\) hits the cap with more than **40%** of Frobenius energy still outside the spikes, the block is marked **ineligible** and stays on the existing EXL3 code.

**Exact Expected Gain and Budget.** `1x` first, and only on eligible experts. Spike storage at \(r=16\) is \(16(m+n)\cdot 2 = 90\,\mathrm{KB}\) per expert, against EXL3 at **2.633 bpw** which is about **516 KB** for this shape, a **0.17×** body. If eligible experts hold **60%** of expert traffic and experts are **60%** of decode traffic, traffic factor is \(0.40 + 0.60(0.40\cdot 1 + 0.60\cdot 0.17) = 0.40+0.36 = 0.76\) wait, recompute cleanly: non-expert **0.40**, ineligible-expert **0.60×0.40=0.24**, eligible-expert **0.60×0.60×0.17=0.061**, total **0.70**, speedup **1.42×**. Design point: Spark EXL3 port **~110 → ~155 tok/s** if the port is bandwidth-bound, and `sm_120` EXL3 **286 → ~400 tok/s**. Ineligible fallback keeps the current **286.4–290.9**. VRAM design point for a fully eligible body: **22.11 × (0.5/2.633) ≈ 4.2 GiB** of expert spikes, inside **8 GiB**. Watts fall with bytes, cap unchanged at **300 W**. Quality target if the proxy passes: full-vocab KL under **0.0151** and top-1 at least **98.15%** versus BF16, then AIME25 / GPQA-D / LCB v6 against the **99.6%** BF16 bar. The 30-minute test does not claim those benchmarks.

**Distinct from** BBP telemetry, which watches activation spectra online, and from a stored SVD residual. The bulk has no stored coordinates.

**Kill test, under 30 min.** One mid-layer, all experts, on GPU. Minute 5: plot the spectrum. **KILL** if median spike energy \(\sum_{i\le r}\lambda_i / \|W\|_F^2 < 0.50\), or if median \(r\) hits 32 with more than **40%** energy left. Otherwise quantize, teacher-force **512** tokens. **PASS** if that layer’s full-vocab KL is at most **1.25×** the same layer’s EXL3 KL, top-1 agreement is at least **98.15%**, reconstructed matvec max abs error on a **128**-vector probe stays under **0.15\(\|Wx\|\)**, and a **1024**-token expert-only microbench is at least **1.5×** the EXL3 kernel on `sm_121` at the same watt cap. **KILL** if KL exceeds **1.5×** EXL3 or the microbench is under **1.2×**.

### W13-Q02 · FTLE-BITS

**Plain-English Hook.** Bits should sit on layers that stretch perturbations and on SwiGLU neurons that actually fire. Contracting layers and dead neurons subsidize them.

**Exact Math.** Along **32** calibration trajectories, estimate the finite-time Lyapunov exponent of each layer map \(F_\ell\) by a forward difference:
\[
\lambda_\ell = \frac{1}{32}\sum_{t=1}^{32} \log \frac{\|F_\ell(x_t+\varepsilon v_{t-1}) - F_\ell(x_t)\|}{\varepsilon\|v_{t-1}\|},
\]
with \(\varepsilon = 10^{-3}\) and \(v\) renormalized each step. Inside an expert, the hidden unit \(h_i = \mathrm{silu}(g_i)\,u_i\) gets leverage
\[
L_i = \mathbb{E}[|h_i|]\,\|W^{\mathrm{down}}_{i,:}\|_2.
\]
Rows of a layer receive a bit class by \(L_i\): top **20%** get **4** bits, middle **30%** get **2** bits, bottom **50%** get **1** bit, except any neuron with \(\mathbb{E}[|h_i|] < 10^{-4}\) on **both** a prose split and a math split, which gets **0** bits and reconstructs as zero. The layer multiplier is \(\max(\lambda_\ell, 0)\) normalized so the corpus mean rate is **1.85 bpw**. Floor **0.8 bpw** on any layer with \(\lambda_\ell > 0\).

**Exact Expected Gain and Budget.** `1x` first. Mean **1.85 bpw** against EXL3 **2.633** is a **0.70×** expert body: **22.11 × 1.85/2.633 = 15.5 GiB**, inside **16 GiB**. If expert traffic is **60%** of decode, traffic factor is \(0.40+0.60\cdot 0.70 = 0.82\), design point **286 × 1/0.82 ≈ 349 tok/s** on the `sm_120` EXL3 path and a proportional lift on the Spark EXL3 port (**110 → ~134** if that port is real and bandwidth-bound). Watts follow bytes, still **≤ 300 W**. Zero-bit neurons are the only path under **1.5 bpw**, and only if the second-split test allows them.

**Distinct from** DC-gain allocation on recurrent heads. The scalar is the measured expansion of the full layer map, and the within-layer mask is activation leverage, including a hard zero bucket.

**Kill test, under 30 min.** One model, one GPU, **32+32** tokens. **KILL** immediately if \(\mathrm{std}(\lambda_\ell) < 0.05\) nats (the schedule is uniform) or if the math split activates more than **5%** of neurons the prose split marked dead (the zero bucket is illegal; rerun with a **1**-bit floor). **PASS** if at mean rate **≤ 1.90 bpw** the held-out **256**-token top-1 is at least **98.15%** versus BF16 and full-vocab KL is at most **0.90×** the KL of a uniform **1.90 bpw** quantizer of the same alphabet. **KILL** if top-1 is under **97%** or KL is worse than uniform.

## 3. Zombie rescues

### W13-Z01 · ROUTER-SPAN-DIAG

**Plain-English Hook.** `W12-NEON-07` reached **80.75 tok/s** `1x` on Spark with exact **6/6** and then fell to **16/20** because whitened `OUT_COMP` moved the residual off the router’s row space. A single diagonal, fit in that row space, puts the expert set back without touching the fast weights.

**Exact Math.** Let \(R \in \mathbb{R}^{E \times d}\) be the router, \(E=256\), \(d=2048\). Collect paired residuals \((y_t, z_t)\) on **4096** tokens, \(y\) from the whitened `P1-B0 + OUT_COMP=2` stack, \(z\) from BF16. Fit a diagonal \(A=\mathrm{diag}(a)\) by ridge least squares,
\[
\min_a \sum_t \|R (a \odot y_t) - R z_t\|_2^2 + \lambda \|a-1\|_2^2, \quad \lambda = 10^{-3}.
\]
The design matrix has columns \(M_{t,e,i} = R_{e,i} y_{t,i}\). Unknowns: **2048** per layer. Store \(a\) as FP16, **4 KB/layer**, about **192 KB** for 48 MoE layers. Apply \(y \leftarrow a \odot y\) immediately before the router. Expert weights, whitening, and `OUT_COMP` stay as in the **80.75** run.

**Exact Expected Gain and Budget.** `1x` first: Spark design point **≥ 78 tok/s** against the measured **80.75**, because the extra kernel is \(d\) multiplies, under **0.01 ms**. `sm_120` `1x` is whatever that same stack measures there; the diagonal does not add a weight read. VRAM **+192 KB**. Watts unchanged within **1 W**. Quality design point: expert top-8 Jaccard versus BF16 at least **0.96**, Hard-20 **19/20**, exact **6/6** with **0** flips.

**Distinct from** one bias per expert. The parameters are a diagonal on the residual, the loss is the router output, and the object being rescued is specifically `W12-NEON-07` at **16/20**.

**Kill test, under 30 min.** Fit on Spark, then **256** held-out tokens and the four Hard-20 misses if they are reproducible, else full Hard-20. **PASS** if Jaccard **≥ 0.96**, at least **3 of 4** misses flip back (or full Hard-20 **≥ 19/20**), exact **6/6** stays **0** flips, and `1x` C1 **≥ 78.0 tok/s**. **KILL** if Jaccard **< 0.92**, two or more of those misses remain, any exact flip appears, or `1x` **< 76**.

### W13-Z02 · ERRSPAN-4

**Plain-English Hook.** The NVFP4 hot head cut drafter time from **0.90 ms to 0.52 ms** and still lost `1x` (**290.67 → 282.11**) because the logit error is structured. A rank-4 map from the drafter hidden state adds that structure back, and the verify path stays the FP8 target.

**Exact Math.** On **2048** calibration positions, with drafter hidden \(h \in \mathbb{R}^{d}\) and hot-vocab error \(e = z_{\mathrm{FP16}} - z_{\mathrm{NVFP4}} \in \mathbb{R}^{4096}\), take the top **4** left singular vectors \(U_4\) of the error matrix. Fit \(B \in \mathbb{R}^{4 \times d}\) by least squares so \(e \approx U_4 B h\). Runtime, drafter only:
\[
z = z_{\mathrm{NVFP4}} + U_4 (B h).
\]
Storage: \(U_4\) is \(4096 \cdot 4 \cdot 2 = 32\,\mathrm{KB}\), \(B\) is \(4 \cdot d \cdot 2\) (**8 KB** at \(d=1024\)). Compute is about **2×10^4** FMAs, under **0.02 ms**. The target verify, `RollbackKey`, parity, and `DRAFTER_BIAS` are untouched, so a committed token is still the target token.

**Exact Expected Gain and Budget.** `1x` first, design point **≥ 300 tok/s** on `sm_120` if the rank-4 span covers the acceptance loss, against the regressed **282.11** and the pre-head **290.67**. Draft time design point **0.54 ms**. Spark: the same head was under **+3%**; design point is “no worse than the pre-head Spark `1x`”, and a gain only if acceptance was the limiter there too. VRAM **+40 KB**. Watts: the extra FMAs are under **0.5 W** at the C1 duty cycle. Exact **6/6** and Hard-20 stay at the target-model values by construction if the correction is drafter-side. The test still checks.

**Distinct from** `DRAFTER_BIAS`, which is an online vocabulary bias from rejections. This is an offline rank-4 regression of the NVFP4 residual on \(h\).

**Kill test, under 30 min.** Minute 5, on the calibration SVD: **KILL** if the top **4** singular values explain under **25%** of \(\|e\|_F^2\). Otherwise fit, score **1024** held-out positions, then one `sm_120` `1x` C1. **PASS** if drafter top-1 versus the FP16 head is at least **97%**, `1x` C1 **≥ 300 tok/s**, Hard-20 **≥ 19/20**, exact **0** flips. **KILL** if top-1 **< 90%**, `1x` **< 290**, or any exact flip appears.

## 4. Decode speed

### W13-D01 · FORCED-SPAN-AMORTIZE

**Plain-English Hook.** On schema-bound output, a run of tokens with a single legal continuation needs no neural draft. A lexer emits that run, and one target verify updates GDN and KV for the whole run, so one weight read pays for every forced token.

**Exact Math.** A runtime DFA or JSON-schema lexer \(L\) maintains legal set \(S_t\). A forced span is a maximal run \(t, t+1, \ldots, t+\gamma-1\) with \(|S_{t+j}|=1\) and \(\gamma \le 32\). The draft is that unique string. Draft cost is the lexer, under **0.05 ms**. The target then runs one verify of \(\gamma\) rows with the existing DFlash2 verify, `DRAFTER_BIAS`, `SLOT-TILT`, parity, and `RollbackKey`. Weight bytes \(B_W\) are read once per expert in the union. Row cost is \(\gamma\, c_{\mathrm{row}}\). Time for the span is \(T = T_L + T_W + \gamma\, c_{\mathrm{row}}\). Tokens per weight-read equal \(\gamma\) when the lexer was right, which it is by the constraint, not by a guess: illegal tokens are masked, so the forced token is the only legal sample. State still advances through all \(\gamma\) rows. Let \(f\) be the fraction of C1 tokens that fall in such spans, and let \(a\) be the current mean accepted length. The C1 design-point ratio is
\[
\frac{1}{(1-f) + f \cdot (a / \gamma_{\mathrm{eff}})}
\]
with \(\gamma_{\mathrm{eff}} = \gamma / (1 + \gamma c_{\mathrm{row}}/T_W)\).

**Exact Expected Gain and Budget.** `1x` first. At the projected **325 tok/s**, \(\gamma=32\), \(a=4\), \(c_{\mathrm{row}}/T_W = 1/16\): if **\(f=0.55\)**, ratio **1.72**, design point **~560 tok/s**; if **\(f=0.65\)**, ratio **1.93**, design point **~630 tok/s**, past **606.8**, at **≤ 300 W** because the extra work is the verify rows already paid for by DFlash. If \(f < 0.35\), the same formula stays under **420 tok/s** and the 606 claim is dead. Spark M4C: the same \(f\) multiplies the EXL3 port. An EXL3 port at **100 tok/s** with \(f=0.55\) and the same ratio lands near **170 tok/s** on schema spans and near **140 tok/s** blended, above **119.8**, if the port is bandwidth-bound and the lexer is free. VRAM **+0**. The lexer graph is host-side, under **1 MB**. GEO_JSON is the favorable case; prose C1 is the hostile case.

**Distinct from** a grammar mask that still runs a neural draft and a full head. Forced spans have no drafter GEMV at all.

**Kill test, under 30 min.** Minute 2: measure \(f\) on the real C1 prompt mix and on GEO_JSON, with the production schema family. **KILL** the 606 claim immediately if C1 \(f < 0.35\). If \(f \ge 0.35\), run one `sm_120` `1x` C1 and one GEO_JSON, watt cap **300**. **PASS** if C1 `1x` **≥ 500 tok/s** or, when \(0.35 \le f < 0.55\), C1 matches the formula within **10%** and is at least **400 tok/s**, GEO_JSON is at least **1.5×** the current **723.8**, Hard-20 **≥ 19/20**, exact **0** flips, watts **≤ 300**. Spark **PASS** if the EXL3 port’s `1x` **≥ 120 tok/s** under the same lexer. **KILL** if any exact flip appears, watts exceed **300**, or measured `1x` is more than **15%** below the formula.

### W13-D02 · NVFP4-MARGIN-FALLBACK

**Plain-English Hook.** Basalt’s **606.84** is native NVFP4 traffic. Store linears as NVFP4, add the mean residual once, and recompute a layer in FP8 only when the top-2 margin is inside the measured noise.

**Exact Math.** Offline, each linear row is cast to E2M1 with a per-32-block scale. The mean activation \(\mu = \mathbb{E}[x]\) on **4096** tokens gives a correction \(r = (W-Q)\mu \in \mathbb{R}^{m}\), one FP16 vector per matrix. Online the GEMM is the native NVFP4 MMA plus \(y \leftarrow y + r\). No runtime RNG, so the map is deterministic. Per layer, store \(\sigma_\ell\), the 0.99 quantile of \(\|y_{\mathrm{FP8}}-y_{\mathrm{NVFP4}}-r\|\) projected onto the logit margin by a single offline adjoint vector \(g_\ell\). After the layer, if
\[
m_{\mathrm{top1}}-m_{\mathrm{top2}} < 3\,|g_\ell^\top r_{\mathrm{live}}| + 3\sigma_\ell,
\]
recompute that layer’s linears from the FP8 master and continue. Fallback fraction \(q\) is the share of layers that take this path. Weight-byte factor versus FP8 is \(0.5(1-q)+q\).

**Exact Expected Gain and Budget.** `1x` first. With weights at **85%** of C1 traffic and \(q=0.08\), traffic factor is \(0.15+0.85\cdot(0.5+0.5\cdot 0.08) = 0.15+0.85\cdot 0.54 = 0.609\), speedup **1.64×**. From **325 tok/s** that is **~530 tok/s**. From **312** it is **~510**. Clearing **606** needs \(q \le 0.03\) and weight share **≥ 90%** (factor \(\le 0.15+0.90\cdot 0.515 = 0.614\) is not enough). The arithmetic: factor **0.536** gives **1.87×** and **325×1.87 ≈ 608**. That factor is weight share **0.95**, \(q=0.05\): \(0.05+0.95\cdot 0.525 = 0.549\), speedup **1.82×**, design point **~590 tok/s**. So **606 is in range only if minute-1 weight share ≥ 0.90 and \(q \le 0.04\)**. Spark: **69.05 × 1.7 ≈ 117** from FP8, and an EXL3 port is a different base. On the FP8 Spark stack the design point is **115–130 tok/s** if \(q \le 0.08\), which clears **119.8** only at the top of that band. Storage of \(r\): one FP16 vector per linear, on the order of **50–150 MB**, inside both cards. Watts: fewer DRAM joules, fallback layers cost a second read; cap **≤ 300 W** is a PASS condition, not an assumption.

**Distinct from** stochastic-rounding prefill and from antithetic KV phases. The rounding is a frozen NVFP4 cast, the repair is a mean vector, and the firewall is a per-layer margin test that reverts to FP8.

**Kill test, under 30 min.** Minute 1: measure weight-byte share of C1. **KILL** the 606 claim if that share is under **0.75** (the ceiling cannot reach 606). Minute 10: one layer family, estimate \(q\) on **256** tokens. **KILL** if \(q > 0.20\). Otherwise full `1x` C1 on `sm_120` at **300 W**. **PASS** if `1x` **≥ 520 tok/s**, \(q \le 0.10\), watts **≤ 300**, Hard-20 **≥ 19/20**, exact **0** flips. Stretch **PASS** if `1x` **≥ 606** and \(q \le 0.04\). Spark **PASS** if FP8-stack `1x` **≥ 120 tok/s** at the same \(q\). **KILL** if any exact flip appears or Hard-20 is under **19/20**.

## 5. Prefill speed

### W13-P01 · LAGRANGE-SOFTMAX

**Plain-English Hook.** Low-score attention pairs are a short Taylor polynomial in a few low-frequency RoPE planes. High-score pairs, the ones that hold needles, stay exact. The remainder term says which is which.

**Exact Math.** Split each head’s query and key into a low-frequency part \(P_8\) (eight RoPE-paired coordinates) and the orthogonal high part. Let \(u_{\mathrm{lo}} = q_{\mathrm{lo}}\cdot k_{\mathrm{lo}}\) and \(u_{\mathrm{hi}} = q_{\mathrm{hi}}\cdot k_{\mathrm{hi}}\). Degree \(p=2\) on the low part has exact monomial features of dimension \(8\cdot 9/2 = 36\). A pair may take the polynomial path only if \(|u_{\mathrm{hi}}| \le \delta = 0.25\) and \(|u_{\mathrm{lo}}+u_{\mathrm{hi}}| \le \tau = 2\). The Lagrange remainder of \(\exp\) then satisfies \(|R_3(u)| \le e^{|u|}|u|^3/6\), and the high-part relative gap is at most \(e^{\delta}-1\). If either test fails, that pair uses exact attention. Running state per head is the \(36 \times d_v\) feature-value sum, a few megabytes across all QSA layers, not a multi-gigabyte chunk. GDN is not in this path, so \(p90(\alpha)\ge 0.9991\) is untouched.

**Exact Expected Gain and Budget.** `1x` decode first: the polynomial path is prefill-only, so `1x` C1 stays **311.3–330 / 69.05**. Let \(s\) be QSA’s share of PF32k time and \(b\) the fraction of pairs that fall back to exact. Attention time scales by about \(b + (1-b)\cdot(36/d)\). With \(d=128\), the feature term is **0.28** of a full score, plus the V apply. Design point: \(s=0.50\), \(b=0.12\), attention factor **0.40**, overall PF factor \(0.50+0.50\cdot 0.40 = 0.70\), speedup **1.43×**. That takes PF32k from **13,486 to ~19,300** on `sm_120`, still short of **22.1K**. Reaching **22.1K** needs **1.64×**, which needs \(s \ge 0.55\) and attention factor \(\le 0.25\) (overall factor \(\le 0.61\)). Spark **4,520 × 1.64 = 7,410**, which clears **6,839** at that same operating point. Extra memory **< 64 MB**. Watts: fewer score FLOPs, cap **≤ 300 W**.

**Distinct from** a cone bound that drops the tail. Low pairs still contribute mass, through a degree-2 feature whose error is the Lagrange remainder.

**Kill test, under 30 min.** Minute 1: measure \(s\) on a 32K prefill. **KILL** if \(s < 0.35\) (22.1K is unreachable from this lever). Then one 4K and one 32K prefill with a planted needle in the top-score tail. **PASS** if fallback \(b \le 0.15\), the needle matches the exact-attention baseline, \(p90(\alpha)\) is unchanged, extra memory **< 0.5 GiB**, `sm_120` PF32k **≥ 20,000** at **≤ 300 W**, and Spark PF32k **≥ 7,000**. **KILL** if \(b > 0.40\), the needle misses, PF32k **< 16,000** on `sm_120`, or watts exceed **300**.

### W13-P02 · PEBBLE-SUMMA

**Plain-English Hook.** Prefill on these boxes is far from both the byte roof and the FLOP roof. The Hong–Kung pebble bound says how many bytes a GEMM is allowed to reread. If the live expert GEMM rereads far past that bound, a 2.5D SUMMA tile schedule is the missing factor.

**Exact Math.** For \(C = AB\) with \(A \in \mathbb{R}^{M \times K}\), \(B \in \mathbb{R}^{K \times N}\), and fast memory \(S\) bytes, any schedule moves
\[
Q \ge c \cdot \max\left(\frac{2MNK}{\sqrt{S}},\; MK,\; KN,\; MN\right)
\]
bytes, up to the small constant in the Ballard–Demmel–Holtz–Schwartz rectangular bound. Example design tile: \(M=4096\), \(K=2048\), \(N=768\), \(S = 128 \times 1024\), \(\sqrt{S} \approx 362\), so \(2MNK/\sqrt{S} \approx 36\,\mathrm{MB}\), while the compulsory FP8 footprint of \(A,B,C\) is about **13 MB**. The schedule is 2.5D SUMMA: panel the \(K\) dimension so each byte of \(A\) and \(B\) loaded into SMEM is reused \(\Theta(\sqrt{S})\) times before eviction, with TMA box loads and a double buffer. GDN’s scan is not retiled, so the alpha quantile stays put. No extra chunk buffer: SMEM is the fast memory already on the SM.

**Exact Expected Gain and Budget.** `1x` decode first: unchanged at **311.3–330 / 69.05**, because decode \(M=1\) is already a single panel and this schedule is for prefill \(M \ge 4096\). Let \(\rho\) be measured bytes divided by the compulsory footprint on one expert GEMM. Design point: \(\rho = 3\) gives about **1.8×** on the MoE portion. If MoE is **70%** of PF time, overall speedup is \(1/(0.30+0.70/1.8) = 1.45×\). `sm_120` **13,486 × 1.45 ≈ 19,600**, still short of **22.1K**. Clearing **22.1K** needs overall **1.64×**, which needs \(\rho \ge 4\) and MoE share **≥ 0.75** (MoE portion **2.2×**, overall \(1/(0.25+0.75/2.2) = 1.69×\), **13,486 × 1.69 ≈ 22,800**). Spark **4,520 × 1.69 ≈ 7,640**, past **6,839**. Extra VRAM **0**. Watts stay inside **300 W** if the schedule cuts traffic rather than raising clocks. The kill test is what decides whether \(\rho\) is real.

**Distinct from** asking the model to pebble a reasoning problem. This is the GEMM’s own I/O schedule, measured against the pebble lower bound.

**Kill test, under 30 min.** Minute 1: one expert GEMM, \(M=4096\), read `dram__bytes` and divide by the compulsory footprint. **KILL** if \(\rho \le 1.4\) (there is no traffic to reclaim). If \(\rho \ge 2\), retile that kernel only. **PASS** if the retiled kernel’s bytes are \(\le 1.3\times\) the pebble bound, kernel time drops by at least **1.6×**, a full PF32k then reaches **≥ 20,000** on `sm_120` at **≤ 300 W** and **≥ 7,000** on Spark, a 32K needle still matches, and \(p90(\alpha)\) moves by **0**. **KILL** if the retile is under **1.2×**, PF32k is under **16,000** on `sm_120`, or the needle misses.

## 6. Extreme long context

### W13-L01 · QUESTION-NEWTON-SCALE

**Plain-English Hook.** Needles already pass under `mask=1 + sealkv3`, and Hard-20 is **18/20** inside **24 GiB**. The miss is a scale problem on the question’s own queries. One Newton step on the existing per-coordinate key scales moves those logits, and it overwrites scales in place.

**Exact Math.** Let \(s \in \mathbb{R}^{d_h}\) multiply key coordinates, \(K_{tj}(s) = s_j K_{tj}\), starting at the scales sealkv3 already stores. For each QSA head, take the question-span queries \(\{q^{(r)}\}_{r=1}^{R}\), \(R \le 32\), and the BF16 attention outputs \(o^{(r)}_\star\). One Gauss–Newton step minimizes \(\sum_r \|o^{(r)}(s) - o^{(r)}_\star\|_2^2\). Scores are \(u_t = \sum_j q_j s_j K_{tj}\). The softmax Jacobian in score space is \(\mathrm{diag}(p)-pp^\top\). Chain rule into \(s\) and keep the diagonal Hessian
\[
H_{jj} = \sum_r \sum_t p_t(1-p_t)\,(q^{(r)}_j K_{tj})^2\,\|v_t\|_2^2.
\]
Update \(s_j \leftarrow s_j - H_{jj}^{-1} g_j\) with a backtracking line search of at most four halvings. Store \(s\) by overwriting the existing scale slot. Bytes added: **0**. If a head’s Newton step increases held-out question-span error, revert that head.

**Exact Expected Gain and Budget.** `1x` first: short-prompt C1 stays **286.4–290.9 tok/s** on the EXL3 stack and **311.3–330** on FP8, because no new bytes move at decode. C4 at 262K stays **≤ 24.0 GiB** by the overwrite. Design point: Hard-20 **19/20** with the 255K needle still passing. Watts unchanged.

**Distinct from** protecting a query-visible subspace, and from giving eight bits to retrieval heads. The stored object is the same scale table, refit by one Newton step on the question span.

**Kill test, under 30 min.** The `≤ 24 GiB` EXL3 stack, one 32K context that uses the same sealkv3 path, then Hard-20 and a 255K needle if the 32K proxy holds. **PASS** if Hard-20 goes from **18/20** to at least **19/20**, the needle still passes, measured C4 memory is **≤ 24.0 GiB**, and short `1x` C1 drops by at most **1%**. **KILL** if Hard-20 stays **≤ 18/20**, the needle misses, memory exceeds **24.0 GiB**, or any reverted-head count equals all QSA heads (the fit did nothing).

### W13-L02 · HAPAX-GDN-KV

**Plain-English Hook.** An 8M needle is a rare token. Predict ordinary QSA keys and values from the token embedding plus the GDN output already in registers, and store exact KV only for hapax positions and for rows the predictor cannot certify.

**Exact Math.** Per QSA layer, fit a ridge map on **8192** tokens:
\[
\hat k_t = a \odot o^{\mathrm{GDN}}_t + B\, e_{x_t}, \qquad
\hat v_t = c \odot o^{\mathrm{GDN}}_t + D\, e_{x_t},
\]
with \(B, D\) of shape \(d_h \times d_{\mathrm{model}}\) stored once per layer (about **8 MB** at \(d=2048\)), and \(a,c\) diagonal. A position is exact if its token id occurs at most **twice** in the document, or if \(\|k_t-\hat k_t\|_2 > \tau\). Choose the largest \(\tau\) such that the exact fraction is **≤ 0.05**. Every other position stores no KV. The logit perturbation from predicted rows is bounded by
\[
\sum_{t \notin \mathrm{exact}} \|q\|\,\|k_t-\hat k_t\| \le 0.10
\]
nats at the answer position, using the stored residual norm (one FP16 per predicted row, **2 bytes × 0.95 × N**). If the bound exceeds **0.10**, lower \(\tau\) and accept a larger exact set. If the exact fraction needed to meet the bound exceeds **0.05**, the context does not qualify. Hapax rows are stored FP8 and are bit-exact relative to the FP8 reference. GDN state itself is already resident and does not grow with \(N\).

**Exact Expected Gain and Budget.** `1x` first: for prompts under **32K** the path can stay on today’s KV, so C1 stays **311.3–330 / 69.05** and the EXL3 short `1x` stays **286–291**. At 8M, predicted rows cost **2 B** of residual norm plus the shared \(B, D\). Exact rows at fraction **0.05** and FP8 QSA KV: if 1M full FP8 QSA KV is about **16 GiB** (the residual of the **71.1 GiB** 1M run after a ~55 GiB FP8 weight guess; treat **16 GiB/M** as the assumption the kill test must replace with a measurement), then 8M full would be **~128 GiB**, and the exact slice is **0.05 × 128 ≈ 6.4 GiB**, plus residual norms **0.95 × 8×10^6 × 2 × heads × layers**. At **8 heads × 12 layers** that norm table is **1.5 GB**. Total design point **~8 GiB** for 8M QSA side state, inside a 24 GiB card only if the measured full-KV density is at least **4×** smaller than this assumption, or on the 96 GiB card with room to spare. The kill test measures the density instead of trusting the 16 GiB guess. Short-context Hard-20 is unchanged because the map is off below 32K.

**Distinct from** rematerializing a window from token ids, and from using the GDN state as a retrieval index. Common rows are a linear function of the live GDN vector and the embedding. Rare rows are stored exact. No forward rerun.

**Kill test, under 30 min.** Minute 1: measure true FP8 QSA KV bytes at 128K and scale. Minute 10: fit the map, report \(R^2\) and the exact fraction required for the **0.10** nat bound. **KILL** if \(R^2 < 0.70\) or the certified exact fraction exceeds **0.05**. Otherwise plant a hapax needle (a unique id) at 128K and at 1M. **PASS** if that id’s KV row is in the exact set, the decoded needle matches the full-KV FP8 baseline, the perturbation bound is **≤ 0.10**, and the measured 8M scale-up is **≤ 8 GiB** on the QSA side state. **KILL** if the needle id is not stored exact, the answer token differs, or the scale-up exceeds **8 GiB**.

## Adversarial review
**Request:** Fourteen novel Wave-13 moonshots with equations, byte budgets, and 30-minute kill bars, deduped against the 870 prior titles.

**Verdict:** COMMENT

### Spec coverage
- [x] Exactly 14 ideas, prefixes `W13-U01..U04`, `Q01..Q02`, `Z01..Z02`, `D01..D02`, `P01..P02`, `L01..L02`
- [x] Each has a hook, math, `1x`-first budget, and a numeric PASS/KILL bar
- [x] Quant pair targets the EXL3 v2 rate/quality problem without rank-256 trellis folding
- [x] Zombies target `W12-NEON-07` (80.75 tok/s, 16/20) and `W12-NEON-10` (0.52 ms head, 282.11 tok/s)
- [x] Decode, prefill, and long-context sections name the Basalt, LowKey, 24 GiB, and 8M bars
- [ ] No idea is guaranteed to clear 606.8, 22.1K, and 8M at once. The kill tests say when the design point is arithmetically unreachable

### Findings
- `W13-D02` MEDIUM. Native NVFP4 plus a small fallback reaches **606** only if weight-byte share is about **0.90** and fallback \(q \le 0.04\). The kill test already converts a miss into KILL rather than a soft pass.
- `W13-L02` MEDIUM. The **16 GiB per million tokens** figure is an assumption. The kill test replaces it with a measurement before any PASS.
- `W13-Q01` MEDIUM. Spike-plus-seeded-bulk is violent on purpose. Expected outcome may be KILL at minute 5 if expert spectra are power-law. That is the correct failure, not a hidden quality fallback.

### Edge cases checked
- Bit-exact verify paths (Z02 drafter-side, D01 constrained forced tokens, D02 deterministic cast) so exact **6/6** cannot move unless the kill test sees a flip
- GDN \(p90(\alpha)\) left untouched on both prefill ideas, and neither allocates a multi-gigabyte chunk
- Dedup contrasts written against the nearest excluded mechanisms (Induction Motor, Berlekamp, ZONO-style skips, query-subspace KV, pebble-as-reasoning, BBP telemetry)

### Verification run
- No GPU run. This turn is proposal text only. No file writes.

### Residual risk
- WATCH: D01’s 606 path depends on the forced-token fraction of real C1, which is unknown from the prompt and is the first measurement in its kill test.