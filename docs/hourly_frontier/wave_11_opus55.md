# Wave 11 · Opus 5.5 seat · 14 proposals (`W11-...`)

**Evidence boundary.** These are untested proposals. No new silicon numbers are claimed. I checked each one against the 721 excluded titles by name and by mechanism, and the closest prior entry is named for each idea. Every speed figure below is a design target, not a measurement.

**First GPU slots.** Run **W11-Z01** first. It has the cheapest kill test, starting with a one-minute source check, and the most direct path to `19/20` at `328 tok/s`. Run **W11-L01** second because it adds zero bytes. Run **W11-D01** third because it can be falsified offline from logged DFlash2 blocks.

---

## 1. Universal wildcard moonshots (`B=1`, MoE-bandwidth-safe)

### W11-U01 · `CFTP-POWER`: a coalescence certificate for power-distribution sampling
**Hook.** Two Metropolis chains over whole reasoning traces share one random tape. They start from the greedy trace and from a random sample. When they coalesce, that is evidence of mixing, so the sampler can stop. The rule replaces a fixed `k` with a stopping time measured on each prompt. Closest prior entries are REPLICA-SWAP and PARISI-REMC. Those exchange temperatures and have no coupling or stopping rule.

**Math.** The target is \(\pi_\alpha(y\mid x)\propto p(y\mid x)^\alpha\) with \(\alpha=4\). The proposal picks a cut \(i\sim U\{1..|y|\}\) and resamples the suffix from \(p\) using a shared Gumbel tape \(G_{(n,i+t),v}\). The tape is indexed by iteration and absolute position, so both chains draw identical noise at identical coordinates. The acceptance probability is \(A=\min\!\big(1,(p(y')/p(y))^{\alpha-1}\cdot |y|/|y'|\big)\), with a shared uniform \(U_n\). The run stops at the first \(n\) with \(y^{(a)}_n=y^{(b)}_n\), or at the cap \(N=24\). LLM state spaces have no monotone order, so this is a Johnson-style coupling diagnostic, not exact CFTP. The chains run sequentially on KV forks at `B=1`.

**Gain and budget.** Decode tokens are about \(\bar N\cdot |y|/2\) per prompt. Weight bytes per token are unchanged, and VRAM grows by one extra KV fork. Throughput is `1x` C1 (`303.45` on `sm_120`, `68.55` on `sm_121`). The cost lands only on hard prompts, and there are no new kernels.

**30-minute kill test.** Use 40 AIME/HMMT-style prompts and compare against majority vote at equal tokens. **PASS:** at least 35% of prompts coalesce within 24 steps, and accuracy on coalesced prompts is at least 4 points above equal-token majority. **KILL:** coalescence below 15%, or zero accuracy gain.

### W11-U02 · `GR1-SHIELD`: a reactive-synthesis shield over agent tool events
**Hook.** Write the agent protocol as a GR(1) specification, for example "read before edit", "test after edit", and "never repeat an identical failing call three times". Solve the game once. At runtime, mask only the tool-call names that lead outside the winning region. Closest prior entries are CBF-LOGIT and CBF-VIABILITY. Those project latent states. This shield works on a symbolic event automaton and leaves non-tool tokens untouched.

**Math.** Environment inputs are \(\Sigma_e=\{\text{pass},\text{fail},\text{err}\}\times\text{file-touched}\). System outputs are \(\Sigma_s\), the tool-call names. The specification is \(\varphi=\bigwedge_i GF\,a_i\rightarrow\bigwedge_j GF\,g_j\wedge G\,\text{safety}\). The winning region \(W\) comes from the Piterman-Pnueli-Sa'ar triple fixpoint \(\nu Z.\bigcap_j\mu Y.\bigcup_i\nu X\ldots\), which is \(O(|Q|^2)\) on a product automaton of 64 to 512 states. At each tool-name boundary, the shield masks logits of the first tokens of names \(\sigma\) with \(\delta(q,\sigma)\notin W\), found by walking the tokenizer trie.

**Gain and budget.** HBM traffic is zero. The shield needs a few hundred bytes of state, less than 50 µs per tool boundary on the CPU, and leaves the `1x` speed unchanged on both chips. The expected effect is that fewer wasted agent turns raise successful tasks per hour.

**30-minute kill test.** Use 60 SWE-style tasks and a six-property specification. **PASS:** protocol violations fall by at least 70%, solve rate rises by at least 3 points, and masks touch at most 0.5% of tokens. **KILL:** solve rate falls, or more than 2% of non-tool tokens are masked.

### W11-U03 · `DUAL-ANCHOR`: provenance gradients through the model's own arithmetic
**Hook.** A side interpreter re-executes every emitted equation using dual numbers. Each problem constant carries its own sparse ε-direction. A literal whose gradient is zero, yet whose value matches an expression that depends on the constants, is a hard-coded leak. A final answer with zero gradient on a constant that the model itself says matters is an error. The first line where either flag appears is where the repair starts. Closest prior entries are CHEN-CARRY and DIFFERENTIATE-DECISION. The first checks digits and the second prices interventions. Neither tracks provenance.

**Math.** Each constant \(c_j\) becomes \(c_j+\varepsilon e_j\), where \(e_j\in\mathbb{Q}^m\) is sparse. Every parsed line \(v_\ell=f_\ell(\cdot)\) is evaluated in \(\mathbb{Q}[\varepsilon]/\varepsilon^2\) with exact rationals, giving \((\mathrm{re}_\ell,\nabla_\ell)\). There are three flags. (a) \(\mathrm{re}_\ell\neq\) the stated value, which is an ordinary slip. (b) \(\nabla_\ell=0\) while \(\mathrm{re}_\ell\) matches some \(g(c)\) found by a PSLQ-lite search over earlier symbols. (c) The model answers "does the answer increase if \(c_j\) grows?" with a sign that disagrees with \(\operatorname{sign}\nabla_{\text{ans},j}\). On the earliest flag, the KV is forked at line \(\ell\) and resampled.

**Gain and budget.** VRAM and bytes per token are zero. The CPU interpreter costs under 1 ms per line, and repairs cost at most 1.3× tokens. The `1x` speed is unchanged.

**30-minute kill test.** Use 300 MATH/GSM-hard traces. **PASS:** the interpreter parses at least 50% of steps, localizes the first wrong step in at least 70% of incorrect traces with at most 5% false alarms on correct traces, and repair lifts accuracy by at least 3 points. **KILL:** parse coverage below 50%, or localization below 50%.

### W11-U04 · `CHAO1-STOP`: Good-Turing missing mass as the stopping rule
**Hook.** Species-richness estimators tell an agent how many bugs, failing inputs, lemmas, or distinct answers it has not yet seen. The agent stops sampling when the probability that the next attempt finds something new drops below ε. Closest prior entries are CHARNOV-PATCH and PROPHET-STOP. The first stops reading and the second sets best-of-n thresholds. Neither estimates unseen support.

**Math.** After \(n\) independent attempts, \(f_1\) and \(f_2\) count the distinct findings seen exactly once and exactly twice. The missing-mass estimate is \(\hat M_0=f_1/n\) (Good-Turing). Chao1 estimates \(\hat S=S_{obs}+f_1^2/(2f_2)\) and the undiscovered count \(\hat S-S_{obs}\). The agent stops when \(\hat M_0<\varepsilon\) and \((\hat S-S_{obs})<1\). For self-consistency voting, the agent stops when \(\hat M_0\) times the best rival share falls below the current lead margin.

**Gain and budget.** HBM traffic and VRAM are zero, and the bookkeeping is a counter table. The design target is a 30-50% token cut on exploratory agent work at matched recall. The `1x` speed is unchanged.

**30-minute kill test.** Use 40 seeded-bug repos with 5 to 15 bugs each, plus 100 maj@32 math prompts. **PASS:** recall stays at least 95% of the full-budget recall while using at most 60% of the tokens, and voting accuracy is unchanged within ±0.5 points. **KILL:** recall below 90% at 60% of the tokens.

---

## 2. Radical quantization and ultra-small sizing

### W11-Q01 · `IFS-COLLAGE`: fractal block-collage coding with the shared expert as the domain pool
**Hook.** Fractal image compression is applied to routed expert weights. Each 8×8 block becomes a contracted, dihedrally transformed, offset copy of a downsampled block from the always-loaded shared expert. That costs 0.3125 bpw, and a 1.25-bpw trellis codes the residual. Closest prior entry is WYNER-ZIV-COSET-MOE, which uses coset binning against the same side information. This idea uses explicit affine block matching and needs no lattice.

**Math.** \(\hat R_i=s_i\,T_{\tau_i}(\downarrow D_{j_i})+o_i\). The fields are \(s_i\in\{\pm\tfrac18..\pm\tfrac78\}\) (3 bits), \(o_i\) (3 bits), \(\tau_i\in D_4\) (3 bits), and \(j_i\in[0,2048)\) (11 bits), drawn from the shared expert of the same layer. The domain pool is not self-referential, so decoding is one shot and needs no iteration. The residual \(r=W-\hat R\) is Hadamard-rotated and coded with an EXL3-style trellis at 1.25 bpw. Encoding searches over \(j,\tau\) by FFT cross-correlation in the Fisher-whitened metric \(\|W-\hat R\|_{H}\). Total rate is 1.5625 bpw.

**Gain and budget.** VRAM is \(22.11\times1.5625/2.633=13.12\) GiB, which fits 16 GiB. Routed body bytes fall to 0.593×. Decode reads the domain tile from the shared expert, which is already streamed every token, so the read can be fused at near-zero bytes. `1x` upside on the `<=24 GiB` rig is up to about 1.5× routed bytes if the dequant is free. The same ratio applies on `sm_121`, which is bandwidth-bound.

**30-minute kill test.** Fit on 64 experts of one middle layer, unrotated. **PASS:** the collage explains at least 35% of block energy in the H-metric, and collage plus 1.25-bpw residual beats a 1.5625-bpw trellis alone by at least 0.5 dB SQNR. **KILL:** explained energy below 20%. My honest prior is a 70% chance of a kill.

### W11-Q02 · `PROTO-REPAIR`: hidden-state-indexed low-rank correction memory
**Hook.** Quantize the body to 1.75 bpw. In each layer, snap a 64-dimensional sketch of the residual stream to its nearest of 4096 prototypes and add that prototype's learned low-rank correction. This is a nonparametric error memory keyed by where the hidden state is, not by which token it is. Closest prior entries are TOKEN-BIAS-PLE (keyed by token id) and GATE-BILINEAR REPAIR (one shared lens).

**Math.** The sketch is \(z=\Pi h_\ell\), with \(\Pi\in\mathbb{R}^{64\times d}\) an SRHT. The nearest prototype is \(k^*=\arg\min_k\|z-\mu_{\ell,k}\|\), with \(\mu\) stored in FP8. The update is \(h_\ell\leftarrow h_\ell+U_\ell c_{\ell,k^*}\). \(U_\ell\in\mathbb{R}^{d\times64}\) is the top-64 Fisher-whitened PCA basis of \(h^{bf16}-h^{q}\). The correction is \(c_{\ell,k}=\mathbb{E}[U_\ell^\top(h^{bf16}-h^q)\mid k]\), shrunk by James-Stein toward 0 with weight \(n_k/(n_k+\lambda)\). Prototypes are fit by k-means on the quantized model's own on-policy reasoning traces.

**Gain and budget.** Storage is 1.0 MiB per layer × 48 = 48 MiB. Reads per token are 24 MiB if not L2-resident: about 13 µs on `sm_120` (0.4% of a token) and 88 µs on `sm_121` (0.6%). On `sm_120` with its 128 MB L2 the read is close to zero. Body size is 14.70 GiB at 1.75 bpw. `1x` upside is up to \(2.633/1.75=1.50\times\) routed bytes.

**30-minute kill test.** Use 200 held-out prompts × 512 tokens. **PASS:** top-1 agreement at least 98.15% and KL at most 0.0151, total size at most 15 GiB. **KILL:** the correction recovers less than 40% of the KL gap between the 1.75-bpw and 2.633-bpw models.

---

## 3. Failed-run zombie-synergy and zero-drift rescues

### W11-Z01 · `DECAY-PATH-EXEMPT`: rescuing `GDN_QUANT=mxfp8` (`328.21`, `17/20`) to `19/20`
**Hook.** The decay and write-gate projections set each GDN head's memory horizon. With \(p90(\alpha)\ge0.9991\), that horizon is about 1,100 tokens, so a tiny MXFP8 error in \(g_t\) stretches or shrinks it by several percent. That is a direct path to long-chain-of-thought drift. The fix keeps only `in_proj_a/b` in BF16 and refits `dt_bias` per head. Closest prior entries are LOOP-GAIN (which nulls DC error in q/k/v injection) and QUOTIENT-HESSIAN (which uses the L2-norm quotient). Neither touches the decay path.

**Math.** \(\alpha_t=\exp(g_t)\), \(g_t=-e^{A}\,\mathrm{softplus}(W_a x+b)\), and \(\tau=1/(1-\alpha)\). So \(\delta\tau/\tau\approx\alpha\,\delta g/(1-\alpha)\approx\tau\,\delta g\). At \(\tau=1100\), \(\delta g=10^{-4}\) gives an 11% horizon error. The fix keeps \(W_a\) and \(W_b\) in BF16 and fits \(b_h\) per head so that \(\mathbb{E}[\log\alpha_t]\) matches BF16 on calibration traces. q, k, v, and z stay in MXFP8.

**Gain and budget.** The cost is \(2\times48\times2048\times2\) B × 30 layers, about 11.5 MiB. That keeps 98.8% of the 0.92 GiB saving. Speed is unchanged: `1x` C1 stays at about 328 tok/s on the `<=24 GiB` rig, and the same applies to `sm_120` and `sm_121` FP8 paths.

**30-minute kill test.** Minute 1: check in source whether `in_proj_a/b` are quantized under `GDN_QUANT=mxfp8`. If they are already exempt, KILL. Next, measure the per-head horizon error \(|\tau_q/\tau_{bf16}-1|\). Then run A-B-B-A. **PASS:** median horizon error at least 3%, Hard-20 at least 19/20 on two loads, `c_256` at least 317 tok/s, VRAM delta at most +40 MiB. **KILL:** Hard-20 stays at 17/20.

### W11-Z02 · `DOWNPROJ-FEEDBACK`: rescuing `P1-B0 in_mxfp8_out_fp4` (`73.16`, `17/20`) to `19/20`
**Hook.** Round the FP4 output with error feedback shaped by the consumer's Gram matrix. Run it inside the NVFP4 16-element block, after an exact offline permutation that makes the Gram matrix banded. Error then lands where the downstream projection cannot see it. Closest prior entries are W10-NEON-07 (SwiGLU equilibration) and SINK-FOLD-FP4 (attention-sink folding). Neither feeds back rounding error.

**Math.** Step 0 is to confirm which tensor P1-B0 writes in FP4, \(h\in\mathbb{R}^I\), and to identify its consumer \(W_c\). Next, form \(G=W_c^\top W_c\) and apply a reverse Cuthill-McKee permutation \(P\) to \(|G|>\theta\). The permutation is folded exactly into the producer's rows and the consumer's columns. Then take the banded LDL with \(b=4\) taps. Rounding is \(\hat h_i=Q_{fp4}\!\big(h_i+\sum_{j=i-4}^{i-1}f_{ij}e_j\big)\) with \(e_j=\hat h_j-h_j\), and the taps stay inside each warp-local 16-element block.

**Gain and budget.** Taps are \(I\times4\) B per expert. Reads are \(8\times48\times2\) KiB = 768 KiB per token, about 0.3% of `sm_121` bytes per token. The FFMAs per element hide under memory stalls. The `1x` target on `sm_121` is at least 72.0 tok/s, at least 98.4% of `73.16`, and still above the certified `68.55`.

**30-minute kill test.** **PASS:** consumer-output MSE falls at least 30% versus plain RTN FP4, Hard-20 is at least 19/20 on two loads, `1x` C1 is at least 71.7, and C4 is at least 224. **KILL:** MSE reduction below 15%, because \(G\) is too diagonal for feedback to help, or `1x` below 70.

---

## 4. Decode speed moonshots (`1x` first)

### W11-D01 · `HARQ-CHASE`: hybrid-ARQ soft combining of rejected DFlash2 blocks
**Hook.** A rejected verify pass still computed exact target logits past the rejection point. Coding theory calls that incremental redundancy. Fuse those soft distributions, realigned by `W9-D01`'s single edit, into the next DFlash2 draft. Today, 35.1% of rejections are realignable with 2.70 mean continuation tokens, and the other 64.9% still carry weak priors. Closest prior entries are EDIT-REALIGN (which reuses tail tokens and discards soft information) and W9-D02 (which repairs verifier state).

**Math.** For the next block at positions \(j+1..j+\gamma\), \(q^*(v)\propto q_{new}(v)^{\lambda_1(d)}\,\tilde p_{old}(v)^{\lambda_2(d,r)}\). \(\tilde p_{old}\) is the stored top-64 target distribution, shifted by the edit offset \(\Delta\in\{-1,0,+1\}\). \(d\) is the distance from the edit and \(r\) flags whether the rejection was realignable. The \(\lambda\) values come from a logistic fit on logged blocks. Acceptance under standard rejection sampling stays exact, because only the draft changes.

**Gain and budget.** Each block stores 64 × 6 B × \(\gamma\) = 3 KiB. Elementwise fusion over top-64 adds zero DRAM bytes. If the measured \(\tau_0=3.5\) accepted tokens per verify rises to \(\tau_0+0.5\), the speedup is about 14%. That puts `1x` at about 328 on `sm_120` (256-token) and about 78 on `sm_121`. This is a stage toward Basalt's `606.8`, not a pass of it.

**30-minute kill test.** Run offline replay on 2,000 logged blocks first. **PASS (offline):** accepted tokens per verify rise at least 10%. **PASS (live A-B-B-A):** `1x` C1 at least 305 on `sm_120` (256-token) and at least 72.7 on `sm_121`, with zero flips. **KILL:** offline gain below 5%.

### W11-D02 · `NEELY-VQ`: Lyapunov drift-plus-penalty draft control for one stream and many
**Hook.** `GITTINS_ALPHA=0.065` won on the 3090 path at C3 and lost at `1x` on `sm_120`. A fixed price is wrong because the trade between bytes and acceptance differs by chip and by stream count. Virtual queues learn that price online. The same controller picks \(\gamma\) and tree width at `1x`, and decides which streams join each verify at C2 through C8. Closest prior entries are GITTINS-BLOCK and UNION-ELASTIC. Both are static or per-block and have no queues or fairness term.

**Math.** Each step chooses \(a_t=(\gamma_t,w_t,S_t)\) to minimize \(Q_B\,\widehat{\text{bytes}}(a)+\sum_s Z_s\,\mathbb{1}[s\notin S]-V\,\mathbb{E}[\text{acc}(a)]\). The byte queue updates as \(Q_B\leftarrow[Q_B+\text{bytes}-\bar B\,\text{acc}]^+\), and \(Z_s\) are age queues. \(\mathbb{E}[\text{acc}]\) comes from per-position Beta posteriors keyed by drafter-entropy bucket, and bytes come from an expert-union predictor. Neely's bound gives an \(O(1/V)\) optimality gap with \(O(V)\) queue backlog. Greedy output stays exact.

**Gain and budget.** The controller is a few kilobytes of state and adds zero DRAM. Design targets are +2 to +5% at `1x` on both chips (`sm_120` about 294 to 302 at 256-token, `sm_121` about 70 to 72) and +6 to +10% at C8 on `sm_120` (862 to about 920 to 950).

**30-minute kill test.** Run A-B-B-A on both chips. **PASS:** `1x` at least +2% on both chips, C8 at least 905, zero greedy flips. **KILL:** either chip's `1x` regresses by more than 0.5%.

---

## 5. Prefill speed moonshots

### W11-P01 · `JOULE-TILE`: autotune for tokens per joule under the 300 W cap (`sm_120`)
**Hook.** At a strict 300 W cap, prefill is power-bound. The fastest kernel at full power is not the fastest at 300 W. Autotune every prefill GEMM and attention configuration against NVML energy counters and objective tok/J, including tile shape, stage count, swizzle, and token-tile size. Closest prior entries are DARK-SILICON-TMA (SM capping), THERMO-DVFS-JOULE-PACE (power gating), and KNEE-PLL. This idea searches kernel configurations, not SM count.

**Math.** \(E_{tok}=\sum_k\big(e_{mac}F_k+e_{smem}B^{smem}_k+e_{L2}B^{L2}_k+e_{dram}B^{dram}_k+P_{st}t_k\big)\). When power-bound, throughput is \(P_{cap}/E_{tok}\). The search covers more than 200 configurations per kernel: tiles 128×128, 128×256, and 256×128; 2 to 4 stages; split-K; MoE token tile 64 to 256; and clock-lock offsets from −300 to 0 MHz. Energy is measured with `nvmlDeviceGetTotalEnergyConsumption` over 2 s windows, and outputs are required to be bit-identical.

**Gain and budget.** Bytes and VRAM are unchanged. Larger tiles cut SMEM re-reads, which is the dominant energy term per MMA. The design target is +12 to +25% PF32k on `sm_120`, from 13.4K to about 15.0K to 16.7K at no more than 300 W. That is a stage toward `22.1K` and stacks with any FP4 path. On `sm_121` the expected gain is smaller (+3 to +8%) because GB10 is less power-bound.

**30-minute kill test.** **PASS:** PF32k at least 14,700, peak power at most 300.00 W, outputs bit-identical. **KILL:** gain below 4%.

### W11-P02 · `GRACE-WY-OFFLOAD`: GDN chunk solves on the GB10's Arm cores over unified memory (`sm_121`)
**Hook.** The GDN chunk triangular solves are small and latency-bound on 48 SMs. GB10 has 20 Arm cores sharing coherent unified memory. A two-chunk pipeline lets the CPU invert the WY system of chunk \(c\) while the GPU runs MoE for chunk \(c-1\). Closest prior entries are NILPOTENT-WY (a tensor-core inverse), SCHUR-BLOCK-WY-FUSED, and DIAGONAL-WAVEFRONT. All of those stay on the GPU.

**Math.** Per head and chunk (\(C=64\)), the CPU builds \(A=\mathrm{tril}(\mathrm{diag}(\beta)KK^\top\odot\Gamma)\) and computes \(T=(I+A)^{-1}\) in FP32 by blocked forward substitution with SVE2 FMA. The cost is about 1.3 MFLOP per head per chunk. Over 16K tokens that is \(1.3\text{M}\times32\times256\times30\approx3.2\times10^{11}\) FLOP. Each layer gets an mbarrier-style flag in unified memory, and \(T\) stays in FP32, so \(p90(\alpha)\ge0.9991\) is untouched and there is no chunk bloat.

**Gain and budget.** CPU time is about 0.2 to 0.6 s per 16K at 30% of a roughly 1.5 TFLOP FP32 CPU. That hides under the 3.66 s GPU time. CPU traffic is about 7.5 GiB per 16K, or 27 ms at 273 GB/s of shared bandwidth. If the solve share \(s\) is 12%, PF16k rises about 13%, from 4,480 to about 5,070. That is a stage toward `6,839`.

**30-minute kill test.** Minute 1: measure the solve share \(s\) with nsys and KILL if it is below 5%. Then prototype one layer. **PASS:** PF16k at least 4,880 with max relative error at most \(10^{-6}\) against GPU \(T\), and Hard-20 unchanged. **KILL:** CPU memory contention cuts GPU bandwidth enough that the net gain is below 3%.

---

## 6. Extreme long context and lossless KV

### W11-L01 · `HALF-STEP-ANTITHETIC`: zero-byte antithetic quantization phases for FWHT-16 keys
**Hook.** Offset the sealkv3 quantization grid by \(j\Delta/K\) according to token-index parity mod \(K\). Neighboring keys are RoPE-smooth and nearly equal, so their rounding errors become anti-correlated. Attention spreads mass over neighbors, and the errors cancel in that aggregate. The phase comes from the token index, so it costs zero bytes. Closest prior entries are SORTED-ΣΔ-V (noise shaping on V by feedback) and ZAMIR-DITHER (subtractive dither for weights). This idea is a deterministic phase lattice on K, with no feedback.

**Math.** Uniform-quantizer error is a sawtooth \(e(y)\). With a half-step offset, \(\mathbb{E}[e(y)e(y+\Delta/2)]=\Delta^2/12-(\Delta/2)\mathbb{E}|y|=-\Delta^2/24\), a correlation of −0.5. More generally, \(\sum_{j=0}^{K-1}e(y+j\Delta/K)\) is a single sawtooth of amplitude \(\Delta/2\), not \(K\Delta/2\). So for \(K\) near-duplicate keys the summed error behaves like \(\log_2K\) extra bits. With \(K=4\) that is about 2 bits on clustered spans. For non-uniform sealkv3 levels, the offset applies to code-midpoint thresholds. The W9-Z01 lognormal debias is kept, because offset rounding preserves per-element variance.

**Gain and budget.** VRAM change is 0 B, which keeps the run inside the existing 22.78 GiB at C4@262K. Each element adds one integer add. Speed is unchanged at `1x` C1@262K = 223.69 on the `<=24 GiB` rig.

**30-minute kill test.** Minute 1: measure the lag-1 correlation \(\rho\) of adjacent keys in the FWHT domain and KILL if \(\rho<0.3\). **PASS:** attention-output MSE falls at least 25% on calibration, Hard-20 is at least 19/20 on two loads, Hard Math stays 12/12, and the 255K needle passes. **KILL:** MSE gain below 10%.

### W11-L02 · `CONFORMAL-FETCH`: distribution-free needle coverage for host-tier 8M KV
**Hook.** Keep only block sketches and the token tape in VRAM, and keep the 8M-token sealkv3 KV in host memory. For each query, fetch a variable-size block set whose size comes from a split-conformal quantile on indexer score gaps. That gives \(P(\text{needle}\in\text{fetched})\ge1-\delta\) without a fixed \(k\). Closest prior entries are CERT-PAGE (analytic mass bounds), UNION-STREAM-KV (union-driven streaming), and NEX-MONDRIAN-CRC (generic risk control). None of them sizes KV fetches by conformal calibration.

**Math.** The nonconformity score is \(\psi=(s_{max}-s_{b^*})/\hat\sigma_s\), computed per QSA layer on \(n\) synthetic needle queries. The threshold \(\hat q\) is the \(\lceil(n+1)(1-\delta)\rceil\)-th order statistic. Calibration uses Mondrian bins by context length and by single versus multi-hop queries. At runtime the system fetches \(\{b:(s_{max}-s_b)/\hat\sigma_s\le\hat q\}\) and prefetches from DFlash2 draft queries.

**Gain and budget.** GPU memory holds sketches of \(131\text{K}\times2\times12\times16\) B = 50 MiB plus a 32 MiB tape. Host memory holds \(8\text{M}\times12\times1024\times0.406\) B = 39 GiB, so the context fits a 24 GiB `sm_120`. For a 16 GiB card, weights must also be at or below about 1.75 bpw. With a mean set of 128 blocks, each token fetches about 41 MiB, or 0.8 ms over PCIe 5. That puts an 8M decode target at 50 to 150 tok/s on `sm_120`. On `sm_121` the fetch is a unified-memory read with no PCIe hop.

**30-minute kill test.** Run 100 needle queries at 1M and then at 8M with \(\delta=0.02\). **PASS:** needle hit rate at least 98%, mean fetched set at most 2× a fixed-\(k\) baseline at equal recall, and 8M decode at least 20 tok/s on `sm_120` within 24 GiB. **KILL:** coverage below 96% on held-out multi-hop needles.