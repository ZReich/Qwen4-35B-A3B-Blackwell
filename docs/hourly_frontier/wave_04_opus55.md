# Hourly Frontier Research Wave 4 (Moonshot Focus)

**Panel seat:** Opus 5.5 · **Wave:** 4 · **Ideas:** 14 · **Dedup check:** done by name and by mechanism against the 323-idea catalog. Each idea lists its nearest catalog neighbor and the difference.

**Geometry assumed for every byte count.** Rescale everything if the real Qwen4 config differs.

| Field | Assumed value |
|---|---|
| Layers | 48 (3:1 GDN:full → 36 GDN, 12 full-attention) |
| `d_model` | 2048 |
| Experts | 256 routed, top-8, `d_ff_e = 512`, about 3.1M params per expert |
| Full attention | 2 KV heads × 256 head_dim, so 1 KiB per token per layer in FP8 K+V |
| GDN | 16 QK heads × 128, 32 V heads × 128, FP32 state 2 MiB per layer |
| Active params | about 3B per token (1.2B routed expert + about 1.8B dense) |
| SM count | `sm_120` 188 SMs, `sm_121` 48 SMs |

---

## Scoreboard

| ID | Codename | Category | Expected headline | Union-safe | First kill gate |
|---|---|---|---|---|---|
| W4-U1 | VCG-UNION | Universal | maj@4 at ≤1.5× latency (vs +269%) | Yes, hard cap | latency >2.0× or gain <+1.5 pts |
| W4-U2 | CBF-LOGIT | Universal | +2–5 pts pass@1 code, KLD=0 on safe steps | B=1 | probe AUROC <0.70 |
| W4-U3 | EIG-ORACLE | Universal | best-of-8 selection with ≤3 model calls | Sequential, CPU-heavy | ≤ +1 pt over clustering |
| W4-U4 | SM-UNDO | Universal | 166× less rollback memory on hybrids | B=1 | guard fires >20% |
| W4-Q1 | ROUTER-ABSORB | Quant | 35B in about 7.5 GiB, −25% KLD at 1.4 bpw | Top-8 kept | KLD cut <10% |
| W4-Q2 | SHARED-ROWSPACE | Quant | effective 1.25 bpw at 2.5-bpw quality | Fewer bytes | ε_r(1024) >14% |
| W4-Z1 | RANK-9-POSTERIOR | Zero-drift | recover ≥40% of oracle-routing gap | +≤1 expert | flips <15% of KLD |
| W4-Z2 | LAZY-ORACLE | Zero-drift | BF16-exact output at about 1.6× native BF16 speed | Chunk sized by union | p <0.95 |
| W4-D1 | CHAN-TANS | Decode | −18% K bytes lossless, +6% weights | B=1 | saving <0.4 bit |
| W4-D2 | ΣΔ-V4 | Decode | −23% KV bytes, up to 1.3× at 512K+ | B=1 | error >1.2× FP8 |
| W4-P1 | H-STAGE-FP4 | Prefill | 1.6–2.0× MoE GEMM, about 35–43K tok/s | Layer-major | GEMM <40% of time |
| W4-P2 | SM-AUCTION PING-PONG | Prefill | 1.15–1.35×, bit-identical | Layer-major | <1.1× |
| W4-L1 | RESNORM-SIEVE | Long ctx | 8M certified-exact, 6.5 GiB VRAM index | B=1 | median |C|/N >10% |
| W4-L2 | CRT-FOLD-ROPE | Long ctx | KLD=0 in range, NIAH beyond T | B=1 | NIAH@4T ≤ YaRN |

---

## 1. Universal Wildcard Moonshots

### W4-U1 · VCG-UNION: the branches bid for experts under a hard union budget

**Hook.** Test-time compute on a 256-expert MoE fails because uncoupled branches route freely (79 unique experts per layer, +269.4%). VCG-UNION runs a sealed-bid auction at every layer. Branches bid their router mass for experts, a hard cap `K_U` limits the union, and each branch then routes only inside the winning set. The routing itself is renegotiated. Choosing which streams to keep (UNION-COVER, Expert-Union MTP) does not do that. Prior work treats routing as fixed per stream. Here the router becomes a shared, priced resource.

**Math.**
```
Per layer, branches b=1..B, router probs p_b = softmax(z_b) ∈ Δ^256.
Value of expert set S for branch b:
    v_b(S) = max_{T ⊆ S, |T| ≤ 8} Σ_{e∈T} p_{b,e}      (weighted matroid rank → monotone submodular)
Allocation:
    S* = argmax_{|S| ≤ K_U} W(S),   W(S) = Σ_b v_b(S)      (greedy, (1−1/e)-optimal, 256×K_U ops)
VCG externality ("payment") of branch b:
    π_b = max_{|S|≤K_U} Σ_{b'≠b} v_{b'}(S) − Σ_{b'≠b} v_{b'}(S*)
Routing inside S*:
    T_b = top-8 of p_b restricted to S*,  gates g_b = renormalize(p_b|T_b)
Captured-mass guard:
    m_b = v_b(S*) / v_b([256]);  if m_b < 0.85 the branch is "over budget" for this layer.
Branch governor (cumulative over tokens):
    kill the branch with max Σ_t π_b / Σ_t v_b once the ratio exceeds ρ_kill (=0.4),
    and refund its budget share to the survivors.
```
The perturbed routing also supplies diversity for free. Branches differ through auction losses, without temperature noise that compounds over long chains.

**Gain and cost.** Union is ≤ `K_U = 12` by construction, against 79 measured. MoE bytes are 1.5× single-stream, not about 9.9×. Dense weights are read once for B=4 as a GEMV batch. Expected step latency is 1.3–1.5× single-stream for 4 tokens. Auction compute is about 3K FLOPs per layer, negligible. VRAM adds 3 extra KV/GDN streams: about 6 MiB GDN state per stream plus KV. `sm_120`: about 25 ms extra per 1K tokens at B=4. `sm_121`: the cap matters more because it is bandwidth-bound, and the expected ratio stays about 1.5×. Consumer cards fit B=4 at 1.5 bpw (see Q1).

**30-min kill test.** Use Qwen4 (or Qwen3-30B-A3B as proxy) on MATH500, 100 random problems, 1024 max tokens. Arms: greedy B=1, uncoupled maj@4, VCG maj@4 with `K_U ∈ {10,12,16}`. Log unique experts per layer, step latency, m_b distribution, and accuracy.
- **PASS:** latency ≤1.6× B=1, maj@4 ≥ greedy +3 pts, and ≥90% of the uncoupled maj@4 gain retained.
- **KILL:** latency >2.0×, gain <+1.5 pts, or median m_b <0.80.

---

### W4-U2 · CBF-LOGIT: a control-barrier function that projects the logits only when the trajectory nears failure

**Hook.** A linear probe on the final hidden state can predict "this program will still parse and pass" or "this derivation is still consistent." CBF-LOGIT turns that probe into a discrete-time control-barrier constraint. It applies the minimum-KL logit tilt that keeps the barrier from decaying too fast. On safe steps the multiplier is exactly 0, so output is bit-identical to the base model. The catalog has forking (LYAPUNOV-FORK-STEER), grammar unions, and CDCL. None of those does a single-stream I-projection onto a barrier set.

**Math.**
```
Barrier:        h_t = wᵀ x_t + c      (probe on final-norm hidden; h ≥ 0 ⇔ "on track")
Next-step model: ĥ_t(y) = h_t + (U A x_t)_y,   U = W_unembed (V×d), A ∈ R^{d×r→} rank r=16
                 Precompute P = U·A' (V×16); per token: v = P·(A'' x_t) ∈ R^V   (one V×16 GEMV)
CBF condition:  E_{y~p}[ĥ_t(y)] ≥ (1−γ) h_t,   γ = 0.2
I-projection:   p* = argmin_p KL(p ‖ π)  s.t. Σ_y p_y ĥ_t(y) ≥ (1−γ) h_t
Closed form:    p*_y ∝ π_y · exp(λ v_y),  λ = 0 if the constraint holds at π,
                else the smallest λ>0 meeting it (bisection, 8 iters on the top-64 tokens).
Training:       regress h_{t+1} − h_t on v-features over teacher-forced rollouts (ridge, 5 min).
```

**Gain and cost.** Expected +2–5 pts pass@1 on code and +1–3 pts on competition math, if the probe AUROC is ≥0.75. Extra read is `P` at V×16 FP16, about 4.8 MB per token. That is 2.7 µs on `sm_120` and 18 µs on `sm_121`, under 0.5% of decode. It runs with B=1 and adds zero expert reads. VRAM is +5 MB.

**30-min kill test.** Offline and uncounted: 2K MBPP-train rollouts labeled pass/fail. Counted: train the probe and A (5 min), then run HumanEval+ (164 problems, greedy) and a MATH-100 control.
- **PASS:** HumanEval+ pass@1 ≥ +2.0 pts, λ>0 on ≤15% of tokens, MATH control within ±0.5 pt.
- **KILL:** probe AUROC <0.70, gain <+1.0 pt, or any control regression >0.5 pt.

---

### W4-U3 · EIG-ORACLE: Bayesian experimental design picks the one question that splits the candidate posterior

**Hook.** Agents already produce N candidate patches or programs. Fuzzed inputs run against all N on the CPU, which is free. That partitions the candidates by behavior. EIG-ORACLE sends the model only the single input whose answer maximizes expected information gain over which candidate is correct, then repeats. The model answers short oracle questions sequentially, under 64 tokens each. That is dense, B=1, and union-safe per Law 3, and it matches the CPU-side-verification pattern that worked for the CPU spec copy. Neighbors are Disagreement Probes, FREE-REFUTER, and Counterexample Splice. None of them optimizes the query by EIG over behavioral partitions.

**Math.**
```
Candidates i=1..N, prior π_i (uniform or by sequence log-prob).
Fuzz input u (CPU): run all candidates → output classes G_1..G_m, class mass w_j = Σ_{i∈G_j} π_i.
Model oracle answers "expected output for u" with accuracy ρ (calibrated on 50 known cases).
Channel: model says class j' with P(j'|true j) = ρ·1[j'=j] + (1−ρ)/m'.
EIG(u) = H(Σ_j w_j P(·|j)) − Σ_j w_j H(P(·|j))
Pick u* = argmax over ≤512 fuzzed inputs (CPU, ms). Query the model once. Bayes-update π.
Stop: max_i π_i ≥ 0.95, or 3 queries.
Candidate generation: sequential with a shared prompt prefix (dense-prefix reuse), never parallel.
```

**Gain and cost.** Selection costs O(log₂ N) oracle calls instead of N judge calls. Expected +4–8 pts over majority vote at N=8 on LiveCodeBench-style tasks. GPU cost is ≤3 × 64-token decodes per problem. CPU cost is ≤512 fuzz runs × N, at seconds per problem on 16+ cores. Runs on `sm_120`, `sm_121`, and consumer cards alike. On Spark the Grace cores do the execution while the GPU is idle.

**30-min kill test.** Use 8 pre-generated candidates per problem on 100 HumanEval+/LCB-easy problems. Arms: random pick, likelihood pick, output-clustering (CodeT-style), and EIG-ORACLE with ≤3 queries.
- **PASS:** EIG ≥ clustering +3 pts at ≤3 queries per problem, mean queries ≤2.2.
- **KILL:** EIG ≤ clustering +1 pt, or oracle accuracy ρ <0.6.

---

### W4-U4 · SM-UNDO: exact reversal of delta-rule state with Sherman–Morrison, not snapshots

**Hook.** Hybrid linear-attention models (Qwen-Next/Qwen4 GDN, Kimi-Linear, MiniMax lightning, Mamba-2) make speculative trees, beam, backtracking, and agent rollback expensive. Each branch point needs a full state snapshot, which is 72 MiB per token for our GDN stack. The gated delta rule is invertible in closed form. Storing `(k, v, α, β)` per token, already computed, lets you run the state backward exactly. A condition-number guard falls back to a sparse checkpoint only at tokens where information was truly erased. No snapshots, no recompute. Neighbors are REMAT-FAULT (recompute), PREFIX-RESUME-SPEC (resume), and LEAPFROG-RES (residual-stream integration). This idea is algebraic inversion of the recurrent state itself.

**Math.**
```
Forward (‖k_t‖ = 1, as in Qwen GDN):
    S_t = α_t S_{t−1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ
Inverse (Sherman–Morrison):
    (I − β k kᵀ)^{-1} = I + β/(1−β) · k kᵀ
    S_{t−1} = (1/α_t) (S_t − β_t v_t k_tᵀ) (I + β_t/(1−β_t) k_t k_tᵀ)
    cost: two rank-1 updates per head, O(d_v d_k)
Error amplification of one undo step along k_t: κ_t = 1/(α_t (1−β_t)).
Guard: undo depth d is exact if Π_{j=t−d+1..t} κ_j ≤ κ_max (=64, FP32 accumulate);
       otherwise store a checkpoint at the first token where the product exceeds κ_max
       (adaptive "irreversibility points" = tokens where the model forgot on purpose).
Pure-decay models (Mamba-2, lightning): S_{t−1} = (S_t − v_t k_tᵀ)/α_t, κ = 1/α.
```

**Gain and cost.** Per-token rollback payload is k (16×128) plus v (32×128) in BF16. That is 12 KiB per layer, 432 KiB per token across 36 GDN layers, against 72 MiB per snapshot, about 166× less. A depth-8 × width-4 speculative tree needs 14 MiB instead of 2.3 GiB. This unlocks deep trees, CDCL-style backtracking, and LAZY-ORACLE (Z2) rollback on all three hardware classes. Compute is about 2× the forward rank-1 cost per undone token, which is negligible.

**30-min kill test.** PyTorch FP32 on real Qwen4 GDN streams: 20 prompts × 2K tokens. Undo depth d ∈ {1,4,8,16,32} at random positions, compared with ground-truth snapshots. Then speculative decoding with undo against speculative decoding with snapshots, 2K tokens × 20 prompts.
- **PASS:** relative Frobenius error ≤1e-4 at d=8 for ≥99% of positions, guard fires on ≤5% of tokens, greedy tokens 100% identical, KLD ≤1e-6.
- **KILL:** guard fires on >20% of tokens (β too close to 1), or any token mismatch.

---

## 2. Ultra-Small Quant Sizing

### W4-Q1 · ROUTER-ABSORB: let the router route around quantization damage

**Hook.** At 1.3–1.5 bpw experts are damaged unevenly. Some survive and some are shredded. The router is tiny (256×2048 per layer, 25M params total) and kept in FP16, yet it still routes as if the experts were intact. ROUTER-ABSORB fits two things against the BF16 teacher. First, a closed-form per-expert output gain fixes the norm shrinkage of low-bit experts. Second, a KL-distilled router delta moves mass toward experts that survived. Bit allocation is then water-filled by router frequency, because the router will absorb damage in cold experts. Neighbors are MEAN-FIELD-BIAS and GATE-WATERFILL-0. The new part is router learning against the specific quantized expert set.

**Math.**
```
Stage A (closed form, per expert e, calibration tokens X_e routed to e):
    s_e = ⟨E_e(X_e), Ê_e(X_e)⟩ / ‖Ê_e(X_e)‖²          (fold s_e into the down-proj scale)
Stage B (bits): b_e ∝ ½ log2(f_e · D_e / θ),  clipped to [1.0, 2.5] bpw,
    f_e = routing frequency, D_e = output-error sensitivity; θ solves Σ_e b_e N_e = budget.
Stage C (router refit, only W_r^l trainable, all else frozen quantized):
    min_{ΔW_r} E_x KL(p_BF16(·|x) ‖ p_quant(·|x; W_r + ΔW_r)) + μ Σ_l ‖ΔW_r^l‖²
    top-k made differentiable with straight-through on the selected gates.
```

**Gain and cost.** Target size: experts at about 1.35 bpw average (32B params → 5.4 GiB), dense at 4 bpw (1.8B → 0.9 GiB), embeddings and head at 4 bpw (about 0.6 GiB). Total about 6.9–7.5 GiB, which fits 12 GiB cards with 32K context. Expected KLD −25–40% against the same bits without refit. Decode bytes are about 1.1 GB per token, so the bandwidth ceiling is about 900 tok/s on a 4090. Top-8 is kept, so union is unchanged. Refit costs a one-time backward pass on 2M tokens: about 1.5 h on `sm_120` and about 6 h on `sm_121`.

**30-min kill test.** Start from a uniform 1.4-bpw EXL3 model (quantization time excluded). Stage A takes 2 min, Stage C runs 200K tokens in about 20 min on `sm_120`. Evaluate KLD on 100 × 2K-token mixed code/math/text and MATH-100 accuracy.
- **PASS:** KLD −25% and MATH-100 ≥ +4 pts against unrefit.
- **KILL:** KLD reduction <10%, or the refit router raises the unique-expert entropy collapse metric (top-16 experts take >50% of mass).

---

### W4-Q2 · SHARED-ROWSPACE: all 256 experts share one input basis and one output basis per layer

**Hook.** Every expert reads the same residual stream and writes back into it. The input side (`d_model`) is a common coordinate system across experts, so there is no permutation-alignment problem. That is the problem that sank Re-Basin. Factor every gate/up matrix as `A_e·B` with a shared `B`, and every down matrix as `C·D_e` with a shared `C`. Then `Bx` and `C·(Σ g D h)` are computed once per token, not once per expert. Rate-distortion supports this: rank-0.5d plus 2.5-bpw QTIP beats direct 1.25-bpw QTIP whenever the weighted rank error is under about 14%. Neighbor is SUBBAND-KLT-QTIP, a per-matrix KLT. The difference is the cross-expert shared basis with amortized compute and bytes.

**Math.**
```
Input side, per layer, Σ_e = X_e X_eᵀ (tokens routed to e):
    min_{B∈R^{r×d}, A_e} Σ_e ‖(W_e − A_e B) Σ_e^{1/2}‖_F²,   W_e = [W_gate,e; W_up,e]
    A_e = W_e Σ_e Bᵀ (B Σ_e Bᵀ)^{-1};  B ← top-r eigvecs of Σ_e Σ_e W_eᵀ W_e Σ_e  (alternate 3×)
Output side, H_e = expert intermediate activations:
    min_{C∈R^{d×r}, D_e} Σ_e ‖(W_down,e − C D_e) H_e‖_F²
Runtime:  x' = B x (once) → h_e = SwiGLU(A_e x') → z = Σ_k g_k D_{e_k} h_k (r-dim) → y = C z (once)
Decision rule (Gaussian D(R) = 2^{-2R}):
    SRT wins over direct QTIP at the same bytes iff ε_r + 2^{-2·2.5} < 2^{-2·1.25}, i.e. ε_r < 14.6%.
```

**Gain and cost.** With r=1024: experts shrink from 38.6B to 19.3B params. At 2.5 bpw that is 6.0 GiB, an effective 1.25 bpw against the original. Shared B and C are 200M params at 4 bpw, 100 MiB. Decode reads 16.7M params per layer instead of 25M, so −33% bytes at equal bpw. Union is unchanged. `sm_120`/`sm_121`: B and C GEMVs are tensor-core friendly. Prefill amortizes better because `Bx` serves all experts. Consumer: about 7 GiB total.

**30-min kill test.** (1) Compute weighted ε_r for r ∈ {512, 768, 1024, 1536} on layers {4, 24, 44} with 64K calibration tokens (5 min). (2) If ε_r(1024) <10%, factor all layers (about 10 min, rank-only, no quant) and measure KLD.
- **PASS:** rank-only KLD(r=1024) ≤0.5× KLD of a 1.5-bpw QTIP baseline.
- **KILL:** median ε_r(1024) >14%.

---

## 3. Zero-Drift / Anti-Intelligence-Loss

### W4-Z1 · RANK-9-POSTERIOR: Bayes-optimal routing when quantization noise blurs the top-8 boundary

**Hook.** Quantization noise in the hidden state flips experts at the rank-8/rank-9 boundary. A flip is a full expert swap, a large discrete error. When the boundary gap is within the noise, the Bayes-optimal estimator under squared error blends experts 8 and 9 by posterior inclusion probability. A hard choice is suboptimal there. Cost is +1 expert on a few percent of layer-tokens. Neighbor is MARGIN-ABORT, which aborts. This idea instead estimates the teacher's routing under a calibrated noise model.

**Math.**
```
x̂ = x + δ,  δ ~ N(0, Σ_δ^l)   (Σ_δ from calibration: E[(x̂−x)(x̂−x)ᵀ])
Router logit noise:  Σ_z = W_r Σ_δ W_rᵀ;  gap noise σ_g² = Var(z_(8) − z_(9)) = u ᵀ Σ_z u
Observed gap  ĝ = ẑ_(8) − ẑ_(9).
Posterior P(e_(8) ∈ T_teacher) ≈ Φ(ĝ / σ_g),  P(e_(9) ∈ T_teacher) ≈ 1 − Φ(ĝ / σ_g)
If ĝ < c·σ_g (c = 2):  y = Σ_{k≤7} g_k E_k(x̂) + Φ(ĝ/σ_g) g_8 E_8(x̂) + (1−Φ(ĝ/σ_g)) g_9' E_9(x̂)
                       g_9' = softmax-gate of expert 9 under the 8-set normalization
Else: standard top-8.
```

**Gain and cost.** Expected trigger rate is 5–15% of layer-tokens, adding 0.6–1.9% expert bytes, with union ≤+1 at B=1. Expected KLD_net −15–30% at 2–3 bpw, with fewer late flips that compound into an n_10 error. `sm_120`/`sm_121`: one extra expert GEMV on the triggered fraction. Zero VRAM beyond one d×d covariance per layer (8 MiB per layer in FP16; store a rank-64 factor for 0.25 MiB).

**30-min kill test.** On 200K tokens of math/code at EXL3 2.5 and 3.0 bpw: (a) the flip rate against BF16; (b) an oracle-routing arm, where the quantized model uses teacher top-8 indices, giving KLD_oracle; (c) RANK-9-POSTERIOR.
- **KILL immediately** if KLD_oracle/KLD_quant >0.85, meaning flips cause under 15% of the loss.
- **PASS:** RANK-9 recovers ≥40% of `KLD_quant − KLD_oracle` at ≤ +3% bytes.

---

### W4-Z2 · LAZY-ORACLE: BF16-exact output using the production quant as its own draft, verified in union-sized chunks

**Hook.** `n_10 → 0` means the output has to equal BF16, not approximate it. The production EXL3 model drafts L tokens and the BF16 weights verify them in one batched pass. Each verify step's MoE cost follows Law 3: union grows with L. The chunk length is chosen online by an explicit cost model that includes expert union. GDN rollback uses SM-UNDO (U4), so a rejected chunk costs no snapshot memory. Nearest prior art is quantized self-speculation. The difference here is union-aware chunk sizing plus snapshot-free hybrid rollback, which makes it practical on a 256-expert hybrid.

**Math.**
```
Per-token greedy acceptance p (measured online, EWMA).
Expected accepted per cycle:   A(L) = (1 − p^{L+1}) / (1 − p)
Verify bytes:                  V(L) = B_dense,bf16 + B_exp,bf16 · U(L)/256
                               U(L) = measured union for L tokens (≈ 256[1 − (1 − 8/256)^L] upper bound)
Bytes per accepted token:      J(L) = (L · B_draft + V(L)) / A(L);   L* = argmin_L J(L), L ∈ [4, 64]
Sampling mode: standard rejection sampling, so the output distribution exactly equals BF16.
Rollback: KV truncate + SM-UNDO on GDN to the first mismatch.
```
Worked example (p=0.985, L=24): A=21.0, U≈136 experts (53%), V≈40 GB, draft 1.5 GB per token. J ≈ (36+40)/21 = 3.6 GB per token, against 6 GB per token for native BF16 decode.

**Gain and cost.** BF16-exact output at about 1.66× native BF16 decode speed. `sm_120`: BF16 70 GB + 4-bpw draft 18 GB + KV is about 92 GiB. That is tight but fits in 96 GiB. Use the FP8 oracle (35 GB) only when an FP8 reference is accepted. `sm_121`: 88 GB of 128 GiB, ceiling about 76 tok/s against 45 for native BF16. Consumer cards cannot hold the oracle, so it is not applicable there. Offline final-answer audit via PCIe layer streaming is the fallback.

**30-min kill test.** 50 MATH/LCB prompts × 1K tokens, greedy.
- **PASS:** 100% token-identical to BF16 greedy, and ≥1.4× native BF16 tok/s on `sm_120`.
- **KILL:** measured p <0.95, which drives L* below 8 and the gain under 1.2×.

---

## 4. Decode Speed

### W4-D1 · CHAN-TANS: context-modeled lossless tANS, channel-conditioned for KV and group-conditioned for weights

**Hook.** WARP-TANS-EXP uses one static table per tensor. FP8 keys have strong, stable per-channel magnitude structure (RoPE pairs, outlier channels), so exponent entropy conditioned on (layer, head, channel) is far below the marginal. CHAN-TANS selects a tANS table by channel for KV and by a 3-bit group anchor for weights. The decoder loop stays branch-free: same state machine, table base chosen per lane. It is lossless, KLD = 0. Neighbor is WARP-TANS-EXP itself. The difference is the conditioning context, and the KV target that grows with context length.

**Math.**
```
KV (E4M3, per 64-token page):
    table id = (layer, head, channel mod 16 bucket by measured exponent histogram), 16 tables/head
    rate = 1 + 3 + H(E | channel-bucket)  bits      (sign + mantissa raw, exponent tANS)
Weights (BF16/FP8 dense paths):
    anchor a_g = clamp(maxexp_g − e0, 0..7)  (3 bits / 64 weights = 0.047 bpw side info)
    rate = 1 + m + H(E | a_g) + 0.047
Streaming append: new tokens stay raw in a 64-token tail buffer, then encode once per page.
SMEM: 16 tables × 256 B = 4 KiB per CTA (≤ 99 KiB/CTA limit on sm_120/sm_121).
```

**Gain and cost.** Targets: K at about 6.6 bpw instead of 8 (−18% K bytes), FP8 weights at about 6.5 bpw instead of 6.889 (+6% effective BW), BF16 at about 10.6 instead of 11.02 (+4%). Decode at 128K context: KV is 1.5 GB per token, so total bytes go from 2.6 to about 2.33 GB, +11% tok/s. At 1M on `sm_121`: from about 23 to about 27 tok/s. Encode costs one pass per 64 tokens, which is negligible.

**30-min kill test.** (1) Dump FP8 KV from 10 × 32K-token reasoning runs. Measure H(E), H(E|channel-bucket), and H(E|anchor) offline (5 min). (2) If the gate passes, build the decode kernel and time effective KV-read throughput at 128K, B=1.
- **PASS:** K saving ≥0.8 bit per value net of tables, kernel effective throughput ≥1.15× raw, bit-exact outputs.
- **KILL:** saving <0.4 bit, or kernel speedup <1.05×.

---

### W4-D2 · ΣΔ-V4: sigma-delta noise-shaped 4-bit value cache

**Hook.** Attention output is `Σ a_t v_t`, a weighted sum over tokens. First-order sigma-delta quantization along the token axis puts V-quantization error into the token-to-token difference. Smooth attention weights cancel that difference. The output error becomes proportional to `|a_{t+1} − a_t|`, not `a_t`. That makes 4-bit V behave like FP8 on diffuse heads. Retrieval-style heads, flagged offline, stay FP8. No catalog entry noise-shapes the KV cache. ANCHOR2 and SLP-KV change representation, not error spectrum.

**Math.**
```
Per channel c, token stream t (causal, works for decode append and prefill scan):
    u_t = v_t + e_{t−1};   q_t = Q_4(u_t; s_c,page);   e_t = u_t − q_t      (|e_t| ≤ Δ/2 without overload)
Reconstruction error:  q_t − v_t = e_{t−1} − e_t          (NTF = 1 − z^{-1})
Output error:          Σ_t a_t (q_t − v_t) = Σ_t e_t (a_{t+1} − a_t)
Head classifier (offline): diffuse if E[max_t a_t] < 0.2 → ΣΔ-4bit, else FP8.
Overload guard: if |u_t| exceeds the 4-bit range, reset e_t = 0 and store an FP8 exception (sparse list).
```

**Gain and cost.** K at FP8 (8b) plus V at 4.25b (4-bit + page scale) is 12.25 bits instead of 16, −23% KV bytes. Combined with D1 keys, 6.6 + 4.25 = 10.85 bits, −32%. Decode speed: +15% at 128K and up to 1.3× at 512K+ where KV dominates. VRAM: 1M-token context KV goes from 12 GiB to about 8.2–9.2 GiB. The quantizer is fused into the KV-write epilogue with one FP32 carry per channel per head (2 KiB per layer). Dequant uses the same path as plain FP4.

**30-min kill test.** Dump V and attention probabilities from 20 × 32K-token traces. Offline, compute relative attention-output error per head for FP8, plain 4-bit, and ΣΔ-4bit. Then end-to-end KLD with ΣΔ applied to diffuse heads only.
- **PASS:** ΣΔ error ≤1.2× FP8 error on ≥80% of heads, end-to-end KLD ≤2× FP8-KV KLD and ≤0.3× plain-4-bit KLD.
- **KILL:** fewer than 60% of heads qualify, or end-to-end KLD >2× FP8.

---

## 5. Prefill Speed

### W4-P1 · H-STAGE-FP4: transcode QTIP to NVFP4 in the Hadamard domain, then run W4A4 block-scaled MMA

**Hook.** After Layer-Major Prefill (26.5× fewer MoE reads), prefill is compute-bound on the expert GEMMs. FP4 block-scaled MMA (`kind::mxf4nvf4`) runs at about 2× FP8 and 4× BF16 on both `sm_120` and `sm_121`. Plain W4A4 hurts because of outliers. EXL3 weights already live in a random-Hadamard incoherent domain, and activations rotated by the same `H_R` are Gaussianized too. That is exactly where per-16 block FP4 is near-optimal. So stage each layer's experts once as NVFP4 directly from the trellis, with no inverse Hadamard, rotate activations with one fast WHT, and keep decode on the unchanged QTIP path. Neighbors are RESIDUAL-NVFP4-2X and FP4-SWEEP. The difference is transcoding in the incoherence domain with Hadamard-rotated activations, used for prefill only.

**Math.**
```
Stored:   W̃ = H_L W H_R  (QTIP trellis codes)
Prefill:  for layer l: decode W̃ for all active experts → NVFP4 (E2M1 + E4M3 scale per 16 along K)
          into a 2-layer ring buffer (≈ 450 MiB/layer at 4.5 bits).
          x̃ = H_R x  (FWHT, O(d log d)) → NVFP4 activations (per-16 scale)
          ỹ = W̃_fp4 · x̃_fp4  (block-scaled MMA) → y = H_Lᵀ ỹ
Per-layer precision switch: FP8 staging for the 4 most sensitive layers (by prefill-KLD probe).
Amdahl: speedup = 1 / ((1 − f) + f / s_mma),  f = expert-GEMM share, s_mma ∈ [2, 4].
```

**Gain and cost.** With f = 0.6 and s = 2–4: 1.43–1.82× overall, and up to 2.0× if the current kernel is BF16-MMA-bound with f ≥0.65. That projects 31–43K tok/s on `sm_120`. Staging write plus read is about 43 GB per full pass: 24 ms on `sm_120`, 0.16 s on `sm_121`. Amortize with ≥32K-token chunks on `sm_120` and ≥64K on `sm_121`. VRAM +0.9 GiB for the ring. `sm_121` target: about 12–15K tok/s, since FP4 is the only way Spark reaches its compute roof.

**30-min kill test.** (1) Profile current Layer-Major prefill on a 32K prompt and break down expert GEMM, dequant, attention, and GDN. (2) Run H-STAGE on the same prompt, then decode 64 tokens on the normal path.
- **KILL immediately** if expert GEMM plus dequant is under 40% of prefill time.
- **PASS:** ≥1.5× prefill tok/s, KLD of the first 64 decode distributions ≤2e-3 against current prefill, NIAH-32K 20/20 unchanged.
- **KILL:** speedup <1.3× or KLD >5e-3.

---

### W4-P2 · SM-AUCTION PING-PONG: green-context SM partition between two token halves, priced by measured throughput

**Hook.** Within a layer, attention and GDN work (SFU, latency-bound scans, small matmuls) and MoE GEMMs (tensor-core saturating) use different units with poor overlap. Split each layer-major chunk into halves A and B, then pipeline: `Attn_l(B) ‖ MoE_l(A)`. Run each stream in a green context and auction the SMs between them. The partition minimizes the makespan using throughput curves measured online. Kernels are unchanged, so outputs are bit-identical. The catalog has persistent megakernels and DARK-SILICON-TMA, which fuse or prefetch. Neither partitions SMs as a market between heterogeneous phases.

**Math.**
```
Schedule per layer l:  [Attn_l(A)] → [Attn_l(B) ‖ MoE_l(A)] → [MoE_l(B) ‖ Attn_{l+1}(A)] → …
SM split s (green contexts): minimize T(s) = max(T_attn(s), T_moe(N_SM − s))
T_attn, T_moe convex-decreasing (measured per prompt-length bucket) → ternary search, cached.
Expert-read penalty: each half reads the expert union separately:
    extra bytes/layer ≈ 0.3 GB → 0.17 ms (sm_120), 1.1 ms (sm_121)
    vs ~3.3 ms (sm_120) / ~17 ms (sm_121) compute per layer per 16K-token half → <7% penalty.
Determinism: batch-invariant kernels with fixed tiling → bit-identical to serial.
```

**Gain and cost.** Expected 1.15–1.35× if attention plus GDN is ≥20% of prefill time with tensor-core utilization ≤70% in those phases. Compounded with P1 that is about 1.8 × 1.25 ≈ 2.25×, projecting about 49K tok/s on `sm_120` and about 15–19K tok/s on `sm_121`. No VRAM beyond a second activation buffer for 16K tokens (about 64 MiB).

**30-min kill test.** Profile per-phase tensor-core utilization on a 32K prompt. Implement two streams with green-context partitions and sweep s over 8 values.
- **KILL immediately** if attention plus GDN is under 20% of time or its tensor-core utilization is over 70%.
- **PASS:** ≥1.2× tok/s, bit-identical logits.
- **KILL:** <1.1×.

---

## 6. Extreme Long Context

### W4-L1 · RESNORM-SIEVE: certified-exact attention over 8M tokens from a 2-bit sketch plus one residual-norm byte per key

**Hook.** Exact attention at 8M tokens means reading 48 GB of keys per decode token across the 12 full layers, which is impossible. RESNORM-SIEVE keeps only a 2-bit Hadamard-domain sketch of each key plus `‖k − k̂‖` in VRAM. Cauchy–Schwarz gives rigorous per-token score intervals. Exact FP8 K/V is fetched from host or unified memory only for tokens that can matter, and a running tail-mass certificate proves the skipped softmax mass is ≤ε. Neighbors are CERT-PAGE and Answer-Mass Certificate, which work at page level. The difference is per-token interval arithmetic from a stored residual norm, with a two-level block-then-token sieve.

**Math.**
```
Per key (post-RoPE, per KV head, per full layer):
    k̃ = H k;  k̂ = Q_2(k̃) (64 B for 256 dims);  r = ‖k̃ − k̂‖ (FP8, 1 B)
Block level (64 tokens): centroid c_B, radius ρ_B = max_i ‖k̂_i − c_B‖ + max_i r_i
    s_B^hi = q̃·c_B + ‖q̃‖ ρ_B
Token level:  s_i^lo = q̃·k̂_i − ‖q̃‖ r_i,   s_i^hi = q̃·k̂_i + ‖q̃‖ r_i
Sieve: sort surviving tokens by s^hi descending; fetch exact (k_i, v_i) in that order, accumulating
    Z_C = Σ_{i∈C} exp(s_i − m) (exact),  U = Σ_{i∉C} exp(s_i^hi − m)  (bound)
Stop when U / Z_C ≤ ε  ⇒  ‖o − ô‖ ≤ 2ε · max_i ‖v_i‖   (certificate; ε = 1e-3 ≈ below FP8 noise)
Optional V storage: ΣΔ-V4 (W4-D2) on the host tier.
```

**Gain and cost.** VRAM index for 8M tokens: (64+1) B × 24 head-layers is about 1.56 KiB per token, 12.5 GiB. A 1-bit sketch costs 0.8 KiB per token, 6.5 GiB, with looser bounds. Exact KV, 96 GB, lives in host DDR5 (`sm_120` box) or Spark unified memory: 96 + 6.5 + 18 GB model ≈ 120 GiB of 128. Per token: the block scan is about 1/64 of the index, and the token scan covers survivors (target ≤3%), about 0.5 GB. The fetch of about 2K tokens × 24 × 512 B is 25 MB, 0.5 ms over PCIe 5.0. Ceiling about 50–150 tok/s at 8M on `sm_120`+host and 20–40 tok/s on `sm_121`. Consumer 24 GiB: 1M context with a 0.8 GiB index plus 12 GiB in host RAM.

**30-min kill test.** Prefill a 256K-token prompt with 20 inserted needles (about 12 s at 21.7K tok/s). Dump queries and keys for 512 decode steps. Offline, measure |C|/N needed for ε=1e-3 with 1-bit and 2-bit sketches, then run the certified decode on the 20 NIAH questions.
- **PASS:** median |C|/N ≤2%, p99 ≤10% (2-bit), 20/20 needles, logits within certificate bound of full attention.
- **KILL:** median |C|/N >10%, meaning the bounds are too loose to save bandwidth.

---

### W4-L2 · CRT-FOLD-ROPE: Chinese-Remainder folding of out-of-range distances, exact in range

**Hook.** Beyond the trained context T, RoPE's low-frequency dims reach phases the model never saw. YaRN and NTK fix this by compressing frequencies, which changes in-range behavior and blurs local resolution. CRT-FOLD-ROPE leaves every phase for Δ ≤ T bit-identical, so in-range KLD = 0 by construction. For Δ > T, each low-frequency dim folds the distance back into its trained arc modulo a distinct prime. The residue tuple identifies Δ uniquely up to the product of the primes (CRT), far beyond 8M, while every individual phase stays in distribution. It works because the RESNORM-SIEVE candidate set is small: far tokens are stored un-rotated and rotated per (query, key) pair at decode. Bonus: computing angles from `Δ mod m_j` removes FP32 angle-precision loss at 8M positions. NYQUIST-ROPE-DEMOD demodulates for retrieval bounds. This remaps the positional function itself.

**Math.**
```
RoPE dims j with θ_j = b^{-2j/d_h}; low-frequency set L = {j : 2π/θ_j > T}.
Choose distinct primes m_j ∈ [T/2, T] for j ∈ L (e.g. T=1M: 524287, 786433, 917503, … ; Π m_j ≫ 8M).
Relative phase for pair (q at p_q, k at p_k), Δ = p_q − p_k:
    φ_j(Δ) = θ_j Δ                                  if Δ ≤ T or j ∉ L
    φ_j(Δ) = θ_j (T − m_j + ((Δ − T) mod m_j))      if Δ > T and j ∈ L   (stays inside [0, θ_j T])
Uniqueness: (Δ mod m_j)_{j∈L} determines Δ uniquely for Δ < Π m_j (CRT).
Entropy correction for N ≫ T: scale q by (1 + 0.1 ln(N/T)) on far-field scores only.
Storage: far-field keys kept un-rotated (in RESNORM-SIEVE's host tier); near field (≤ T) uses normal cached RoPE.
```

**Gain and cost.** Zero training, zero extra parameters. Compute is one 256-dim rotation per fetched far candidate (≤2K per step), negligible. In-range behavior is provably unchanged. If it works, Qwen4 (and any RoPE model) reaches 4–8× its trained context with exact local resolution. It runs identically on `sm_120`, `sm_121`, and consumer cards, since it only changes the far-field path.

**30-min kill test.** Sanity first: in-range KLD on 50 × T-length prompts must be exactly 0. Then NIAH with 10 needles at 2T and 4T against YaRN and NTK baselines, using RESNORM-SIEVE decode.
- **PASS:** NIAH ≥90% at 4T where YaRN scores ≤70%, and in-range KLD = 0.
- **KILL:** NIAH at 4T ≤ the YaRN score, or below 50% at 2T.

---

## First-Hour Run Order (cheapest decisive kills first)

1. **W4-Z1** oracle-routing ablation: one number decides whether router flips matter at all.
2. **W4-Q2** ε_r measurement on 3 layers: one eigendecomposition per layer decides sub-1.5 bpw.
3. **W4-D1** KV exponent entropy, offline on dumped KV.
4. **W4-D2** per-head ΣΔ error, offline on the same dump.
5. **W4-P1 / W4-P2** shared prefill profile: one trace gates both.
6. **W4-U4** undo-error sweep: it gates W4-Z2's rollback path.
7. **W4-L1** |C|/N measurement on the 256K dump: it gates W4-L2's far-field path.
8. **W4-U1 / W4-U2 / W4-U3 / W4-Q1 / W4-Z2**: full-eval runs, scheduled after the gates above.

Artifacts go to `./bench/w4/<ID>/`, with `result.json` holding the pass or kill verdict and its denominators.