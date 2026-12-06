# Qwen4-35B-A3B Blackwell Quantization, Sensitivity & Anti-Drift Report (MQ1)

## Plain-English Executive Summary

We profiled all 40 layers of `Qwen/Qwen4-35B-A3B-FP8` (`30` GDN linear-attention + `10` QSA sparse-attention layers, `256` routed experts/layer, `d_ff=512`, top-8 routing, host-streamed `19.07 GiB` `f8_e4m3` PLE table), designed sensitivity-calibrated `<= 24.0 GiB` VRAM plans (`v1` `2.6333 bpw` MoE, `v2` `2.2833 bpw` MoE), converted and verified **`Qwen4-35B-A3B-EXL3-3090-v1`** (`40L x 256E`, `mcg` `0xCBAC1FED`, strict `shared_gu_in`, `10.036 GiB` MoE on disk, `16.14 GiB` live `TensorFold` VRAM with `F32` GDN state / `15.45 GiB` shortlist), and evaluated hardware noise floor (`eta_0`), anti-drift gates, UFR quant mechanisms, and `ASTRA`/`NEON`/`OPUS`/Frontier Batch 1 kill-tests.

Key takeaways:
1. **Exceeds <= 24 GiB Quality Baselines at 14.88–16.86 GiB VRAM:** `Qwen4-35B-A3B-EXL3-3090-v1` (BF16 dense) achieves **`KL = 0.015135`** (**`KLD_net = 0.013751`** above our `eta_0 = 0.001384` hardware noise floor), **`Same-Top-Token = 98.12%`**, **`PPL = 1.31736`** (oracle `1.33044`), net-positive flips **`2 worse / 4 better`** (`-2/+4`), `QSA 512-block Jaccard = 0.9394`, and `SelfQuant L = 0.065323`. With `EXP-054` Dense-FP8 + FP8 `lm_head` (`14.88 GiB` P1 budget), it holds `KL = 0.017649` (`KLD_net = 0.016265`), **`98.12%`** Same-Top-Token, and **`2 / 4`** flips.
2. **Asymmetric `down >= gate` & Layer-Specific Sensitivity:** Across every layer `L0..L39`, `down_proj` quantization error is **2.2x–3.1x larger** than `gate_proj` (`0.043–0.045` vs `0.014–0.020`), so stepping `down` `2b -> 3b` eliminates ~40% of layer proxy error for only `+0.333 bpw`. Mid/early layers `{L08, L10, L14, L28, L30}` + QSA + boundary `{L00, L39}` show the highest proxy & E2E held-out KL sensitivity, whereas `{L17, L22, L23, L26, L36–L39}` show the lowest proxy error.
3. **GDN State & Control Tensors (`C11` + `PR #33685`):** On real `L0` GDN trajectories, `INT8` GDN state diverges **`21.68x`** from `512` to `32,768` tokens (`0.1152 -> 2.4975` rel-err) and `BF16` diverges **`17.40x`** (`0.0258 -> 0.4484`). Keeping GDN state in **`F32` (~60 MiB)** and keeping `hc_*`, `in_proj_a/b`, `conv1d`, `self_attn.indexer.*`, `mlp.gate`, and `shared_expert_gate` in `BF16` preserves stability. Meanwhile `NEON-22` **`BFP15-64B`** (`30.0 MiB/seq`) achieves **`0.0269`** `32k` rel-error (**`16.6x` cleaner than `BF16`**, **`93x` cleaner than `INT8`**).
4. **Top Zero-Runtime-Cost Wins for `MQ3` Refined Re-Quantization:**
   - **`EXP-191` (Impedance-Permuted 256D `mcg` QTIP):** **`-56.12%` H-MSE** vs standard 256D `mcg` QTIP on `L0` `2b` `down_proj` (`0.087468 -> 0.03838`).
   - **`OPUS-02 SPONGE` (Shared-Expert Error Absorption):** **`56.27%`** (`rho_l = 0.5627`) of `L20` routed quantization residual is absorbable by `shared_expert` at **`0 B` / `0%` runtime cost**.
   - **`ASTRA-01` (Moving Origin `lam=0.5` on `lm_head` @ 3b):** **`-14.4%` KL** (`0.027092 -> 0.023199`), `+4.53 pp` thin-margin top-1 (`60.8% -> 65.3%`), `-11.7%` flips (`179 -> 158`), **`0 B` / `0%` cost**.
   - **`NEON-14` (Top-16 McNemar-Fisher Pullback @ 3b):** **`-15.7%` KL** (`0.027092 -> 0.022842`), `-8.4%` flips (`179 -> 164`), **`0 B` / `0%` cost**.
   - **`EXP-076` (SwiGLU-SURE `c=0.10`):** Cuts eval degraded flips in half (`2/3 -> 1/4`, `KL=0.015564`, `SameTop=98.59%`).
   - **`EXP-034` (`Equitz-Cover` Top-2 Residual):** Cuts held-out `n_10` flips by **`-38%`** (`50 -> 31`) on `L0` `2b`.

---

## 1. Exact `<= 24.0 GiB` Shard Census & VRAM Budgets

Verified across all `64,361` tensors in `Qwen/Qwen4-35B-A3B-FP8`:
- **Routed MoE (`30,720` weights + `30,720` scales):** `32.212B` params (`30.0000 GiB` F8_E4M3).
- **Dense Trunk (`412` projections):** `1.8750 GiB` GDN + `0.6377 GiB` HC + `0.5078 GiB` QSA + `0.2344 GiB` `shared_expert` = `3.2549 GiB` BF16 (`1.6293 GiB` FP8 via `EXP-054`).
- **`lm_head`:** `0.9473 GiB` BF16 (`0.4746 GiB` FP8). **`embed_tokens`:** `0.9473 GiB` BF16 (`0 GiB` GPU via host/unified gather).
- **Protected Controls & `ple_proj`:** `0.0742 + 0.0391` BF16 + `0.0741` scratch = `0.1874 GiB` (covers `hc_*`, `in_proj_a/b`, `conv1d`, `self_attn.indexer.*`, `mlp.gate`, `shared_expert_gate`).
- **Host-RAM PLE Table (`layers.1.ple.*`):** `19.0739 GiB` (`132` tensors, `f8_e4m3` + `bf16` scale, **`0.0 GiB` GPU VRAM**; Gap 3 verified: zero KLD/router loss vs `IQ4_NL`'s `+33%` KLD penalty on both `sm_120` and `sm_121`).
- **Vision (`0.8318 GiB`) & MTP (`0.8495 GiB`):** `model.visual.*` omitted; MTP omitted from base `<= 24 GiB` budget.

| Plan | Nominal MoE BPW | MoE VRAM (GiB) | P1 `EXP-054` FP8 128k (GiB) | P2 BF16 Dense+Head 128k (GiB) | P4 `EXP-072a` 262k (GiB) | Live `TensorFold` (`F32` GDN / Shortlist) |
|---|---:|---:|---:|---:|---:|---:|
| **`v1` (Primary)** | **2.6333** | **10.0216** (`10.036` disk) | **14.8779** (`9.12` free) | **16.8590** (`7.14` free) | **14.5430** (`9.46` free) | **`16.14 GiB` / `15.45 GiB`** |
| **`v2` (Tighter)** | **2.2833** | **8.7091** | **13.5654** (`10.43` free) | **15.5465** (`8.45` free) | **13.2305** (`10.77` free) | Target `~14.2 GiB` |

**`v1` Bit Allocation (`mcg` `0xCBAC1FED`, `shared_gu_in=true`, `k2 in {4,6,8}`):**
- `g3u3d4`: `{L00, L39}` (`324.1 MiB/layer`)
- `g3u3d3`: QSA `{L03, L07, L11, L15, L19, L23, L27, L31, L35}` + high-sensitivity GDN `{L01, L08, L10, L14, L28, L30}` (`292.1 MiB/layer`)
- `g2u2d3`: Remaining 23 GDN layers (`228.1 MiB/layer`, zero `2b` `down_proj`)

**`v2` Sensitivity-Calibrated Allocation:** `g3u3d3` on `{L00, L39}`, `g2u2d3` on QSA + 20 mid/high GDN layers, `g2u2d2` strictly on empirically lowest-sensitivity `{L12, L13, L17, L18, L22, L26, L34, L36, L37, L38}`.

---

## 2. Engine Noise Floor (`eta_0`) & `EXL3-3090-v1` vs Competitive Scorecard

Measured on `server1` GPU 1 (`ExLlamaV3`, `B=1` vs `B=4` kernel variance) BEFORE comparing any quantized build:
- **Eval Slice (`EVAL_ITEMS`, `426` cont tokens):** FP8 Oracle `PPL = 1.33044`, **`eta_0 (KLD_noise) = 0.001384`**, **`Same-Top-Token_noise = 99.505%`**.
- **Held-out Slice (`4 x 1024 = 4,092` tokens):** FP8 Oracle `PPL = 4.91093`, **`KLD_noise_held = 0.007329`**, **`Same-Top-Token_noise_held = 97.141%`**.

| Model / Baseline | Size / Residency | Raw KLD | `KLD_net` | Same-Top-Token % | PPL | Flips (`n_10 / n_01`) | Router Top-8 Jaccard `J_r` |
|---|---|---:|---:|---:|---:|---:|---:|
| **FP8 Oracle (`server1` `B=1` vs `B=4`)** | 35B FP8 (`34.45 GiB`) | 0.0014 | 0.0000 | 99.51% | 1.33044 | 0 / 0 | 1.0000 |
| **`EXL3-3090-v1` (BF16 dense, P2)** | **`16.14 GiB` live (`10.04` MoE)** | **0.0151** | **0.0138** | **98.12%** | **1.31736** | **2 / 4** (`L=0.0653`) | **0.8031** (`QSA=0.9394`) |
| **`EXL3-3090-v1` + `EXP-054` Dense-FP8 (P1)** | **`14.88 GiB` budget** | **0.0176** | **0.0163** | **98.12%** | **1.31888** | **2 / 4** (`L=0.0690`) | **0.7983** (`QSA=0.9383`) |
| Frontier `Recipe B` (Hybrid Hot-PLE) | `16.91 GiB` | — | — | — | — | — | — |
| Bench Lab `Q8_0` (`llama.cpp`) | >35 GiB | 0.0290 | 0.0060* | 93.20% | — | — | — |
| Bench Lab `UD-Q4_K_XL` (`llama.cpp`) | `23.7 GiB` | 0.0460 | 0.0230* | 91.40% | — | — | — |
| `ik_llama` FP8 (`grok47_landscape`) | >35 GiB | 0.0309 | — | 92.90% | — | — | — |
| Unsloth `UD-Q4_K_S` (`<= 24 GiB`) | `22.7 GB` | 0.0429 | — | 92.72% | — | — | — |
| Unsloth `UD-IQ4_XS` (`<= 24 GiB`) | `20.5 GB` | 0.0532 | — | 91.83% | — | — | — |
| Basalt NVFP4 (`grok47_landscape`) | `46.2 GB` (`20.3 GiB` 8K) | 0.0230 | — | 95.19% | `1.0015x` | — | — |
| Bench Lab `UD-IQ3_XXS` / `UD-Q2_K_XL` | <20 GiB | 0.094 / 0.116 | — | 87.5% / 86.2% | — | — | — |

*\*Bench Lab `KLD_net` computed against `llama.cpp` noise floor `0.023` (`93.9%` STT); our runs are evaluated on `ExLlamaV3` (`eta_0 = 0.001384`) on fixed offline slices (`EVAL_ITEMS` + `heldout_ids`).*

**Speed / Footprint Targets for `MQ3`/`MQ4` (`docs/grok47_qwen4_landscape.md`):**
- `sm_120` (`<= 24 GiB`): plain `349.21 tok/s`, drafted `606.84 tok/s`.
- `sm_121`: plain `70.82 tok/s`, drafted `106.64–109.56 tok/s`, code `157.0 tok/s`, FP8 prefill `~4,581 tok/s`.

---

## 3. Per-Layer Sensitivity & E2E 256-Expert Sweeps (`L00..L39`)

- **All 8 Full-256E E2E Checkpoints (`g2u2d2` -> `g2u2d3` -> `g3u3d3`):**
  - `L00 (GDN)`: held KL `0.0165 -> 0.0142 -> 0.0120`; eval `STT 99.06% -> 99.53% -> 99.53%` (`flips 1/2 -> 0/1 -> 1/1`).
  - `L01 (GDN)`: held KL `0.0166 -> 0.0150 -> 0.0125`; eval `KLD_net 0.0025 -> 0.0021 -> 0.0010`, `STT 99.77%` (`0/0` flips at `g3u3d3`).
  - `L03 (QSA)`: held KL `0.0206 -> 0.0197 -> 0.0140`; eval `STT 99.53%` (`0/2` flips at `g2u2d3`).
  - `L10 (GDN)`: held KL `0.0165 -> 0.0144 -> 0.0104`; eval `KLD_net 0.0025 -> 0.0014 -> 0.0004`.
  - `L19 (QSA)`: held KL `0.0230 -> 0.0204 -> 0.0089` (**`2.59x` drop** at `g3u3d3`, `100.0%` STT, `0/0` flips).
  - `L28 (GDN)`: held KL **`0.0305 -> 0.0240 -> 0.0106`** (strongest interior GDN KL sensitivity).
  - `L35 (QSA)`: held KL `0.0085 -> 0.0076 -> 0.0026` (`100.0%` STT, `0/0` flips).
  - `L39 (QSA)`: held KL `0.0073 -> 0.0053 -> 0.0017` (`3.2x` drop `g2u2d3 -> g3u3d3`).
- **Top-10 Proxy `g2u2d2` Sensitivity Layers:** `L08 (0.0915)`, `L07 (0.0895)`, `L15 (0.0889)`, `L14 (0.0872)`, `L10 (0.0866)`, `L30 (0.0834)`, `L06 (0.0833)`, `L25 (0.0827)`, `L03 (0.0819)`, `L31 (0.0811)`.
- **Bottom-10 Proxy `g2u2d2` Sensitivity Layers:** `L39 (0.0420)`, `L38 (0.0490)`, `L37 (0.0530)`, `L23 (0.0550)`, `L17 (0.0553)`, `L26 (0.0579)`, `L22 (0.0581)`, `L36 (0.0590)`, `L19 (0.0623)`, `L13 (0.0626)`.

---

## 4. UFR Sweeps & `ASTRA` / `NEON` / `OPUS` Frontier Kill-Tests

### 4.1 UFR Quant Mechanisms (Tested on `Qwen4-35B-A3B-EXL3-3090-v1` & `L0`)

| Mechanism | Config / Scope | PPL | Raw KL | `KLD_net` | STT % | Flips (`-/+`) | Held KL | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Hook Baseline (`v1` w/ MoE hook) | `40L` | 1.31409 | 0.014986 | 0.013602 | 98.59% | 2 / 3 | 0.15685 | Baseline |
| **`EXP-076` SwiGLU-SURE (`c=0.10`)** | `40L` | 1.32410 | 0.015564 | 0.014180 | **98.59%** | **1 / 4** | 0.15909 | **WIN (`-50%` `n_10`)** |
| `EXP-076` (`c=0.05` / `c=0.15`) | `40L` | 1.3318 / 1.3434 | 0.0158 / 0.0182 | 0.0144 / 0.0168 | 98.59% / 97.89% | 1/4 & 2/6 | 0.1572 / 0.1580 | `c=0.10` sweet spot |
| `EXP-113` Firewall (`c=3.0`) | `40L` (alone & +076) | 1.32238 | 0.017438 | 0.016054 | 98.36% | 3 / 3 | 0.16555 | Neutral on clean `v1` |
| **`EXP-063` H-Mend `r=32` (`N_cal>=64`)** | `L{0,1,3,19,39}` (`1258/1280` E) | **1.31633** | **0.015038** | **0.013654** | 97.89% | 3 / 4 | 0.15640 | **WIN (`KL` parity)** |
| `EXP-063` H-Mend `r=16` (`N_cal>=64`) | `1258` experts | 1.32223 | 0.018028 | 0.016644 | 98.12% | 3 / 4 | 0.15569 | Improves held KL |
| **`EXP-185` Fisher-NVFP4 `r=16`** | `1258` experts | 1.32193 | 0.018360 | 0.016976 | **98.59%** | **2 / 3** | **0.15524** | **Best `held_kl` & STT** |
| **`EXP-191` Impedance-Perm 256D QTIP** | `L0` 16E `down_proj` `2b` | — | — | — | — | — | H-MSE `0.03838` | **HUGE WIN (`-56.12%`)** |
| `EXP-181` SphereByte-7L `4D D4+1` | `L0` 16E `down_proj` `2b` | — | — | — | — | — | H-MSE `0.10958` | **LOST (`+25.28%` vs QTIP)** |
| **`EXP-034` Equitz-Cover Top-2 Res.** | `L0` `2b -> 2b+2b(top2)` | 1.33048 | 0.005429 | 0.004045 | **99.06%** | held **`31/26`** | **0.01439** | **WIN (`-38%` held `n_10`)** |

*Router & QSA Drift (`H5`, `v1`):* `mean_router_kl = 0.006784`, `max_router_kl = 0.018859`, `mean_top8_jaccard = 0.8031` (`87.76%` overlap), `min_top8_jaccard = 0.6731` (`L33`); `L0..L1 >= 0.95` while `L2..L39` flag `< 0.95`, directly motivating `OPUS-03 RNES` + `NEON-02` + `A1/A3` in `MQ3`.

### 4.2 `ASTRA` / `NEON` / `OPUS` Frontier Kill-Tests (Real `Qwen4` Weights)

| Idea | Test Target & Scope | Key Measured Result | Verdict |
|---|---|---|---|
| **`OPUS-02` SPONGE** | `L20` routed residual -> `shared_expert` | Absorbable fraction **`rho_l = 0.5627` (`56.27%`)** (`18.8x` above `3%` kill bar) | **STRONG PASS (`0 B/0%`)** |
| **`ASTRA-01` Moving Origin** | `lm_head` `248320x2048` @ `3b` (`lam=0.5`) | `KL 0.02709 -> 0.02320` (**`-14.4%`**), `STT +1.03 pp`, `thin_margin +4.53 pp`, `flips 179->158` | **STRONG PASS (`0 B/0%`)** |
| **`NEON-14` McNemar-Fisher** | `lm_head` @ `3b` (`K=16` margin Laplacian) | `KL 0.02709 -> 0.02284` (**`-15.7%`**), `STT 91.26->91.99%`, `flips 179->164` | **STRONG PASS (`0 B/0%`)** |
| **`OPUS-13` RERANK** | `lm_head` @ `3b` (`top64` miss rate) | **`P(BF16 argmax not in Top64) = 0.0`** (`2048` held tok); saves **`95 MB/tok`** | **PASS (`<1e-4` gate)** |
| **`NEON-22` BFP15-64B** | `L0` GDN state @ `512` & `32k` (`30 MiB/seq`) | `32k` rel-err **`0.0269`** (**`16.6x` < `BF16` `0.4484`**, **`93x` < `INT8` `2.4975`**) | **PROMISING (needs `TensorFold` test)** |
| **`NEON-24` Nested + LRU** | `L10` `2+1b` vs `3b` + `16k` 50% LRU | **`16k` 50%-LRU hit = `97.23%`** (`>>72%` bar); `2+1b` MSE `+30.3%` vs `3b` | **LRU PASS / `2+1b` use `2+2b`** |
| **`OPUS-16` FP8LATTICE** | `L10` 32E `3b -> E4M3` snap | Only **`+3.81%`** weight MSE vs unconstrained `3b` QTIP (`1.564e-5 -> 1.624e-5`) | **PASS (`MQ3/MQ4` prefill)** |
| **`NEON-25` E2M1-QTIP** | `L10` 32E `2b -> UE4M3*E2M1` snap | **`+10.16%`** weight MSE vs unconstrained `2b` QTIP (`6.067e-5 -> 6.683e-5`) | **CONDITIONAL (`MQ4` kernel)** |
| `NEON-01` Antithetic SwiGLU | `L20` 64E scalar `rho_i` `2b` | Post-SwiGLU MSE `-2.89%` (`0.000312 -> 0.000303`, `<18%` bar w/ scalar `rho`) | **BELOW BAR (needs matrix `H^-1 C`)** |
| `OPUS-12` DECAYCLAMP | `L0` `INT8` `32k` (`dm=1.05`) | Rel-err `2.4975 -> 2.0606` (`-17.5%`), still `>200%` without `F32`/`BFP15` | **AUXILIARY ONLY** |
| `NEON-08 + NEON-09` Re-Basin | `L10`/`L30` `256E` Signed 2-opt | `L10` `0.44% -> 0.52%`, `L30` `0.50% -> 0.53%` (`<15%` kill bar, `6.3e-7` exact) | **KILLED (experts orthogonal)** |
| `NEON-06` Bode GDN Hessian | `L0` `qkv_proj` `2b` lag-24 PSD | State MSE `-95.98%` (truncated lag-24 Bode worse than static `H` on `a=0.9967`) | **KILLED** |
| `NEON-04` Tropical ADMM | `lm_head` @ `3b` `3`-iter `w_tilt` | Cholesky/scale sensitive when perturbing all `248k` vocab columns (`KL=627`) | **RE-SCOPE (restrict to top-K)** |

---

## 5. `sm_120` Conversion Timing Receipt & Frontier Batch 1 / `MQ3` Roadmap

- **`sm_120` Qwen4 EXL3 Conversion Timing Receipt (`cal_rows=32`, 4 chunked `flock` passes):**
  - `L0` `512`-mat `quantize_exl3_batch`: `prep = 0.31s`, `quant = 23.76s` (`unique_suh = 1`, `mcg = 0xcbac1fed`).
  - Batch 0 (`L00..L09`): **`7.1 min`** | Batch 1 (`L10..L19`): **`8.8 min`** | Batch 2 (`L20..L29`): **`7.1 min`** | Batch 3 (`L30..L39` + full verify): **`7.2 min`** (**`30.2 min`** total quant; `cal ~1.2s/L`, `quant ~37.5–42.3s/L`).
  - **Mia Reject List Enforced (DO NOT re-test):** short pass-1 (`W64`), Hessian-weighted `g_scale`, two-pass LDLQ, 8-wide `quantize_tiles` at `K=4` (`2.04x` slower). Also **DROP `T=3 + LoopCD`** and follow own-repo-only publishing (no external PRs without explicit user approval).
- **Frontier Batch 1 (`results/frontier_batch1_survivors.md`) Comparison & `MQ3`/`MQ4` Prioritized Queue:**
  - `EXL3-3090-v1` (`16.14 GiB` live `TensorFold` `F32` GDN / `15.45 GiB` shortlist) uses **0 GiB GPU PLE** (`f8_e4m3` host-RAM mmap, `0` PLE KLD loss, no 10M-token Zipf warm-up required) vs Frontier `Recipe B`'s `16.91 GiB` Hybrid Hot-PLE.
  - **Tier-1 `MQ3` Zero-Cost Quant Stack** (atop `exl3-fast-quant v1.1.0` `id(H_data)` grouping, calibrated w/ tool-call/BFCL traces + `4k–32k` GDN rollouts + router-disagreement prompts, Gap 4): `EXP-191` (`-56.1%` H-MSE) + `FR-B1-Q12` (`SwiGLU-PairScale`, `+14.74%`) + `FR-B1-Q13` (`DownProj-ShrinkLDLQ`, `+36.07%`) + `OPUS-02 SPONGE` (`rho=0.5627`) + `ASTRA-01` (`lam=0.5`) + `NEON-14` (`K=16` McNemar-Fisher) + `FR-B1-Q06` (`Tri-Band lm_head` specials `>=248044` FP8) + `EXP-076` (`c=0.10`), all re-gated on `>=400`-chunk `KLD_net` + McNemar `n_10` (plus `ZOMBIE-1` / `ZOMBIE-2` dense/embed re-gate).
  - **Tier-2 `MQ3`/`MQ4` Kernel & Runtime Stack:** `OPUS-13 RERANK` (`-95 MB/tok`, `0` miss rate), `OPUS-16 FP8LATTICE` (`+3.81%` snap), `NEON-22 BFP15-64B` (`30 MiB` GDN state vs `F32` `60 MiB` default), `OPUS-03 RNES` + `NEON-02` (addressing `J_r=0.8031` router drift), `OPUS-04 GAUGEFIX`, and `FR-B1-S23` (`shared_expert` fork-stream `1.12x–1.18x`) + `S01/S07+S09/S14/S25/S22`.

## 6. Attributions & References

- Bench Lab `Qwen4-35B-A3B` quant baselines & hardware noise floor methodology: `@0xironyAditya` (`benchlab.ironyaditya.xyz`, Dec 5, 2026) and Blagojevich & Sunderland (`arXiv:2611.15671`, Nov 11, 2026).
- GDN state long-horizon collapse & control-tensor protection (`C11`–`C15`): Shin (`arXiv:2611.38968`, 2026), `llama.cpp PR #33685`, and `HF Qwen4 #45` (`sm_121` QSA determinism).
- Composite `SelfQuant` gate & Hessian rate-distortion theory: `SelfQuant` (`arXiv:2611.40586`) and `CURVETQ` (`arXiv:2610.09212`).
- Internal Lab & Cross-Model Frontier Dossiers: `MiaAI-Lab/exl3-fast-quant v1.1.0` (`ce20cf69`), `docs/grok_quant_drift_report.md`, `docs/grok47_qwen4_landscape.md`, `docs/grok47_mia_quant_report.md`, `docs/grok47_sota_quant_and_eval.md`, `docs/astra_frontier_ideas.md`, `docs/neon_frontier_ideas.md`, `docs/opus_frontier_ideas.md`, and `results/frontier_batch1_survivors.md`.
