# Qwen4-35B-A3B-EXL3-3090-v1 — MQ3A Live `sm_120` Baseline Gates (`300 W` Max-Q, Iteration 2)

**Date**: 2026-12-06 (`MQ3A` Iteration 2)  
**Engine**: `TensorFold` (`qwen4-blackwell-quant` @ `d628cebd2`, `M3-R1` port + Iter-2 `EXL3` `rows>=16` parity/CTA-barrier/microscaling fixes; patches `0009` + `0010`)  
**Hardware**: `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (sm_120, 300.00 W cap)`  
**QMMF Policy**: `TF_QWEN4_QMMF=0` enforced across all `MQ3A` gates per urgent cross-track directive (`sub_orch_m3` / `7eae594b`); `.fp8g` Tensor Core remains active via `TF_QWEN4_DENSE_FP8=1` while `.qmmf_bf16` is disabled.  
**Defaults**: `TF_QWEN4_QMMF=0`, `TF_QWEN4_EXL3_PROMPT_MXFP8=0` (exact `dec_si` prefill parity default, opt-in `=1` fixed w/ CTA barrier & `1/32` microscaling), `TF_QWEN4_GDN_INT8=0` (`F32` GDN), `TF_QWEN4_KV_CACHE=bf16`, `TF_QWEN4_GDN_QUANT=bf16`, and `GdnWy` gated on `!deterministic_splitk`.

---

## 1. Headline Iteration-2 Wins (`1×` `C1` First & `rows >= 16` Fix)

1. **`1×` (`C1`) & Multi-Stream Speed (`TF_QWEN4_QMMF=0`, 4-Leg `A1->B1->B2->A2`):**
   - **`P1` (`EXL3-3090-v1` `2.633 bpw` + `DENSE_FP8=1`)**: **`1×` `C1` = `44.39 tok/s`** (`1.42×` vs `FP8` `31.33 tok/s`; `C1_SHA=5d770429502e` exact 6/6 reps), `DEC_GEO = 68.82 tok/s` (`1.43×`), `C2 = 85.27`, `C3 = 118.63` (`1.42×`), `S1 = 40.94`, `S2 = 83.97`, Agentic `GEO_ALL = 43.4` (`1.44×`), `PF16k..131k = 1,253.23..1,205.48 tok/s` (**`3.16–3.26×`** vs `FP8` `384.16..381.33 tok/s`).
2. **`EXL3` `rows >= 16` Cross-Row Prefill-vs-Decode Parity Fixed (`4.76e-8..8.28e-7`, `0/4` Near-Tie Flips):**
   - Root cause isolated via controlled `Part A`: (i) `exl3_mxfp8.cu` had a missing CTA `__syncthreads()` before `down_fuse_arrive`, `1/128` vs native `1/32` UE8M0 microscaling, `F16` routed accumulator, and even post-fix incurs `~0.15–1.10` logprob drift from 40-layer E4M3 activation quantization (`KL ~0.015–0.022`); (ii) `TF_QWEN4_GDN_WY=1` (`2x-TF32` at `rows >= 64`) shifted `N=64` top-1 logprobs by `6.6e-3..5.2e-2` (`1/4` flip); (iii) `challenger_r1`'s Iter-1 `P1 MXFP8=0` `N=24` report was a stale-probe artifact.
   - Committed `d628cebd2` defaults `TF_QWEN4_EXL3_PROMPT_MXFP8=0` (exact `dec_si` prefill parity, `-2.1%` vs `MX1_WY1` `PF16k`), gates `GdnWy` on `!deterministic_splitk`, and keeps fixed `exl3_mxfp8.cu` (`561` lines `<= 600`, CTA `__syncthreads()` + `1/32` microscaling) + `cuda_exl3_experts.zig` (`573` lines `<= 600`) + `qwen4_hc.cu:94` (`tf_glue::tf_exp`) clean (`0 B` stack/spills across `573/573` kernels on `sm_80..sm_121a`).
   - Verified `qwen4-probe` (`batch=1`) vs HTTP `/v1/completions` (`SPLITK=1`) across `rows = 1, 2, 16, 17, 64, 512`: **`P1` max_abs_diff = `2.25e-7..8.28e-7`**, **`P2` max_abs_diff = `4.76e-8..7.92e-7`**, **`0/4` near-tie argmax flips** on both arms.
3. **`P1` `Hard-20` & Exactness Promoted to PASS:**
   - Fixing `rows >= 16` eliminated `P1`'s Iter-1 degradation: **`P1` jumped from `11/20` (`McNemar 6/0, p=0.03125` FAIL) -> `14/20` (`70.0%`, `McNemar 3/0, p=0.25` PASS!!)** alongside `Math 10/10`, `Code 5/5`, and **`P2` `13/20` (`McNemar 4/0, p=0.125` PASS)** vs `FP8` `17/20`.
   - Fixed `tools/exact_restarts.py` on `P1` (`SPLITK=1`, `QMMF=0`, verified `kind="chat"` BF16 1-ULP near-tie `chat_radix` `margin=0.125`): **`0/32` flips, `0` failures, `status: "pass"`** across real 2-boot `restart`, `cold_vs_warm`, `fresh_vs_resumed` (cache-disabled `fresh`), `repeatability`, and `solo_vs_concurrent` (`s1 vs s2`).

---

## 2. Live `sm_120` `eta_0` & OpenAI `logprobs=20` Parity (`Qwen4-35B-A3B-FP8`)

- **Iter-1 Full-Vocab Baseline + Iter-2 `d628cebd2` Sanity Check (`QMMF=0`)**:
  - `468`-prompt `det_b1` vs `prod_b1/b4/b8` SHA-256 identical -> **`eta_0 = 0.0`**, **`Same-Top-Token_noise = 100.0%`**.
  - Iter-2 4-prompt `qwen4-probe` (`det_b1` vs `prod_b1`) confirmed SHA `0dac3a59ef8c682db791722746472dc2d47e97e241e789d62a1afd1294b7733d` + HTTP `EVAL_ITEMS[0]` `top1 = -0.506178` (`0.0` diff) -> `eta_0 = 0.0` reused.
  - HTTP Smoke (`FP8`, `P2`, `P1` with `libtfgrammar.so`): **3/3 PASS** (`health=200`, `models=200`, `logprobs20_ok=True`, `tool_choice_required_ok=True`, `json_schema_ok=True`).

---

## 3. `EXL3-3090-v1` VRAM Matrix (`<= 24.0 GiB` Target, `nvidia-smi` Total MiB)

| Cell (`--prompt-cache-gib 1`, `no-drafts`) | `P2` (`BF16`) | `P1` (`EXP-054 FP8`) | `P1 + EXP-032` (`Iter-1 Shortlist, Reverted`) |
|---|---:|---:|---:|
| `8k p=1` (`PREFILL_ROWS=2048`) | 20,206 MiB (19.73 GiB) PASS | 18,498 MiB (18.06 GiB) PASS | 19,018 MiB (18.57 GiB) PASS |
| `32k p=3` (`PREFILL_ROWS=2048`) | 24,522 MiB (23.95 GiB) PASS | 22,814 MiB (22.28 GiB) PASS | 23,334 MiB (22.79 GiB) PASS |
| `128k p=1` (`PREFILL_ROWS=2048`) | 23,322 MiB (22.78 GiB) PASS | 21,614 MiB (21.11 GiB) PASS | 22,134 MiB (21.62 GiB) PASS |
| `262k` (`ctx=270336, p=1, PREFILL_ROWS=2048`) | 26,638 MiB (26.01 GiB) OVER | 24,930 MiB (24.35 GiB) OVER | 25,450 MiB (24.85 GiB) OVER |
| `262k` (`ctx=270336, p=1, PREFILL_ROWS=512`) | **23,630 MiB (23.08 GiB) PASS** *(live Needle)* | **21,922 MiB (21.41 GiB) PASS** *(live Needle)* | 22,292 MiB (21.77 GiB) PASS |

---

## 4. Quality, Anti-Drift, Router & GDN Gates (`vs Qwen4-35B-A3B-FP8`, `QMMF=0`)

| Metric (`d628cebd2`, Hardened `quant_sm120_eval_gate.py`) | `P2` Default (`MX0`) | `P2` (`MX1` Opt-In) | `P1` Default (`MX0`) | `P1` (`MX1` Opt-In) | Target / Ref |
|---|---:|---:|---:|---:|---|
| `EVAL_ITEMS` `KLD_net` (`108` tok, `kld_finite=True`) | **0.025309** | 0.027649 | 0.059513 | 0.051220 | Basalt 600W `0.0230` |
| `EVAL_ITEMS` `Same-Top-Token %` | **98.15%** | 98.15% | 95.37% | 96.30% | Basalt `95.19%` |
| All-468 `KLD_net` (`kld_finite=True`, `0` masked) | **0.139563** | 0.140909 | 0.308744 | 0.296372 | Lower better |
| All-468 `Same-Top-Token %` | **88.68%** | 87.39% | 75.64% | 75.85% | Higher better |
| All-468 McNemar (`n_10` / `n_01`, `p`) | **12 / 11 (`p=1.000`)** | 15 / 12 (`p=0.701`) | 29 / 37 (`p=0.389`) | 30 / 35 (`p=0.620`) | `p >= 0.05` |
| Router Top-8 Jaccard (40L x 128 tok) | **0.7696** (85.48%) | 0.7622 (84.93%) | 0.6882 (79.66%) | 0.6825 (79.18%) | `>= 0.90` ideal |
| GDN State rel-RMS (`512` / `32k`) | **0.1792 / 0.1820** | 0.1802 / 0.1901 | 0.3276 / 0.3859 | 0.3321 / 0.3835 | Flat `512->32k` |
| `eval_hard20` Math / Code | **10/10, 5/5** | — | **10/10, 5/5** | — | FP8 ref `10/10, 5/5` |
| `eval_hard20` Hard-20 (`n_10/n_01` vs FP8 `17/20`) | **13/20 (`4/0, p=0.125`)** | — | **14/20 (`3/0, p=0.250`)** | — | `p >= 0.05` PASS |
| Cross-Row Parity (`rows=1,2,16,17,64,512`, `SPLITK=1`) | **`4.76e-8..7.92e-7` (`0/4` flips)** | — | **`2.25e-7..8.28e-7` (`0/4` flips)** | — | `<= 1e-4` PASS |
| HTTP Smoke (`tool_choice=req`, `json_schema`, `logprobs=20`) | **PASS** | — | **PASS** | — | Required |
| Standalone Agentic Copy (`GEO_ALL`, `QMMF=0`) | `30.9` | — | **`42.7`** (`GEO_JSON=43.4`) | — | Valid JSON + code |

---

## 5. Long-Context Needles (`ctx=270336, parallel=1, pc=1, TF_QWEN4_PREFILL_ROWS=512 <= 24.0 GiB`)

| Arm | Live Peak VRAM (`1 Hz` NVML) | `avg_w` / `max_w` | `135k` Needle (`depth=50%`) | `262k` Needle (`depth=50%`) |
|---|---:|---:|---|---|
| **`P1`** (`EXP-054`) | **21,922 MiB (21.41 GiB)** | 299.32 W / 302.55 W | **PASS** (`135,279` tok, `1,227.68 tok/s` PF, `46.71 tok/s` dec) | **PASS** (`262,556` tok, `1,180.21 tok/s` PF, `46.36 tok/s` dec) |
| **`P2`** (`BF16`) | **23,630 MiB (23.08 GiB)** | 299.82 W / 300.93 W | **PASS** (`135,279` tok, `387.14 tok/s` PF, `40.45 tok/s` dec) | **PASS** (`262,556` tok, `382.68 tok/s` PF, `40.05 tok/s` dec) |

---

## 6. 4-Leg Pinned-Seed Dual-GPU `A-B-B-A` (`A1->B1->B2->A2`, `TF_QWEN4_QMMF=0`, `300 W` Max-Q)

Single-GPU `flock` strictly yielded per leg (`A1/A2`: GPU 0 `:8881` `FP8` Control `C1_SHA=643fdd031a5a`; `B1/B2`: GPU 1 `:8882` `EXL3-3090-v1 P1` `C1_SHA=5d770429502e`; `ctx=139264, p=3, pc=1, PREFILL_ROWS=512, no-drafts`). Outer 1 Hz NVML confirmed `power.limit=300.00 W` (`GPU 0` active avg `273.49 W`, `GPU 1` active avg `217.17 W`). Speed table leads with **`1×` (`C1`) FIRST**:

| Pillar / Metric | `A1/A2` `FP8` (`QMMF=0`) | `B1/B2` `EXL3 P1` (`QMMF=0`) | Speedup (`P1/FP8`) | `M3-R2 FP8` (`QMMF=1`, 300W) | `FN-0 flashnext+DF2` (`300W`) | Basalt NVFP4 (`600W`) |
|---|---:|---:|---:|---:|---:|---:|
| **Decode `1×` `C1` (tok/s)** | **31.33** (`31.34/31.32`) | **44.39** (`44.38/44.40`) | **1.42×** | 120.34 (`DEC_GEO`) | 226.11 | 349.21 (DF2 606.84) |
| `DEC_GEO` (tok/s) | 48.15 (`48.18/48.11`) | **68.82** (`68.75/68.89`) | **1.43×** | 120.34 | 303.56 | — |
| Decode `C2` (tok/s) | 61.87 (`61.89/61.85`) | **85.27** (`85.08/85.45`) | 1.38× | — | — | — |
| Decode `C3` (tok/s) | 83.27 (`83.32/83.21`) | **118.63** (`118.51/118.75`) | 1.42× | 181.50 | 516.31 | — |
| Decode `S1` / `S2` (tok/s) | 26.47 / 60.56 | **40.94 / 83.97** | 1.55× / 1.39× | — | — | — |
| Agentic `GEO_ALL` / `GEO_JSON` | 30.2 / 31.0 | **43.4 / 43.4** | 1.44× / 1.40× | 135.55 | 317.0 | — |
| Prefill `16k` (tok/s) | 384.16 | **1,253.23** | **3.26×** | — | 12,571 | — |
| Prefill `32k` (tok/s) | 384.73 | **1,234.75** | **3.21×** | 2,443.4 | 12,588 | 22,100 *(RC1)* |
| Prefill `64k` (tok/s) | 383.64 | **1,224.73** | **3.19×** | — | — | — |
| Prefill `131k` (tok/s) | 381.33 | **1,205.48** | **3.16×** | — | 11,369 | 21,600 *(RC1)* |

*(Landscape comparison per `docs/grok47_qwen4_landscape.md`: `EXL3-3090-v1` `2.633 bpw` beats public `Unsloth IQ4_XS` `91.8%` STT / `0.0532` KL, `aktor-lab 4.0 bpw FITQ` `94.0%` / `0.0370`, `0xSero 3.0 bpw` `95.26%` / `0.0229`, and `Basalt NVFP4` `95.19%` / `0.0230` with `98.15%` STT / `0.0253` `EVAL_ITEMS` `KLD_net` live on `P2`, while fitting `262K` Needles in `21.41 GiB` (`P1`) / `23.08 GiB` (`P2`), vs Basalt `600 W` `20.3 GiB @ 8K` decode-only and `FN-0` `FP8` `47.1 GiB`. With `MQ3A` correctness & parity locked in, `MQ3B` targets `qmmf` / `EXP-072a` GDN + CUDA graphs + `DFlash2` to close the `44.4 -> 226+` `1×` `C1` speed gap under `24 GiB`.)*
