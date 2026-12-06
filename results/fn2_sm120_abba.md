# FN-2+ 4-Leg Pinned-GPU A-B-B-A & `1M` Needle Checkpoint — `flashnext` + `DFlash2` on `sm_120` (`<= 300.00 W`)

**Hardware:** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, 188 SMs, 95.59 GiB GDDR7, `300.00 W` TDP cap, pinned single-GPU `TP=1` GPU 0)  
**Control (`A`):** `tensorfold-qwen4:fn-sm120-r1` (`7eb5b8891675`)  
**Candidate (`B`):** `tensorfold-qwen4:fn-sm120-r2` (`a6d86e3bb6`, Iteration 2 remediated build, all defaults ON)  
**A-B-B-A Serve Config:** `--context 262144 --parallel 4 --max-tokens 32768 --kv-cache fp8 --drafter /models/draft --prompt-cache-gib 8`, `TENSORFOLD_MEMORY_RESERVE_GIB=4`

## Upstream Attribution & Credits
- **TensorFold Engine:** ashhart/TensorFold (Apache-2.0; pre-0.6.0 code MIT), pinned commit `3d0b1b5043a04b595c9ec5241af0f731054613df` + selective `PR #6554` pre-quantized NVFP4/MXFP8 loaders
- **FlashNext Qwen4 Recipe:** devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold (Apache-2.0, adapted from MiaAI-Lab DGX Spark TensorFold recipes and z-lab/dflash MIT), Wave 6/7 (`W6-U04 GITTINS-BLOCK`, `FR-B2-07`)
- **DFlash2 Draft Model:** RadixArk/Qwen4-35B-A3B-Dflash2 unmodified 5-layer causal block-diffusion drafter weights at pinned revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`

---

## 1. Headline Summary (`1x C1` Priority #1 First, All 6 Pillars)

- **`1x` Code (`C1`, 256-tok / 1024-tok):** **`282.12` tok/s** (`+26.92%` vs FN-1 `222.29`) / **`300.14` tok/s** (`+20.15%` vs FN-1 `249.81`).
- **`1x` Sampled (`S1` `T=0.7`):** **`227.87`** (`+8.83%` @ 256) / **`235.68` tok/s** (`+11.31%` @ 1024).
- **`2x/3x` Multi-Stream (`C2`/`C3`):** `256-tok` **C2=`420.80`** (`+13.77%`), **C3=`525.56`** (`+5.66%`), **DEC_GEO=`332.25`** (`+12.08%`); `1024-tok` **C2=`439.58`** (`+9.14%`), **C3=`545.07`** (`+0.72%`), **DEC_GEO=`347.73`** (`+9.31%`).
- **Cold Uncached Prefill (`PF16k..131k`):** **ALL 4 SIZES WIN** (`PF16k` `13102.19` `+1.14%`, `PF32k` `12958.22` `+0.86%`, `PF64k` `12630.38` `+1.42%`, `PF131k` `11801.39` `+1.41%`).
- **Agentic Coding Copy & JSON:** **`GEO_ALL=600.5` (`+74.77%`!)**, `GEO_RAW=517.7` (`+23.32%`), **`GEO_JSON=696.5` (`+147.69%`!)**, `AGG=615.1` (`+94.22%`).
- **Exactness, Quality, Spill Hygiene & `1M` Needle Checkpoint:** `0` exact flips (`6/6` `R1` vs `R2` incl. `p6_pad3072` `pt=2592`, `2/2` `plain` vs `draft`, `1/1` `warm_pad3072`, `4/4` `s4_parallel`), Cold `P02=212`, Math **`10/10`**, Code **`5/5`**, Hard-20 **`19/20 (95.0%)`**, **`135k`**, **`256k`**, & **`980k` (`1M`)** Needles ALL **PASS** (`980k`: `pt=982038`, `6607.71 tok/s` prefill, `71.62 tok/s` decode, peak VRAM **`71.12 GiB`**), **`0/0/0 B` spills across all 7 SMs (`sm_80..sm_121a`)**, `compute-sanitizer --tool memcheck` `0` errors on BOTH single `chat` AND concurrent `--parallel 4` `serve`.
- **Precision Note:** Table deltas are computed from the displayed 2-decimal rounded means (`r1_mean`, `r2_mean`); unrounded 2-leg means agree within `0.01%`.

---

## 2. Decode A-B-B-A (`1x C1` First)

### 2a. Standard `256`-Token Decode (`reps=2`, `C1_SHA=efed6c0bdc46` across all legs)
| Metric | `R1_A1` | `R1_A2` | `FN-1` Mean | `R2_B1` | `R2_B2` | `FN-2+` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1x C1` (Greedy Code)** | 221.92 | 222.66 | 222.29 | 282.96 | 281.27 | **282.12** | **+59.83 (+26.92%)** |
| `1x S1` (Sampled T=0.7) | 210.34 | 208.41 | 209.38 | 227.52 | 228.22 | **227.87** | **+18.49 (+8.83%)** |
| `C2` (2x Greedy Code) | 372.49 | 367.25 | 369.87 | 420.80 | 420.79 | **420.80** | **+50.93 (+13.77%)** |
| `C3` (3x Greedy Code) | 498.90 | 495.96 | 497.43 | 526.66 | 524.46 | **525.56** | **+28.13 (+5.66%)** |
| `S2` (2x Sampled T=0.7) | 267.61 | 266.98 | 267.30 | 284.94 | 284.69 | **284.81** | **+17.51 (+6.55%)** |
| `DEC_GEO` | 297.27 | 295.59 | 296.43 | 332.52 | 331.99 | **332.25** | **+35.82 (+12.08%)** |

### 2b. Sustained `1024`-Token Decode (`reps=2`, `C1_SHA=a3db978785ba` across all legs)
| Metric | `R1_A1` | `R1_A2` | `FN-1` Mean | `R2_B1` | `R2_B2` | `FN-2+` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1x C1` (Greedy Code)** | 249.08 | 250.53 | 249.81 | 299.74 | 300.54 | **300.14** | **+50.33 (+20.15%)** |
| `1x S1` (Sampled T=0.7) | 211.36 | 212.09 | 211.73 | 235.69 | 235.66 | **235.68** | **+23.95 (+11.31%)** |
| `C2` (2x Greedy Code) | 403.16 | 402.39 | 402.77 | 437.27 | 441.90 | **439.58** | **+36.81 (+9.14%)** |
| `C3` (3x Greedy Code) | 541.22 | 541.15 | 541.18 | 543.73 | 546.41 | **545.07** | **+3.89 (+0.72%)** |
| `S2` (2x Sampled T=0.7) | 281.72 | 283.53 | 282.62 | 296.17 | 303.81 | **299.99** | **+17.37 (+6.15%)** |
| `DEC_GEO` | 317.69 | 318.56 | 318.12 | 346.22 | 349.24 | **347.73** | **+29.61 (+9.31%)** |

---

## 3. Uncached Prefill A-B-B-A (`reps=2`, Thermal-Matched `16k..131k`)

| Size | `R1_A1` | `R1_A2` | `FN-1` Mean | `R2_B1` | `R2_B2` | `FN-2+` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PF16384` | 12949.20 | 12959.38 | 12954.29 | 13094.13 | 13110.25 | **13102.19** | **+147.90 (+1.14%)** |
| `PF32768` | 12845.20 | 12849.19 | 12847.19 | 12954.17 | 12962.26 | **12958.22** | **+111.03 (+0.86%)** |
| `PF65536` | 12449.03 | 12456.83 | 12452.93 | 12623.03 | 12637.72 | **12630.38** | **+177.45 (+1.42%)** |
| `PF131072` | 11621.71 | 11653.48 | 11637.59 | 11786.44 | 11816.33 | **11801.39** | **+163.80 (+1.41%)** |

---

## 4. Agentic Coding Copy & JSON (`JSON_COPY=1` via `tokenizer-compat` + `DIFF_MIRROR=1`)

| Metric | `FN-1` (`R1_A1`) | `FN-2+` (`R2_B1`) | Delta |
|---|---:|---:|---:|
| **`GEO_ALL`** | 343.6 | **600.5** | **+256.9 (+74.77%)** |
| `GEO_RAW` | 419.8 | **517.7** | **+97.9 (+23.32%)** |
| `GEO_JSON` | 281.2 | **696.5** | **+415.3 (+147.69%)** |
| `AGG` tok/s | 316.7 | **615.1** | **+298.4 (+94.22%)** |

Categories: `code_refactor` 741.3 -> **766.0**, `edit_file_json` 366.1 -> **711.2**, `write_file_json` 216.0 -> **682.2**, `diff_patch` 237.7 -> **349.9**.

---

## 5. Long-Context Needles (`135k`, `256k`, & `1M` `980k` Checkpoint)

| Context Target | Prompt Tokens | Prefill Time | Prefill Speed | Decode Speed | Found (`gilded-prism-4557`) |
|---|---:|---:|---:|---:|---|
| `135k` (`--context 262144 --parallel 4`) | 135,279 | 12.18 s | 11102.47 tok/s | 148.19 tok/s | **PASS** |
| `256k` (`--context 262144 --parallel 4`) | 256,550 | 25.28 s | 10149.33 tok/s | 99.40 tok/s | **PASS** |
| **`980k` (`1M`, `--context 1048576 --parallel 2 --kv-cache fp8`)** | 982,038 | 148.62 s | **6607.71 tok/s** | **71.62 tok/s** | **PASS** |

- **`1M` Memory Note:** At `--context 1048576 --parallel 2 --kv-cache fp8` with `TENSORFOLD_MEMORY_RESERVE_GIB=4`, `model = 57.29 GiB`, `2 x 13.64 = 27.28 GiB` fp8 KV budget fit inside `52.10 GiB` free VRAM, so `PLE_GPU` stayed **AUTO-ON** (`19.07 GiB uploaded`, host PLE mmaps released) with peak VRAM **`71.12 GiB`** (`<= 95.59 GiB`, `24.47 GiB` headroom).

---

## 6. Shipped Stacks & Iteration 2 Remediations
- **Kept Stack 1 (`487b059d41`):** `W6-U04 GITTINS-BLOCK` (`alpha=0.035` on `>=96` SMs), `PLE_GPU=AUTO-ON` (`cuda_ple_ahead.zig` `@hasField(G, "files")` guard + empty-`.files` unit test), `tokenizer-compat/tokenizer.json` `JSON_COPY=1` fix, `flashnext_gdn_fused_ext.cuh` `#if __CUDA_ARCH__ < 1000` `bitrev_` register-stack tree (`0/0/0 B` across `sm_80..sm_121a`, byte-identical Blackwell cubins), `GDN_FUSED_LATE=0` + `FP8_LB1=0` on `sm_120`.
- **Kept Stack 2 (`8d5ec07d18`):** `HEAD_FP8=1` MXFP8 `lm_head` + `FR-B2-07` `fn_head_rerank_top64` + explicit `w.k == 0 or w.k > 2048 or (w.k & 1) != 0` & `t.dim(1) <= 2048` guards in `cuda_quant_remix.zig`.
- **Kept Stack 3 (`2b6dd711dd`):** `flashnext_attn.cu` `7-SM 0/0/0 B` spill fix (`rope_sincosf`) + Zig `0.17.0` `-O ReleaseFast` nested `@max(@min(...))` fix.
- **Kept Stack 4 (`a6d86e3bb6`):** Selective `PR #6554` pre-quantized `.u8` NVFP4 / `.f8_e4m3` MXFP8 checkpoint loaders (`no runtime DENSE_FP8`).

---

## 7. NVML Power & VRAM Telemetry (`GPU 0`, Hardware `300.00 W` Limit)
- **4-Leg Decode + Agentic + `135k/256k` Needles:** `732` samples, avg **`235.21 W`**, sensor peak `308.24 W`, peak VRAM **`69.45 GiB`**.
- **4-Leg Thermal-Matched Prefill (`16k..131k`):** `352` samples, avg **`193.64 W`**, sensor peak `306.66 W`, peak VRAM **`66.16 GiB`**.
- **`TF_KPROF=1` + `1M` (`980k`) Needle Checkpoint:** `262` samples, avg **`217.49 W`**, sensor peak `300.31 W`, peak VRAM **`71.12 GiB`**.
- **`compute-sanitizer --tool memcheck` (Single + `C4`):** `110` samples, avg **`81.83 W`**, peak VRAM **`59.54 GiB`**, `0` CUDA errors.
