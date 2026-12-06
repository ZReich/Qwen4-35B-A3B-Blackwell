# M4 Track B Promotion Gate (`M4-TRACKB-FINAL-SM121`)

**Lead Headline (`1x` `C1` FIRST):** Across a locked swapped-host 4-leg A-B-B-A evaluation (`A1 -> B1 -> B2 -> A2`) on `spark-1` & `spark-2` (NVIDIA DGX Spark GB10, `sm_121`, **48 SMs**, `24.0 MiB` L2, `273 GB/s` LPDDR5X, `121.6 GiB` UMA), Track B Candidate B (`tensorfold-qwen4:trackb-tb2-sm121`, branch `trackb-climb` @ `2989cc40d`) delivers:
- **`1x` (`C1`) `climb_bench` Decode:** **`65.85` tok/s** vs Control A `55.80` (**`+18.01%`**), identical `C1_SHA=efed6c0bdc46`
- **`1x` (`C1`) `bench_streams` Code / Prose:** **`55.00`** (`55.30`/s, **`+11.33%`**) / **`52.60`** (`52.90`/s, **`+9.81%`**)
- **`1x` `cold_16k_decode`:** **`53.19` tok/s** vs `46.08` (**`+15.43%`**)
- **`C2` / `C3` / `C4` Multi-Stream:** `C2` code **`104.74`** (**`+12.57%`**), `C3` **`120.84`** (**`+6.38%`**), `C4` code **`194.14`** (**`+12.84%`**) / prose **`187.49`** (**`+10.42%`**), `DEC_GEO` **`76.82`** (**`+7.66%`**)
- **Agentic Copy Bench:** **`GEO_ALL = 143.1` tok/s** (`+86.1%` vs Stage 0 `76.9`), **`GEO_JSON = 164.1` tok/s** (`+161.7%` vs Stage 0 `62.7`), `GEO_RAW = 124.9`, `AGG = 145.8`
- **Correctness, Needles & Safety:** `exact.py` **`6/6` PASS** + `--pad 3072` **`6/6` PASS** (bit-identical to BF16), `Hard-20` **`19/20`** (`Math 10/10`, `Code 5/5`), **`5/5` Long-Context Needles (`135k..980k` / `982,038` tokens)** on `1M x C4` (`--kv-cache fp8`), `pr_check.py` **`0` errors**, `cuobjdump` **`LOCAL:0` (`260/260` kernels)**, 7-SM `nvcc` **`0/0/0` spills** on all Track B modified kernels, and `compute-sanitizer --tool memcheck` **`ERROR SUMMARY: 0 errors`**.

---

## 1. Provenance, Attributions & Safety Guarantees
- **Engine Base:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`3d0b1b5043a04b595c9ec5241af0f731054613df`, Apache-2.0 / pre-0.6.0 MIT; `LICENSE`, `LICENSES/MIT.txt`, `NOTICE`, and `THIRD_PARTY_NOTICES.md` preserved intact) + 7 `831997cab` cherry-picks + `1a3913458` (`CREDITS.md`).
- **External Patch Stack:** [`devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) `patches/0001..0011` (`871a4719fed12d47c45fe43ed95b95bf140eba14`, Apache-2.0, adapted from `MiaAI-Lab`).
- **Track B Patch Series (`1a3913458..2989cc40d`, exported to `patches/m4_trackb/`):** `ef409d3bc..2989cc40d` (7 commits).
- **Models & Drafter:** `Qwen/Qwen4-35B-A3B-FP8` (`4d35041fcd017a5608bd83bb65388757919d029c`, Apache-2.0) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, following `z-lab/dflash` MIT).
- **Frontier Contributors:** `Astra 6.2`, `Gemini 4 Neon`, `Opus 5.5`, `Grok 4.7`.
- **Precision Safeguards:** **`C11`** (`F32` GDN recurrent state) and **`C15`** (exact 512-block `BF16` QSA indexer `ikc + pooled`) preserved.
- **Control A Image (`sm_121`):** `tensorfold-qwen4:trackb-base-sm121` (`sha256:f11e7f8d6ae05f8ea51ab2c6f85ed48ac34f9f43ba60077487c1ac6110b31b9e`).
- **Candidate B Image (`sm_121`):** `tensorfold-qwen4:trackb-tb2-sm121` (`sha256:882ef9378ecf`, branch `trackb-climb` @ `2989cc40d`).

---

## 2. Swapped-Host 4-Leg A-B-B-A Results (`A1 -> B1 -> B2 -> A2`, `1x C1` FIRST)

All 4 legs used fresh container restarts (`--context 524288 --parallel 4 --kv-cache fp8 --drafter /models/draft`, `PROMPT_CACHE_GIB=4`, `TENSORFOLD_MEMORY_RESERVE_GIB=2`) across `spark-1` (`A1`, `B2`) and `spark-2` (`B1`, `A2`).

| Metric (`1x C1` First) | `A1` (`spark-1`) | `A2` (`spark-2`) | **Control A Geomean** | `B1` (`spark-2`) | `B2` (`spark-1`) | **Candidate B Geomean** | **Delta (`B vs A`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1x` (`C1`) `climb_bench` (tok/s)** | 56.33 | 55.28 | **55.80** | 65.20 | 66.51 | **65.85** | **+18.01%** |
| **`1x` (`C1`) `bench_streams` Code (tok/s)** | 49.8 (50.1/s) | 49.0 (49.2/s) | **49.40** | 54.3 (54.6/s) | 55.7 (56.0/s) | **55.00** | **+11.33%** |
| **`1x` (`C1`) `bench_streams` Prose (tok/s)** | 48.4 (48.6/s) | 47.4 (47.6/s) | **47.90** | 52.0 (52.3/s) | 53.2 (53.5/s) | **52.60** | **+9.81%** |
| **`1x` `bench.py` Code Greedy (tok/s)** | 48.2 | 49.2 | **48.70** | 54.5 | 54.2 | **54.35** | **+11.61%** |
| **`1x` `bench.py` Chat Sampled (tok/s)** | 47.3 | 47.4 | **47.35** | 49.1 | 54.1 | **51.54** | **+8.85%** |
| **`1x` `cold_16k_decode` (tok/s)** | 45.01 | 47.18 | **46.08** | 52.96 | 53.43 | **53.19** | **+15.43%** |
| **`C2` `climb_bench` (tok/s)** | 88.35 | 85.98 | **87.16** | 94.93 | 95.04 | **94.98** | **+8.98%** |
| **`C2` `bench_streams` Code (tok/s)** | 93.9 | 92.2 | **93.05** | 103.4 | 106.1 | **104.74** | **+12.57%** |
| **`C2` `bench_streams` Prose (tok/s)** | 92.2 | 90.5 | **91.35** | 101.8 | 103.6 | **102.70** | **+12.43%** |
| **`C3` `climb_bench` (tok/s)** | 114.06 | 113.12 | **113.59** | 119.83 | 121.85 | **120.84** | **+6.38%** |
| **`S1` `climb_bench` (tok/s)** | 52.67 | 51.74 | **52.20** | 53.82 | 53.97 | **53.89** | **+3.24%** |
| **`S2` `climb_bench` (tok/s)** | 64.39 | 63.89 | **64.14** | 65.39 | 66.02 | **65.70** | **+2.44%** |
| **`DEC_GEO` `climb_bench` (tok/s)** | 71.93 | 70.79 | **71.36** | 76.44 | 77.21 | **76.82** | **+7.66%** |
| **`C4` `bench_streams` Code (tok/s)** | 172.7 | 171.4 | **172.05** | 191.9 | 196.4 | **194.14** | **+12.84%** |
| **`C4` `bench_streams` Prose (tok/s)** | 171.4 | 168.2 | **169.79** | 185.7 | 189.3 | **187.49** | **+10.42%** |
| **`PF4k` `bench_streams` (tok/s)** | 4,384 | 4,384 | **4,384.00** | 4,339 | 4,403 | **4,370.88** | -0.30% |
| **`PF8k` `bench_streams` (tok/s)** | 4,468 | 4,426 | **4,446.95** | 4,432 | 4,495 | **4,463.39** | +0.37% |
| **`PF16k` `bench_streams` (tok/s)** | 4,392 | 4,397 | **4,394.50** | 4,418 | 4,256 | **4,336.24** | -1.33% |
| **`PF32k` `bench_streams` (tok/s)** | 4,364 | 4,354 | **4,359.00** | 4,389 | 4,441 | **4,414.92** | +1.28% |
| **`PF64k` `bench_streams` (tok/s)** | 4,122 | 4,253 | **4,186.99** | 4,292 | 4,340 | **4,315.93** | **+3.08%** |
| **`PF128k` `bench_streams` (tok/s)** | 3,856 | 4,010 | **3,932.25** | 4,058 | 4,011 | **4,034.43** | **+2.60%** |
| **`PF256k` `bench_streams` (tok/s)** | 3,484 | 3,572 | **3,527.73** | 3,636 | 3,598 | **3,616.95** | **+2.53%** |

---

## 3. Full Candidate B Certification (`trackb-tb2-sm121` @ `2989cc40d`)

### 3.1 Bit-Exactness & Quality
- **`tools/exact.py`:** **PASS (`6/6`)** — `568` drafts accepted, bit-identical SHAs to BF16 across `serial`, `nodraft`, and `conc`.
- **`tools/exact.py --pad 3072`:** **PASS (`6/6`)** — `525` drafts accepted, bit-identical SHAs to BF16 across `serial`, `nodraft`, and `conc`.
- **`scripts/eval_hard20.py`:** **`Math = 10/10 (100.0%)`**, **`Code = 5/5 (100.0%)`**, **`Hard-20 = 19/20 (95.0%)`** (`C6_lru_ttl_cache` only miss, identical to BF16 Control A baseline).
- **`local-ai-lab-notebook/eval_suite.py`:** **`Math = 9/10 (90.0%)`**, **`Code = 5/5 (100.0%)`**, `Tok/Solve = 515.2`, `1x = 52.3`, `3x = 115.5`, `PF16k = 4,441`.
  - *Note:* `eval_suite.py` does not pass `enable_thinking: false`; `Math 05/10` (`3x + 7y = 53`) hits the `max_tokens=1024` reasoning cap identically on both Control A (`trackb-base-sm121`: `1024` tokens, `1004` reasoning, `finish=length`) and Candidate B (`1024` tokens). With `enable_thinking=False`, Candidate B scores `9/10` Math (`got=30` on `3x+7y=53`) and `5/5` Code.

### 3.2 Agentic Copy Bench (`scripts/agentic_copy_bench.py`)
- **`GEO_ALL = 143.1` tok/s** (`+86.1%` vs Stage 0 `76.9`), **`GEO_RAW = 124.9` tok/s**, **`GEO_JSON = 164.1` tok/s** (`+161.7%` vs Stage 0 `62.7`), **`AGG = 145.8` tok/s** (`2,410` tokens in `16.53 s`).
- Breakdown: `code_refactor = 186.5`, `edit_file_json = 165.1`, `write_file_json = 163.1`, `diff_patch = 83.5`.

### 3.3 Long-Context Needles (`1M x C4` `--kv-cache fp8`)
Launched with `--context 1048576 --parallel 4 --kv-cache fp8 --drafter /models/draft`, verifying automatic `GPU-direct FP8 PLE AUTO-OFF (free 67.90 GiB - needed 54.55 GiB < 21.07 GiB); using host pread` fallback:

| Target Size | Prompt Tokens | Prefill Speed | Decode Speed | Total Time | Passphrase Found |
|---|---:|---:|---:|---:|---|
| `135k` | 135,279 | 3,999.78 tok/s | 37.49 tok/s | 34.10 s | **PASS** (`gilded-prism-4557`) |
| `262k` | 262,556 | 3,584.08 tok/s | 30.86 tok/s | 73.68 s | **PASS** (`gilded-prism-4557`) |
| `500k` | 501,121 | 2,973.27 tok/s | 24.08 tok/s | 169.27 s | **PASS** (`gilded-prism-4557`) |
| `900k` | 901,894 | 2,198.34 tok/s | 19.46 tok/s | 411.01 s | **PASS** (`gilded-prism-4557`) |
| `980k` (~1M) | 982,038 | 2,115.88 tok/s | 18.23 tok/s | 464.96 s | **PASS** (`gilded-prism-4557`) |

### 3.4 Static Checks, Kernel Spill Audit & `compute-sanitizer`
- **`tools/pr_check.py --base 871a4719fed12d47c45fe43ed95b95bf140eba14`:** **`0 error(s), 4 warning(s)`** (`lean 168 vs 173`, `0` new; import cycle edges `63 vs 63`, `0` new; cross-family edges `11 vs 11`, `0` new).
- **`cuobjdump --dump-resource-usage` (`sm_121a`):** **`LOCAL:0` across all `260/260` kernels** across all 11 Track B `.fatbin` files (`flashnext_attn`, `flashnext_batch`, `flashnext_dflash`, `flashnext_gdn`, `flashnext_hc`, `flashnext_hcn`, `flashnext_mtp`, `fp8_experts`, `qmmf`, `route_rows`, `sample`).
- **7-SM `nvcc -Xptxas=-v` (`sm_80a..sm_121a`):** **`0/0/0 B` stack/spills** on all Track B modified kernels (`fn_hc_writeback_norm_moe`, `fn_hc_dense_mix8_clean`, `fn_qsa_scores_4x4*`, `fn_gdn_fused`, `fn_gdn_fused_sv2`, `fn_ple_gather`, `fn_head_rerank_top64`, `fp8_expert_kernel_lb1`, `plan_rank`, `plan_rank_rows`; `fn_gdn_fused_late` `0/0/0` on `sm_80a..sm_89a, sm_100a..sm_121a` and `128 B` stack / `0` spills on `sm_90a`).
- **`compute-sanitizer --tool memcheck --error-exitcode 1`:** **`ERROR SUMMARY: 0 errors`** under `TF_FLASHNEXT_HEAD_FP8=1 TF_FLASHNEXT_HEAD_RERANK=1 TF_FLASHNEXT_PLE_GPU=auto` on `prompt=187` (`1,683 > 1,024` pairs) + DFlash2 decode, plus `0` errors across `3 -> 130 -> 131 -> 158 -> 433 -> 1,147 -> 2,802` token prompts and `C=4` concurrent decode.

---

## 4. Server Hygiene Summary
- **`spark-1` `df -h /`:** `469G used / 916G total (54% used, 400G avail)` (`0` stopped containers, `0` dangling images).
- **`spark-2` `df -h /`:** `282G used / 916G total (33% used, 588G avail)` (`0` stopped containers, `0` build cache).
- Both `tensorfold-qwen4:trackb-base-sm121` and `tensorfold-qwen4:trackb-tb2-sm121`, all `inkling2-small-tf` restore images (`spark-r11`, `tp4-29b5f93`), and all protected containers preserved untouched.
