# M4 Track B Fast Baseline (`flashnext` + `DFlash2`, `sm_121`, 48 SMs)

**ID:** `BASE-QWEN4-FLASHNEXT-DFLASH2-SM121`
**Date:** 2026-12-06T04:55:00Z
**Hardware:** NVIDIA DGX Spark GB10 (`sm_121`, 48 SMs, 24.0 MiB L2, 273 GB/s LPDDR5X, 121.6 GiB UMA) on `spark-1` & `spark-2`

## Attribution & Provenance
- **Engine:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`3d0b1b5043a04b595c9ec5241af0f731054613df`, Apache-2.0 / pre-0.6.0 MIT; `LICENSE`, `LICENSES/MIT.txt`, `NOTICE`, and `THIRD_PARTY_NOTICES.md` preserved) + cherry-picked fixes up to `831997cab` (`sample_topk_rows.cuh` + `sample.zig`, `reply_stops.zig` + incremental stream scan fixes).
- **Patch Stack:** [`devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) `patches/0001..0011` (Apache-2.0, adapted from `MiaAI-Lab`).
- **Models:** `Qwen/Qwen4-35B-A3B-FP8` (`4d35041fcd017a5608bd83bb65388757919d029c`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, following `z-lab/dflash` MIT).
- **Frontier Contributors:** `Astra 6.2`, `Gemini 4 Neon`, `Opus 5.5`, `Grok 4.7`.
- **Docker Image (`sm_121`):** `tensorfold-qwen4:trackb-base-sm121` (`sha256:f11e7f8d6ae05f8ea51ab2c6f85ed48ac34f9f43ba60077487c1ac6110b31b9e`), identical SHA on both `spark-1` and `spark-2` (transferred over dual 200 GbE link).

## Build & Safety Verification
- `pr_check.py --base <post-0011>`: **0 error(s)**, 0 new `lean_check.py` violations (173 vs 173), 0 new import cycles, 0 new cross-family edges.
- `cuobjdump --dump-resource-usage`: **`LOCAL:0` (0 B register spills)** across all 247 kernels in 11 Track B `.fatbin` files.
- `nvcc -Xptxas=-v -arch=sm_121a`: 0 B stack / 0 B spill stores / 0 B spill loads across `fp8_experts.cu`, `flashnext_gdn.cu`, `flashnext_hcn.cu`, `flashnext_mtp.cu`, `route_rows.cu`, `tf_topk_merge_rows`, and 0 B spills across `flashnext_batch.cu`, `flashnext_dflash.cu`, `flashnext_attn.cu`. (`fn_hc_writeback_norm_moe` upstream shows 8B/8B/4B — targeted by `TB-1`.)
- `C11` (`F32` GDN recurrent state) and `C15` (exact 512-block `BF16` QSA indexer) preserved.

## Serving Configuration (`TP=1`, `spark-1` port 8888)
- `--context 1048576 --parallel 4 --kv-cache fp8 --drafter /models/draft --thinking`
- `TF_FLASHNEXT_PLE_IO=pread`, `TF_FLASHNEXT_DFLASH2_TAP=mean`, `TF_FLASHNEXT_DRAFT_CONFIDENCE=0.7`, `TF_FLASHNEXT_DRAFT_EDGE=1`, `TF_FLASHNEXT_DFLASH_GRAPH=1`, `TF_FLASHNEXT_ATTN_LANES=1`, `TF_FLASHNEXT_WINDOW_GRAPH=1`
- Memory reserve note: `PROMPT_CACHE_GIB=4`, `TENSORFOLD_MEMORY_RESERVE_GIB=2` used on `spark-1` so `4 x 1M` FP8 KV streams (`54.55 GiB`) fit in the `55.4 GiB` available CUDA budget alongside the protected `spark-voice` container (`4.31 GiB` UMA).

## Baseline Results

### 1. Determinism & Exactness
- `tools/exact.py`: **PASS (6/6)**, 509 drafts accepted, identical text + token SHAs across `serial`, `nodraft`, and `conc`.
- `tools/exact.py --pad 3072`: **PASS (6/6)**, 477 drafts accepted, identical text + token SHAs across `serial`, `nodraft`, and `conc`.

### 2. Multi-Stream Decode (`tools/bench_streams.py --streams 1,2,4 --reps 3`)
| Workload | 1 Stream | 2 Streams | 4 Streams |
|---|---:|---:|---:|
| Prose | 48.1 tok/s (48.3/s) | 90.6 tok/s (45.7/s) | **167.2 tok/s** (42.5/s) |
| Code | 48.3 tok/s (48.5/s) | 91.9 tok/s (46.3/s) | **170.9 tok/s** (43.4/s) |

### 3. Cold Prefill & Solo Decode (`tools/bench_streams.py` & `tools/bench.py`)
- `bench_streams.py` cold prefill:
  - 4k (`3,981` tok): **4,291 tok/s** (`0.93 s`)
  - 8k (`7,901` tok): **4,284 tok/s** (`1.84 s`)
  - 16k (`15,752` tok): **4,426 tok/s** (`3.56 s`)
  - 32k (`31,464` tok): **4,295 tok/s** (`7.32 s`)
  - 63k (`62,862` tok): **4,145 tok/s** (`15.16 s`)
  - 126k (`125,659` tok): **3,928 tok/s** (`31.98 s`)
  - 251k (`251,318` tok): **3,498 tok/s** (`71.84 s`)
- `bench.py`: 6k `4,218`, 12k `4,263`, 25k `4,264`, 50k `4,188`, 100k `3,997 tok/s`; solo code greedy **47.9 tok/s**, chat sampled **46.3 tok/s**.
- Fresh 16k cold decode (`15,764` prompt, `256` output): **45.85 tok/s** (`3.74 s` prefill).

### 4. Quality & Agentic Copy
- `scripts/eval_hard20.py`: **Math 10/10 (100.0%)**, **Code 5/5 (100.0%)**, **Hard-20 19/20 (95.0%)** (`12/12` Hard20-Math + `7/8` Hard20-Code; only `C6_lru_ttl_cache` missed).
- `scripts/agentic_copy_bench.py`: **GEO_ALL = 76.9 tok/s** | **GEO_RAW = 94.3** | **GEO_JSON = 62.7** | **AGG = 71.3** (`code_refactor: 167.0`, `edit_file_json: 78.4`, `write_file_json: 50.2`, `diff_patch: 53.2`). Note: `JSON-DUAL-SAM16` + `DIFF-MIRROR` are not yet wired into `flashnext` (queued for `TB-1`).

### 5. Long-Context Needles (`scripts/needle_bench.py`)
| Size | Prompt Tokens | Prefill Speed | Decode Speed | Total Time | Result |
|---|---:|---:|---:|---:|---|
| 135k | 135,279 | 3,925.30 tok/s | 34.07 tok/s | 34.8 s | **PASS** |
| 262k | 262,556 | 3,506.00 tok/s | 31.61 tok/s | 75.3 s | **PASS** |
| 500k | 501,121 | 2,955.85 tok/s | 24.01 tok/s | 170.1 s | **PASS** |

### 6. DFlash2 Telemetry & Built-In Profiler Snapshot
- Aggregate DFlash2 across 147 drafted requests: `37,031` tokens in `15,139` rounds (**2.45 tokens/round**), `21,851 / 30,851` accepted (**70.8%**).
- Separate `TF_FLASHNEXT_PROFILE=1` + `TF_FLASHNEXT_DFLASH2_PROF=1` snapshot (not active during baseline runs):
  - 2-row verify step: `~30.3 ms` target forward + `6.95 ms` DFlash2 (`ingest 0.28`, `tables 0.01`, `block 6.63`, `select 0.03 ms`).
  - 3,072-row prefill chunk: `639.1 ms` GPU forward + `15.1 ms` host `pread` PLE gather (`2.4%`).
  - Note: `TF_KPROF=1` is not yet ported into upstream `flashnext` (`3d0b1b50`); kernel-level `TF_KPROF` breakdown (`qsa`, `hc`, `gdn`, `moe`, `ple`, `dflash`) is flagged for `TB-1`.

## Disk Headroom After Hygiene
- `spark-1`: `411G` free (`53%` used of `916G`)
- `spark-2`: `642G` free (`27%` used of `916G`)
