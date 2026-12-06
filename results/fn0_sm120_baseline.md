# FN-0 Fast Baseline Report — `flashnext` + `DFlash2` on `sm_120` (`<= 300.00 W`)

**Hardware:** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, 188 SMs, 95.59 GiB GDDR7, `300.00 W` TDP cap, `TP=1` GPU 0)  
**Image / Branch / Commit:** `tensorfold-qwen4:fn-sm120-base` (`qwen4-flashnext-m3` @ `fffd1b7f4a85`)  
**Build Flags:** `-Dsm=120 -Dnative-fp-decode=true -Doptimize=fast` (256 `F2FP.BF16.E4M3.UNPACK_B` SASS instructions verified in `fp8_experts.fatbin` for `sm_120a`, `0 B` spills)

## Upstream Attribution & Credits
- **TensorFold Engine (`ashhart/TensorFold`, Apache-2.0; pre-0.6.0 code MIT):** Core Zig inference runtime (`tensorfold-native`), `flashnext` CUDA/Zig architecture, `Fp8Experts`, `qmmf`, and `DFlash2` engine infrastructure by Ash Hart and the TensorFold contributors (`https://github.com/ashhart/TensorFold`, pinned commit `3d0b1b5043a04b595c9ec5241af0f731054613df`).
- **Qwen4-35B-A3B-FP8 Flash Next Recipe (`devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, Apache-2.0, adapted from `MiaAI-Lab`):** `patches/0001..0011` admitting official `Qwen/Qwen4-35B-A3B-FP8` block-FP8 checkpoints, `1M`-context FP8 KV cache, native `DFlash2` CUDA graphs, and Blackwell vectorized FP8 MoE experts (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, adapted from `MiaAI-Lab` DGX Spark TensorFold recipes and `z-lab/dflash` MIT).
- **DFlash2 Draft Model (`RadixArk/Qwen4-35B-A3B-Dflash2`):** Unmodified 5-layer causal block-diffusion drafter weights used at pinned HuggingFace revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`).

---

## 1. Decode & Prefill Throughput (`scripts/climb_bench_sm120.py`, `TF_KPROF=0`)

Launched with `--context 262144 --parallel 4 --max-tokens 32768 --kv-cache fp8 --drafter /models/draft --prompt-cache-gib 8`, `TENSORFOLD_MEMORY_RESERVE_GIB=4`, `TF_FLASHNEXT_PLE_IO=pread`, `TF_FLASHNEXT_WARM_AHEAD=1`.

| Metric | `FN-0` Plain (`draft=false`) | `FN-0` `DFlash2` (Default) | `DFlash2` Speedup | Legacy `M3-R2` (`d64efb450`) | `FN-0` vs `M3-R2` |
|---|---:|---:|---:|---:|---:|
| `C1` (1x Greedy Code) | 121.83 tok/s | **226.11 tok/s** | 1.86x | 82.45 tok/s | **2.74x** |
| `C2` (2x Greedy Code) | 231.24 tok/s | **382.89 tok/s** | 1.66x | 144.53 tok/s | **2.65x** |
| `C3` (3x Greedy Code) | 329.00 tok/s | **516.31 tok/s** | 1.57x | 181.52 tok/s | **2.84x** |
| `S1` (1x Sampled T=0.7) | 121.34 tok/s | **209.85 tok/s** | 1.73x | 85.77 tok/s | **2.45x** |
| `S2` (2x Sampled T=0.7) | 228.14 tok/s | **274.79 tok/s** | 1.20x | 136.08 tok/s | **2.02x** |
| `DEC_GEO` | 191.36 tok/s | **303.56 tok/s** | 1.59x | 120.34 tok/s | **2.52x** |
| `PF16k` Uncached | — | **12571.04 tok/s** | — | 2,428.38 tok/s | **5.18x** |
| `PF32k` Uncached | 12154.66 tok/s | **12588.39 tok/s** | 1.04x | 2,443.41 tok/s | **5.15x** |
| `PF64k` Uncached | — | **12137.06 tok/s** | — | 2,439.64 tok/s | **4.97x** |
| `PF131k` Uncached | — | **11368.52 tok/s** | — | 2,413.99 tok/s | **4.71x** |

- **Bit-exact `C1_SHA`:** `efed6c0bdc46` across all 3 `DFlash2` reps AND `plain` (`draft=false`).

---

## 2. Agentic Coding Copy Benchmark (`scripts/agentic_copy_bench.py`, `reps=2`)

| Metric | `FN-0` `DFlash2` | Legacy `M3-R2` | Ratio |
|---|---:|---:|---:|
| `GEO_ALL` | **317.0 tok/s** | 135.6 tok/s | **2.34x** |
| `GEO_RAW` | **391.7 tok/s** | 159.7 tok/s | **2.45x** |
| `GEO_JSON` | **256.5 tok/s** | 115.1 tok/s | **2.23x** |
| `AGG` | **291.8 tok/s** | 127.75 tok/s | **2.28x** |

Category breakdown: `code_refactor = 714.5` (`code_refactor_py = 780.3 tok/s`!), `edit_file_json = 323.7`, `write_file_json = 203.3`, `diff_patch = 214.8` (before porting `JSON-DUAL-SAM16` + `DIFF-MIRROR`).

---

## 3. Quality, Exactness, Long Context, VRAM & Power

- **Math / Code / Hard-20 (`eval_hard20.py`):** **Math 10/10 (100.0%)**, **Code 5/5 (100.0%)**, **Hard-20 19/20 (95.0%)** (`12/12` Hard20-Math incl. `P02=212`; `7/8` Hard20-Code, `C6_lru_ttl_cache` failed).
- **Exactness (`EXACT_SMOKE` on `receipt_prompts.json`):** **0/4 flips** across `cold_plain == cold_draft == warm_draft == s4_concurrent_draft` and `seed_control` differs.
- **HTTP Endpoints:** `/health` ok, `tool_choice` PASS (`get_weather`), `json_schema` PASS (`{"answer": 42, "unit": "ms"}`).
- **Needles (`--context 1048576 --parallel 2`):** **135k PASS** (`11,188.60 tok/s` PF, `129.09 tok/s` dec, `gilded-prism-4557`) and **262k PASS** (`10,012.47 tok/s` PF, `100.07 tok/s` dec, `gilded-prism-4557`).
- **VRAM & Power (NVML):** `256K x 4` peak VRAM = **47.13 GiB** / 95.59 GiB (avg **243.84 W**, cap `300.00 W`, transient max 303.33 W); `1M x 2` peak VRAM = **45.7 GiB** / 95.59 GiB (avg **161.57 W**).
