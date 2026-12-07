# Frontier Phase 2 (`M-FP2-B5-SM121`) Swapped-Host A-B-B-A Report (`sm_121`)

Paired, swapped-host 4-leg `A-B-B-A` benchmark of **`M-FP2-B5-SM121`** (`tensorfold-qwen4:fp2-b5-sm121`, commit `510e67aec` over `2838b8829`) vs the Batch 4 baseline (`tensorfold-qwen4:fp2-b4-sm121`, commit `dc5665024`) on dual DGX Spark (`spark-1` and `spark-2`, `sm_121`).

Promoted Batch 5 changes:
- **`DFLASH2_FP8=1` + `PARITY=1` + `uint4`/512-th `head_rerank` + `RollbackKey` parity** (`2838b8829`)
- **`Opus W10-D02` (`TF_FLASHNEXT_DRAFTER_BIAS=1`) with live `noteVerify`/`restart()` slot-bias fix** (`510e67aec`, restoring slot bias preservation across verify rounds and clean reset on slot reuse)

## Primary Result (`1x C1` Single-Stream Decode First)

| Benchmark | A1 (`spark-2`) | A2 (`spark-1`) | Control A Geomean | B1 (`spark-1`) | B2 (`spark-2`) | Candidate B Geomean | Delta (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`climb_bench` `1x C1` (tok/s)** | **67.50** | **68.46** | **67.98** | **68.49** | **68.18** | **68.33** | **`+0.52%`** |
| `bench_streams` `1x C1` prose (per-stream) | 52.0 | 54.7 | 53.33 | 54.0 | 55.1 | 54.55 | `+2.28%` |
| `bench_streams` `1x C1` code (per-stream) | 53.1 | 56.0 | 54.53 | 53.6 | 54.7 | 54.15 | `-0.70%` |
| `climb_bench` `S1` (1x prose, tok/s) | 56.34 | 57.38 | 56.86 | 57.84 | 57.56 | 57.70 | `+1.48%` |
| `cold_16k_decode` (1x, tok/s) | 48.85 | 53.41 | 51.08 | 45.55 | 45.13 | 45.34 | `-11.24%` |

*(Cumulative Batch 4 + Batch 5 `1x C1 climb_bench` lift over M4 Track B `2989cc40d` `65.79` tok/s: `+3.86%`.)*

## Concurrency, Long-Context Decode, Prefill & Agentic Copy (`A-B-B-A`)

| Benchmark | A1 (`spark-2`) | A2 (`spark-1`) | Control A Geomean | B1 (`spark-1`) | B2 (`spark-2`) | Candidate B Geomean | Delta (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `climb_bench` `S2` (tok/s) | 65.82 | 67.05 | 66.43 | 66.54 | 66.19 | 66.36 | `-0.10%` |
| `climb_bench` `C2` (2x total, tok/s) | 93.21 | 94.77 | 93.99 | 99.62 | 98.74 | 99.18 | **`+5.52%`** |
| `climb_bench` `C3` (3x total, tok/s) | 118.82 | 118.49 | 118.65 | 123.61 | 123.64 | 123.62 | **`+4.19%`** |
| `climb_bench` `DEC_GEO` | 77.37 | 78.38 | 77.87 | 79.85 | 79.48 | 79.66 | **`+2.30%`** |
| `bench_streams` `2x` prose total | 100.5 | 105.9 | 103.16 | 106.0 | 106.8 | 106.40 | `+3.14%` |
| `bench_streams` `2x` code total | 101.4 | 107.0 | 104.16 | 102.8 | 104.6 | 103.70 | `-0.45%` |
| `bench_streams` `4x` prose total | 181.0 | 188.6 | 184.76 | 193.4 | 194.8 | 194.10 | `+5.05%` |
| `bench_streams` `4x` code total | 189.0 | 198.9 | 193.89 | 194.7 | 197.2 | 195.95 | `+1.06%` |
| `climb_bench` PF `16k` | 4502.12 | 4518.04 | 4510.07 | 4524.18 | 4493.63 | 4508.88 | `-0.03%` |
| `climb_bench` PF `32k` | 4477.05 | 4514.85 | 4495.91 | 4389.18 | 4488.04 | 4438.33 | `-1.28%` |
| `climb_bench` PF `64k` | 4367.87 | 4452.18 | 4409.82 | 4306.41 | 4394.20 | 4350.08 | `-1.35%` |
| `climb_bench` PF `131k` | 3953.18 | 4072.55 | 4012.42 | 4047.23 | 4145.86 | 4096.25 | `+2.09%` |
| `agentic_copy_bench` `GEO_ALL` | 135.6 | 142.7 | 139.10 | 137.1 | 141.4 | 139.23 | `+0.09%` |
| `agentic_copy_bench` `GEO_RAW` | 118.0 | 124.5 | 121.21 | 119.8 | 123.1 | 121.44 | `+0.19%` |
| `agentic_copy_bench` `GEO_JSON` | 155.8 | 163.5 | 159.60 | 156.9 | 162.3 | 159.58 | `-0.02%` |
| `agentic_copy_bench` `AGG` | 138.0 | 145.1 | 141.51 | 139.8 | 144.1 | 141.93 | `+0.30%` |

## `Opus W10-D02` (`TF_FLASHNEXT_DRAFTER_BIAS=1`) Live Fix & A/B Proof

- **Bug fixed (`510e67aec`)**: `cuda_dflash.zig` (`Drafter.noteVerify`) previously reassigned `s.* = .{ ... }`, wiping `last_pos`/`last_len`/`last_drafts`/`bias_id`/`bias_val` on every verify round (`0/120` draft diffs). Updated `noteVerify` to preserve bias state and `restart()` to clear it on slot reuse.
- **Draft-token diff proof (`TF_FLASHNEXT_DFLASH2_LOG=120`)**: `106/152` draft-token differences (`129/152` total round diffs, first diff at round `11`) between `TF_FLASHNEXT_DRAFTER_BIAS=0` and `=1`.
- **Direct A/B (`spark-1`, `tensorfold-qwen4:fp2-b5-p1fix-sm121`)**:
  - `=0`: **`1x C1 = 68.99`**, `C2 = 97.38`, `C3 = 121.34`, `S1 = 60.43`, `S2 = 67.90`, `DEC_GEO = 80.33`
  - `=1`: **`1x C1 = 69.05`** (`+0.09%`), `C2 = 100.51`, `C3 = 124.27`, `S1 = 58.22`, `S2 = 66.87`, `DEC_GEO = 80.39`, `exact 6/6 (572)` + `--pad 3072 6/6 (523)` (`0` flips), `Hard-20 = 19/20` (`Math 10/10, Code 5/5`) -> **KEPT**.

## Quality, Determinism, Long-Context Needles & Safety Gates

- **Pinned output bit-exactness (`C1_SHA`)**: `efed6c0bdc46` on all 4 legs (`A1`, `B1`, `B2`, `A2`) — zero flips.
- **`exact.py` (`B1` on `spark-1` & `B2` on `spark-2`)**: `6/6 PASS (572 accepted)` unpadded + `--pad 3072`: `6/6 PASS (523 accepted)` (`serial == nodraft == conc`).
- **`eval_hard20.py` (`B1` & `B2`)**: `Math = 10/10 (100.0%)`, `Code = 5/5 (100.0%)`, **`Hard-20 = 19/20 (95.0%)`** (only baseline `C6_lru_ttl_cache` misses).
- **`needle_bench.py` (`B1` on `spark-1`)**: `135k` (`135,279` tok, prefill `35.53s` / `3807.03` tok/s, decode `34.91` tok/s) -> **PASS** (`gilded-prism-4557`); `262k` (`262,556` tok, prefill `75.84s` / `3461.69` tok/s, decode `25.73` tok/s) -> **PASS** (`gilded-prism-4557`).
- **`pr_check.py`, `lean_check.py` & Zig unit tests**: `python3 tools/pr_check.py --base dc5665024` -> `0 error(s), 3 warning(s)` (`13` changed files, `lean 168 vs 168`, `0` new); `lean_check.py` -> `0` new; all 4 Zig host unit test suites (`test-environment-host`, `test-flashnext-dflash-host`, `test-flashnext-window-host`, `test-flashnext-rank-graphs-host`) PASS; local `pytest tests/` (`127 passed, 1 skipped`) + `e2e_runner.py --mock-server` PASS.
- **7-SM `ptxas -v` spill check (`sm_80, sm_86, sm_89, sm_90, sm_100a, sm_120a, sm_121a`)**: `fn_head_rerank_top64` -> `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on all 7 SMs.
- **`compute-sanitizer --tool memcheck`**: `--target-processes all --error-exitcode 1` (`S=1` + `C=4`) -> **`ERROR SUMMARY: 0 errors`**, exit `0`.

## Killed & Deferred Batch 5 Candidates (`1x C1` First)

| Candidate | Phase | `1x C1` | `Hard-20` | `exact` | Verdict & Reason |
|---|---|---:|---:|---|---|
| `W12-NEON-07` (Speed-Fixed `P1-B0` Rescue) | Phase 2 (`<10m`) | `80.75` (`+16.94%`) | `16/20` | `6/6+6/6` | **KILL**: Vectorized `uint4` row-looped `fn_out_comp_b` + `fn_out_comp_a_col64` (`0/0/0 B` spills) hit `80.75` (`DEC_GEO=86.88`), but `Hard-20 = 16/20` (`P02, C2, C4, C6` miss) missed `>= 19/20` gate; scratch branch/image deleted. |
| `W12-NEON-10` Stage A (`V_hot` `NVFP4`, `4096`/`8192`) | Pre-Gate B | — | — | — | **KILL**: Offline `tau` sim measured `Delta_net = +1.17%..+2.60%` (`< +3.0%` hard gate); `0` GPU time. |
| `Opus W12-P02` `TF_CUDA_SCHED=blocking` | Pre-Gate C | `65.19` (`-5.40%`) | — | `6/6` | **KILL**: Regressed `1x C1` by `-5.40%` despite `+2.76%` `PF16k`. |
| `Opus W12-P02` `TF_CUDA_SCHED=yield` | Pre-Gate C | `68.59` (`-0.46%`) | — | — | **NOTE / DEFER**: Existing native prefill flag lifted `PF16k` `+3.20%` (`4,581.88`) with `-0.46%` `1x C1`; kept default `auto` to protect `1x C1`. |
| `W11-NEON-12` LPT, `W10-NEON-12` wavefront, `W9-NEON-11`, `W8A8 fp8_experts`, `W8 GITTINS_BUCKET=1..3` | Cross-platform | — | — | — | **KILL**: Falsified empirically on `sm_120`; `0` Spark GPU time. |

## Patch & Server Hygiene

- **Exported patches (`patches/frontier_p2_sm121_b5/`)**: `0001-flashnext-fp2-b5-p1-port-DFLASH2_FP8-1-PARITY-1-uint.patch` and `0002-flashnext-fp2-b5-preserve-DFlash2-slot-bias-across-n.patch` (pure LF, author `Zach Reichert <ZReich@users.noreply.github.com>`), plus `CREDITS.md` and `README.md`.
- **Server hygiene**: All scratch tags (`fp2-b5-p1-sm121`, `fp2-b5-p1fix-sm121`, `fp2-b5-w12neon07-sm121`) and exited containers pruned on both Sparks; `spark-1`: `466G used / 404G avail (54%)`, `spark-2`: `285G used / 585G avail (33%)`.
