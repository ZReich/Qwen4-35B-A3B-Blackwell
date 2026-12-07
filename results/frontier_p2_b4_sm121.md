# Frontier Phase 2 (`M-FP2-B4-SM121`) Swapped-Host A-B-B-A Report (`sm_121`)

Paired, swapped-host 4-leg `A-B-B-A` benchmark of **`W6-Z01` (`SLOT-TILT`)** (`tensorfold-qwen4:fp2-b4-sm121`, commit `dc5665024`) vs the M4 Track B baseline (`tensorfold-qwen4:trackb-tb2-sm121`, commit `2989cc40d`) on dual DGX Spark (`spark-1` and `spark-2`, `sm_121`).

## Primary Result (`1x C1` Single-Stream Decode First)

| Benchmark | A1 (`spark-2`) | A2 (`spark-1`) | Control A Geomean | B1 (`spark-1`) | B2 (`spark-2`) | Candidate B Geomean | Delta (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`climb_bench` `1x C1` (tok/s)** | **65.06** | **66.52** | **65.79** | **68.32** | **67.31** | **67.81** | **`+3.08%`** |
| `bench_streams` `1x C1` code (per-stream) | 54.5 | 55.9 | 55.20 | 56.0 | 55.0 | 55.50 | `+0.55%` |
| `bench_streams` `1x C1` prose (per-stream) | 52.1 | 53.5 | 52.80 | 54.6 | 53.7 | 54.15 | `+2.56%` |
| `climb_bench` `S1` (1x prose, tok/s) | 53.62 | 54.92 | 54.27 | 57.55 | 56.30 | 56.92 | `+4.89%` |
| `cold_16k_decode` (1x, tok/s) | 45.30 | 45.19 | 45.25 | 43.68 | 41.61 | 42.63 | `-5.78%` |

## Concurrency, Long-Context Decode, Prefill & Agentic Copy (`A-B-B-A`)

| Benchmark | A1 (`spark-2`) | A2 (`spark-1`) | Control A Geomean | B1 (`spark-1`) | B2 (`spark-2`) | Candidate B Geomean | Delta (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `climb_bench` `S2` (tok/s) | 65.20 | 66.72 | 65.96 | 67.29 | 65.76 | 66.52 | `+0.86%` |
| `climb_bench` `C2` (2x total, tok/s) | 94.56 | 97.01 | 95.78 | 94.99 | 93.03 | 94.00 | `-1.85%` |
| `climb_bench` `C3` (3x total, tok/s) | 119.68 | 122.20 | 120.93 | 120.55 | 118.18 | 119.36 | `-1.30%` |
| `climb_bench` `DEC_GEO` | 76.23 | 78.01 | 77.11 | 78.75 | 77.19 | 77.97 | `+1.10%` |
| `bench_streams` `2x` code total | 103.2 | 105.9 | 104.54 | 106.8 | 105.0 | 105.90 | `+1.30%` |
| `bench_streams` `2x` prose total | 101.5 | 104.4 | 102.94 | 106.1 | 103.9 | 104.99 | `+2.00%` |
| `bench_streams` `4x` code total | 191.5 | 196.3 | 193.89 | 198.9 | 195.5 | 197.19 | `+1.71%` |
| `bench_streams` `4x` prose total | 185.2 | 189.1 | 187.14 | 190.9 | 187.6 | 189.24 | `+1.12%` |
| `climb_bench` PF `16k` | 4518.86 | 4454.00 | 4486.31 | 4296.48 | 4496.12 | 4395.17 | `-2.03%` |
| `climb_bench` PF `32k` | 4503.56 | 4485.86 | 4494.70 | 4405.67 | 4501.33 | 4453.24 | `-0.92%` |
| `climb_bench` PF `64k` | 4400.02 | 4445.53 | 4422.72 | 4373.34 | 4396.04 | 4384.68 | `-0.86%` |
| `climb_bench` PF `128k` | 4156.49 | 4230.61 | 4193.39 | 4138.67 | 4147.37 | 4143.02 | `-1.20%` |
| `agentic_copy_bench` `GEO_ALL` | 138.7 | 142.6 | 140.64 | 140.5 | 139.8 | 140.15 | `-0.35%` |
| `agentic_copy_bench` `GEO_JSON` | 159.2 | 163.6 | 161.39 | 160.7 | 160.1 | 160.40 | `-0.61%` |

## Quality, Determinism, Long-Context Needles & Safety Gates

- **Pinned output bit-exactness (`C1_SHA`)**: `efed6c0bdc46` on all 4 legs (`A1`, `B1`, `B2`, `A2`) — zero flips.
- **`exact.py` (`B1` on `spark-1` & `B2` on `spark-2`)**: `6/6 PASS (569 accepted)` unpadded + `--pad 3072`: `6/6 PASS (524 accepted)` (`serial == nodraft == conc`).
- **`eval_hard20.py` (`B1` & `B2`)**: `Math = 10/10 (100.0%)`, `Code = 5/5 (100.0%)`, **`Hard-20 = 19/20 (95.0%)`** (only baseline `C6_lru_ttl_cache` misses).
- **`needle_bench.py` (`B1` on `spark-1`)**: `135k` (`135,279` tok, prefill `34.85s` / `3881.76` tok/s, decode `36.16` tok/s) -> **PASS** (`gilded-prism-4557`); `262k` (`262,556` tok, prefill `75.35s` / `3484.45` tok/s, decode `32.07` tok/s) -> **PASS** (`gilded-prism-4557`).
- **`pr_check.py` & Zig unit tests**: `0 error(s), 4 warning(s)` (0 new lean/cycle/cross-family), `/opt/zig/zig build test-environment-host` PASS, `0` `.cu`/`.cuh`/`.h` files touched.
- **`compute-sanitizer --tool memcheck`**: `--target-processes all --error-exitcode 1` across `S=1` (`max_tokens=64`) and `C=4` (`max_tokens=32` concurrent) on `tensorfold-qwen4:fp2-b4-sm121` -> **`ERROR SUMMARY: 0 errors`** (clean SIGTERM exit `0`).

## Killed Batch 4 Candidates (`1x C1` First)

All Batch 4 explorations that failed either the `Hard-20 >= 19/20` + `exact 6/6` parity gate or the strict promotion gate (`climb_bench 1x C1 > 68.55`) were killed cleanly:

| Candidate | Phase | `1x C1 climb_bench` | `Hard-20` | `exact` | Why Killed |
|---|---|---:|---:|---|---|
| `P1-A0` (`out_fp4`) | A | 62.50 | 14/20 | 6/6+6/6 | Slower `1x C1` (<65.85) and `Hard-20` 14/20. |
| `P1-C` (`boundary_mxfp8_fp4`) | A | 68.81 | 16/20 | 6/6+6/6 | Interior `in_proj` NVFP4 regresses `P02` + `Hard-20` 16/20. |
| `W7-NEON-08` (on `FP8`) | A | 68.12 | 17/20 | FAIL | Breaks greedy invariance (`200+` flips) + `Hard-20` 17/20. |
| `W7-NEON-08` (on `P1-B0`) | A | 74.22 | 17/20 | FAIL | Breaks `nodraft == serial` exactness + `Hard-20` 17/20. |
| `W5-PARAREAL-GDN` | A | — | Stage-1 kill | — | 18.4-19.9% slow-decay GDN heads; Parareal diverges (`S_final_rel_err 2.07..10.64`). |
| `W7-P01` (`WIDTH-HORIZON`) | A | 65.17 | 19/20 | 6/6+6/6 | Zero prefill gain on `sm_121` (`135k` Needle `-1.4%`). |
| `P1-B0` (`in_mxfp8_out_fp4`) | A->B | 73.16 | 17/20 | 6/6+6/6 | Fast `+11.1%` decode, but `Hard-20` 17/20 (<19/20 gate) and all rescue branches failed. |
| `P1-B0 + W6-Z01 + OUT_COMP=2` (`Col-64+R16+rho_l`) | B | 63.26 | 18/20 | 6/6+6/6 | Rank-16 SVD overhead cut `1x C1` to 63.26 (<65.85) and `Hard-20` stopped at 18/20. |
| `P1-B0 + W6-Z01 + OUT_COMP=1` (`Col-64`) | B | 70.81 | 16/20 | — | Fast `1x C1=70.81`, but `Hard-20` dropped to 16/20 (<19/20 gate). |
| `cand2_top10_bf16` (mask `97155072`, `OUT_COMP=0`) | B | 70.91 | 15/20 | 6/6+6/6 | `Hard-20` dropped to 15/20 (`P02, P09, P10, C4, C6` miss). |
| `cand2_bnd8_bf16` (mask `1006632975`, `OUT_COMP=0`) | B | 70.23 | 16/20 | 6/6+6/6 | `Hard-20` dropped to 16/20 (`P02, P07, C4, C6` miss); `GDN_QUANT` halted. |

## Patch & Server Hygiene

- **Exported patch**: `patches/frontier_p2_sm121/0001-flashnext-fp2-W6-Z01-SLOT-TILT-448B-per-slot-DFlash2.patch` (commit `dc5665024` on `2989cc40d`, author `Zach Reichert <ZReich@users.noreply.github.com>`, `9 files, +24/-2`).
- **Server hygiene**: Reclaimed `9.909GB` build cache on `spark-1`; final root disk usage `spark-1`: `464G used / 405G avail (54%)`, `spark-2`: `282G used / 588G avail (33%)`. Candidate image `tensorfold-qwen4:fp2-b4-sm121` retained on both Sparks for verification.
