# Frontier Phase 2 — Batch 5 (`sm_120` RTX PRO 6000 Blackwell)

- **Milestone**: `M-FP2-B5-SM120`
- **Target**: `sm_120` (RTX PRO 6000 Blackwell, GPU 0, 300.0 W power cap)
- **Baseline Image**: `tensorfold-qwen4:fn-sm120-r2` (`a6d86e3bb6a9a55d41353391a1fe3bed2639f096`)
- **Candidate Image**: `tensorfold-qwen4:fn-sm120-b5` (`sha256:0280a384a7c8ca5a78f614a9350fa7dde02ce21eabe04d45afb25069fbacea75`, branch `frontier-p2-b5-sm120`, HEAD `1c96900d2d93c7438169f28f69341589e227ae58`)
- **Server Flags**: `--context 262144 --parallel 4 --max-tokens 32768 --kv-cache fp8 --prompt-cache-gib 8`
- **Protocol**: True 4-leg fresh-restart pinned-seed `A-B-B-A` (`a1 -> b1 -> b2 -> a2`)

---

## 1. Headline Single-Stream (`1× C1`) & Summary

| Metric | Baseline (`r2`) | Batch 5 (`b5`) | Delta | Leg Detail (`A1, A2` vs `B1, B2`) |
| --- | ---: | ---: | ---: | --- |
| **`1× C1 @ 256` (`reps=2`)** | **278.90** tok/s | **291.12** tok/s | **+4.38%** | `A=(274.69, 283.11)` vs `B=(290.77, 291.48)` (`SHA=efed6c0bdc46`) |
| **`1× C1 @ 1024` (`reps=1`)** | **300.85** tok/s | **328.69** tok/s | **+9.25%** | `A=(303.22, 298.48)` vs `B=(328.50, 328.87)` (`SHA=a3db978785ba`) |
| `DEC_GEO @ 256` | 329.82 tok/s | 345.19 tok/s | +4.66% | `1× C1` + `1× S1` + `C2` + `C3` + `S2` |
| `DEC_GEO @ 1024` | 350.42 tok/s | 373.40 tok/s | +6.56% | `1× C1` + `1× S1` + `C2` + `C3` + `S2` |
| `Agentic GEO_ALL` | 621.85 tok/s | 625.35 tok/s | +0.56% | `GEO_RAW +0.29%`, `GEO_JSON +0.84%`, `AGG +0.68%` |
| `Hard-20` Quality | >= 19/20 | **19/20 (95.0%)** | PASS | `12/12` Math, `7/8` Code (`C6_lru_ttl_cache` only miss) |
| Greedy Exactness | 0 flips | **0 flips** | PASS | `r1_vs_r2=6/6`, `r1_vs_b4=6/6`, `plain_vs_draft=2/2`, `warm_pad3072=1/1`, `s4_parallel=4/4` |

---

## 2. Kept Commits (`a6d86e3bb6..1c96900d2d`)

1. **`965432733d`** — `flashnext(fn-b5/s1): port MQ3B2 DFLASH2_FP8=1 + PARITY=1 SharedKey + uint4/512-th head_rerank`
   - Ports `DFLASH2_FP8=1` default, `PARITY=1` graph-cache `SharedKey`, and `uint4` 512-thread `fn_head_rerank_top64` from cross-platform Batch 5 / `MQ3B2` (`0/6` flips, `19/20` `Hard-20`).
2. **`2917e69d98`** — `feat(flashnext): port Opus W10-D02 online sparse drafter bias (default on)`
   - Adds online sparse draft-bias adaptation (`Opus W10-D02`) into `cuda_dflash.zig` / `cuda_dflash_select.zig`.
3. **`65debb641e`** — `feat(flashnext): preserve settle parity in RollbackKey graph cache`
   - Preserves settle-parity bit in `RollbackKey` CUDA graph lookup (`cuda_window_graph.zig`).
4. **`1c96900d2d`** — `fix(flashnext): preserve DFlash2 bias in noteVerify, clear on restart, and log MXFP8`
   - Fixes `Drafter.noteVerify` (`cuda_dflash.zig`) so slot bias state (`last_pos`/`last_len`/`last_drafts`/`bias_id`/`bias_val`) persists across verify rounds (`96/120` active draft diffs vs `DRAFTER_BIAS=0`), resets bias state in `Drafter.restart` on new-request slot reuse, adds host unit test coverage (`cuda_dflash_select.zig`), and fixes `cuda_dflash_load.zig` to log `MXFP8` when `fp8_layers` is active.
   - Isolated 4-leg `A-B-B-A` (`DRAFTER_BIAS=0` vs `1` on `1c96900d2d`): **`1× C1 @ 256` `+0.89%`** (`290.53 -> 293.11`), **`1× C1 @ 1024` `+6.06%`** (`311.75 -> 330.65`), `DEC_GEO @ 256` `+0.86%`, `DEC_GEO @ 1024` `+4.87%`, `0/16` flips, `19/20` `Hard-20`.

Patch bundle: `patches/frontier_p2_b5_sm120/0001..0004*.patch` (plus `CREDITS.md` and `README.md`).

---

## 3. Full 6-Pillar `A-B-B-A` Benchmarks

### 3.1 Decode Suite (`256` & `1024` Prompts)

| Pillar / Stream | `@256` Base (`r2`) | `@256` B5 | `@256` Delta | `@1024` Base (`r2`) | `@1024` B5 | `@1024` Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× C1` (Greedy)** | **278.90** | **291.12** | **+4.38%** | **300.85** | **328.69** | **+9.25%** |
| `1× S1 (T=0.7)` | 226.79 | 240.13 | +5.88% | 237.30 | 250.38 | +5.51% |
| `C2` | 416.02 | 437.56 | +5.18% | 441.41 | 489.87 | +10.98% |
| `C3` | 524.52 | 557.76 | +6.34% | 547.96 | 574.50 | +4.84% |
| `S2` | 282.78 | 287.25 | +1.58% | 306.01 | 313.43 | +2.42% |
| **`DEC_GEO`** | **329.82** | **345.19** | **+4.66%** | **350.42** | **373.40** | **+6.56%** |

### 3.2 Cold Prefill (`reps=2`, `A1 -> B1 -> B2 -> A2`)

| Context | Raw Base (`r2`) | Raw B5 | Raw Delta | Steady-State `rep2` (`A2` vs `B1/B2`) |
| --- | ---: | ---: | ---: | --- |
| `PF16k` | 13,126.94 | 12,920.95 | -1.57% | `12,828.34` vs `12,865.01` (**+0.29%**) |
| `PF32k` | 12,994.68 | 12,801.03 | -1.49% | `12,751.81` vs `12,777.01` (**+0.20%**) |
| `PF64k` | 12,717.81 | 12,469.51 | -1.95% | `12,411.45` vs `12,439.52` (**+0.23%**) |
| `PF131k` | 11,917.76 | 11,698.81 | -1.84% | `11,661.89` vs `11,664.00` (**+0.02%**) |

*Thermal note*: `A1` ran on an initially cold chassis (`39 C`) prior to 300 W thermal steady state; at thermal steady state (`rep2` of `B1/B2` vs `A2`), prefill parity is `+0.02%..+0.29%`.

### 3.3 Agentic Throughput (`reps=2`) & Long-Context Needles (`B1`)

| Benchmark | Baseline (`r2`) | Batch 5 (`b5`) | Delta / Details |
| --- | ---: | ---: | --- |
| `Agentic GEO_ALL` | 621.85 | **625.35** | **+0.56%** (`A=(624.3, 619.4)` vs `B=(625.4, 625.3)`) |
| `Agentic GEO_RAW` | 539.95 | **541.50** | **+0.29%** |
| `Agentic GEO_JSON` | 716.15 | **722.20** | **+0.84%** |
| `Agentic AGG` | 632.40 | **636.70** | **+0.68%** |
| `Needle 135k` (`135,279` tok) | — | **PASS** | `11,138.45` PF / `146.64` dec, `gilded-prism-4557`, `found=true` |
| `Needle 256k` (`256,550` tok) | — | **PASS** | `10,095.62` PF / `101.37` dec, `gilded-prism-4557`, `found=true` |

### 3.4 Quality & Exactness (`B1`)

- `Math`: **10/10**
- `Code`: **5/5**
- `Hard-20`: **19/20 (95.0%)** (`12/12` Math, `7/8` Code; only `C6_lru_ttl_cache` fails)
- Exactness (`0` greedy flips): `r1_vs_r2=6/6`, `r1_vs_b4=6/6`, `plain_vs_draft=2/2`, `warm_pad3072=1/1`, `s4_parallel=4/4`

---

## 4. Candidate Screening & Kill Ledger

| Stage | Candidate | Outcome | Empirical Evidence / Rationale |
| --- | --- | --- | --- |
| S1 | `DFLASH2_FP8=1 + PARITY=1 SharedKey + uint4/512-th head_rerank` | **KEPT** (`965432733d`) | `0/6` flips, `19/20` `Hard-20`; forms core decode uplift with `65debb641e` (`+2.84%..+2.98%` `1× C1` with bias off) |
| S1 | `GITTINS_ALPHA=0.065` | **KILLED** | `1× C1 = 282.34` (regression vs `287.81`) |
| S1 | `GITTINS=0 CONFIDENCE=0.30` | **KILLED** | `1× C1 = 267.97` (regression) |
| S1B | `GDN_QUANT=mxfp8` | **KILLED** | Quality/exactness fail: `Hard-20 = 17/20`, `5/6` greedy flips |
| S1B | `GDN_QUANT=mxfp8_out` | **KILLED** | Quality/exactness fail: `Hard-20 = 16/20`, `5/6` greedy flips |
| S1B | `W11-NEON-07` (`in_proj_ba` BF16 split) | **BLOCKED** | Cross-platform kill (`16/20` / `13/20`); `BF16` GDN stays default |
| S2 | `Opus W10-D02` (`DRAFTER_BIAS`, fixed in `1c96900d2d`) | **KEPT** (`2917e69d98` + `1c96900d2d`) | Initial `2917e69d98` was dead code (`0/120` diffs) due to `noteVerify` struct overwrite; fixed in `1c96900d2d` -> `96/120` active draft diffs, `0/16` flips, `19/20` `Hard-20`, `+0.89%` `1× C1 @ 256` & `+6.06%` `1× C1 @ 1024` |
| S2 | `RollbackKey` settle parity in graph cache | **KEPT** (`65debb641e`) | Preserves settle parity in `RollbackKey` CUDA graph lookup (`0/6` flips) |
| S2 | `Opus W8-P02` | **KILLED** | Microbench `1.004x` (noise floor, below keep threshold) |
| S2 | `Opus W8-P01` | **KILLED** | `-8.3%` regression |
| S2 | `Opus W11-D01` | **KILLED** | Offline tau regression (`-2.63%` to `-5.60%`) |
| S2 | `Opus W11-D02` | **KILLED** | Negligible gain (`+0.44%` C1 / `+0.13%` C3) |
| S2 | `Opus W9-D01` (`s2_edit`) / `W11-NEON-09` (`s2_splice`) / `W8-NEON-09` | **KILLED / REVERTED** | `s2_edit = 268.80` (`3/6` flips), `s2_splice = 286.35` (`3/6` flips); timed out on `first_diff_idx=5` and reverted cleanly |
| S2 | `W12-NEON-10` Stage A (`4.50 MiB` L2 `NVFP4` `V_hot` `lm_head`) | **KILLED / REVERTED** | `1× C1 = 282.11` (`-8.56` tok/s) |
| S2 | `W8` canonical `GITTINS_BUCKET` | **KILLED / REVERTED** | `C3 = 519.83..534.02` vs `555.61` baseline |
| S3 | `W11-NEON-12` (LPT prefill scheduling) | **KILLED / REVERTED** | `PF32k = 13,323.10` vs `13,486.20` (`-1.21%`) |
| S3 | `W10-NEON-12` (2-chunk wavefront) | **KILLED / REVERTED** | `PF32k = 13,101.61` (`-2.85%`) + `307.96 W` power spike |
| S3 | `W8A8` `fp8_experts` | **KILLED** | Microbench `1.173 vs 0.823 ms/call` (`0.701x`) |
| S3 | `W9-NEON-11` (`MB=12` affine GDN) | **KILLED** | Python `7.71e-7`, CUDA `1.43e-6`; `2.083 vs 1.678 ms/call` (`0.805x`) |
| S3 | `W9-NEON-12` / `W10-NEON-11` (`kind::mxf4`) | **SKIPPED / KILLED** | Microbench fidelity fail: `rel_err = 0.096..0.1287` vs `0.0220` (`F8_E4M3`); weights already `F8_E4M3` |
| S4 | `W10-NEON-13` (`KV_DCNULL=1`), `W11-NEON-13` (`LLOYD_V`), `sealkv3` | **HELD / BLOCKED** | Cross-platform falsification (`Hard-20 = 13/20..14/20`); FP8 KV untouched (`19/20`) |
| W12 | Wave 12 pruned set (`W12-NEON-08/09/12`, `Grok W12-*`, `Astra W12-*`, `Opus W12-*`) | **EXCLUDED** | Audited triage / cross-platform kill gates |

---

## 5. Static, Kernel, Memory-Safety & Privacy Verification

- **PR Gate (`python3 tools/pr_check.py --base a6d86e3bb6`)**: `0 error(s), 3 warning(s); 13 changed files; lean 153 vs 153, 0 new; import cycle edges 63 vs 63, 0 new; cross-family edges 11 vs 11, 0 new` (`OK`).
- **Env Name Gate (`python3 tools/zig/env_names.py`)**: `869 variables read, 0 problems` (`OK`).
- **Lean Check (`python3 tools/zig/lean_check.py`)**: `9799 files, 153 problems` (`0` new vs `153` baseline).
- **Zig Env & Host Tests**:
  - `zig test src/platform/environment_flashnext_test.zig -lc`: `15/15` Flash Next strict env tests OK (`43 passed; 0 skipped; 1 failed` at pre-existing unmodified `environment_test.zig:111`).
  - `zig build test-flashnext-dflash-host test-flashnext-warm-host test-flashnext-contract-host --summary all`: `16/16` steps succeeded (`43/43` dflash-host, `45/45` warm-host, `26/26` contract-host).
- **7-SM `ptxas` (`nvcc -cubin -Xptxas=-v` for `sm_80, sm_86, sm_89, sm_90, sm_100a, sm_120a, sm_121a`)**: `fn_head_rerank_top64` reports **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all 7 SMs.
- **Compute Sanitizer (`compute-sanitizer --tool memcheck --target-processes all --error-exitcode 1`)**:
  - `MEMCHECK_EXIT_CODE=0`
  - `========= ERROR SUMMARY: 0 errors`
  - 4x concurrent HTTP 200: `[(200, '17'), (200, '34'), (200, '51'), (200, '68')]`
- **NVML during Stage 5**: `samples=722, avg_W=210.48, max_W=308.64, limits=[300.0], temp=(39C..87C), max_vram_MiB=70012`
- **Privacy & Hygiene (`python scripts/privacy_check.py`)**: `0 CRLF files, 0 privacy leaks`; Docker scratch containers/images pruned (`fn-sm120-r2` + `fn-sm120-b5` retained), `2.2T` free (`37%` used), `gpu0.lock` free.

---

## 6. Ready-to-Append `ledger.jsonl` Entry

```json
{"milestone": "M-FP2-B5-SM120", "target": "sm_120", "branch": "frontier-p2-b5-sm120", "base_sha": "a6d86e3bb6a9a55d41353391a1fe3bed2639f096", "head_sha": "1c96900d2d93c7438169f28f69341589e227ae58", "baseline_image": "tensorfold-qwen4:fn-sm120-r2", "candidate_image": "tensorfold-qwen4:fn-sm120-b5", "protocol": "A-B-B-A", "headline_1x_c1_256": {"base": 278.90, "b5": 291.12, "pct": 4.38}, "headline_1x_c1_1024": {"base": 300.85, "b5": 328.69, "pct": 9.25}, "dec_geo_256": {"base": 329.82, "b5": 345.19, "pct": 4.66}, "dec_geo_1024": {"base": 350.42, "b5": 373.40, "pct": 6.56}, "agentic_geo_all": {"base": 621.85, "b5": 625.35, "pct": 0.56}, "hard20": "19/20", "flips": 0, "needles": ["135k:PASS", "256k:PASS"], "memcheck": "0 errors", "ptxas_7sm": "0/0/0 B"}
```
