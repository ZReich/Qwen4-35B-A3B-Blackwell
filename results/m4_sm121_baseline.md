# M4A `sm_121` Locked `TP=1` 6-Pillar Baseline (`BASE-QWEN4-FP8-SM121`)

- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (`rev 4d35041fcd017a5608bd83bb65388757919d029c`, `33` shards, `56.0337 GiB`, `64,361` tensors)
- **Hardware:** `sm121-host` (`NVIDIA GB10`, `sm_121`, 20 SMs, `121 GiB` unified LPDDR5X, `273 GB/s` peak / `235 GB/s` eff)
- **Image:** `tensorfold-qwen4:m4-sm121` (`sha256:f15bfe72a58d9931b6b77036ba7d9a549f23bf764e0f819232d017b47330dcb3`)
- **TensorFold Base -> Head:** `20cf98c02` -> `f650f296e` (`patches/m2_baseline/0001..0003`)
- **Launch Flags (`TP=1`):** `--context 524288 --parallel 3 --max-tokens 32768 --no-update-check` (startup `MemAvailable` ~`37 GiB`, `tensorfold-native` UMA footprint `74,272 MiB`)
- **Exactness (`exact.py`):** **PASS** (`6/6` serial == nodraft == conc token SHAs identical, `10` drafts accepted)

## Pillar 1 — Decode Throughput (`climb_bench_sm120.py --only-decode --reps 3`)
| Metric | Measured (`tok/s`) | `sm_121` Roofline (`eff`) | Notes |
|---|---:|---:|---|
| `C1` (1-stream greedy code) | **`13.34`** | `41.66` (`32.0%` SOL) | `C1_SHA=643fdd031a5a` (3/3 identical) |
| `C2` (2-stream greedy code) | **`17.42`** | — | — |
| `C3` (3-stream greedy code) | **`18.99`** | — | — |
| `S1` (1-stream `T=0.7`) | **`13.72`** | — | — |
| `S2` (2-stream `T=0.7`) | **`16.59`** | — | — |
| `DEC_GEO` (5-metric geomean) | **`15.86`** | — | — |

## Pillar 2 — Agentic Coding Copy (`agentic_copy_bench.py --reps 2`)
| Metric / Category | Measured (`tok/s`) |
|---|---:|
| `GEO_ALL` (8 tasks) | **`13.3`** |
| `GEO_RAW` (`code_refactor`, `diff_patch`) | **`13.6`** |
| `GEO_JSON` (`edit_file_json`, `write_file_json`) | **`13.0`** |
| `AGG` (`2,450` tok in `192.20 s`) | **`12.7`** |
| `code_refactor` (`py`: `17.6`, `zig`: `16.3`) | `16.9` |
| `edit_file_json` (`py`: `15.2`, `zig`: `13.9`) | `14.5` |
| `write_file_json` (`py`: `11.3`, `zig`: `12.0`) | `11.6` |
| `diff_patch` (`py`: `9.6`, `zig`: `12.6`) | `11.0` |

## Pillar 3 — Prefill Throughput (`climb_bench_sm120.py --only-prefill --reps 3`)
| Target Size | Prompt Tokens | Median (`tok/s`) | Runs (`tok/s`) | % of `sm_121` TC SOL (`~17.4k`) |
|---|---:|---:|---|---:|
| `16k` | `16,449` | **`55.82`** | `55.80, 55.83, 55.82` | `0.32%` |
| `32k` | `32,829` | **`55.93`** | `55.99, 55.93, 55.92` | `0.32%` |
| `64k` | `65,603` | **`55.86`** | `55.86, 55.53, 55.88` | `0.32%` |
| `128k` | `131,138` | **`55.57`** | `55.55, 55.57, 55.63` | `0.33%` |

## Pillar 4 — Long-Context Needles (`needle_bench.py --sizes 135k,262k --depth 0.5 --seed 7`)
*(Note: `500k` / `1M` needles reserved for M4C checkpoint verification.)*

| Needle | Prompt Tokens | Cached | Prefill (`s` / `tok/s`) | Decode (`tok/s`) | Total (`s`) | Answer | Status |
|---|---:|---:|---:|---:|---:|---|---|
| `needle_135k` | `135,279` | `688` | `2,503.44 s` (`53.76`) | `11.77` | `2,504.6` | `gilded-prism-4557` | **PASS** |
| `needle_262k` | `262,556` | `16` | `4,903.25 s` (`53.54`) | `12.15` | `4,904.8` | `gilded-prism-4557` | **PASS** |

## Pillar 5 — Quality (`eval_hard20.py --max-tokens 2048`, `thinking=false`)
| Suite | Score | Notes |
|---|---:|---|
| `Math` (10q) | **`10/10 (100.0%)`** | Matches `sm_120` baseline (`10/10`) |
| `Code` (5q) | **`5/5 (100.0%)`** | Matches `sm_120` baseline (`5/5`) |
| `Hard-20` (20q) | **`18/20 (90.0%)`** | `12/12` Math, `6/8` Code (`C4`, `C6` fail — matches `sm_120` `18/20`) |
| `tokens_per_solve` (`Math+Code`) | `269.4` | `14,032` tokens across Hard-20 |

## Pillar 6 — Power, Thermals & Clocks (`nvidia-smi` telemetry)
| Phase | Samples | Avg Power (W) | Peak Power (W) | Avg Temp (C) | Peak Temp (C) | Median SM Clock (MHz) |
|---|---:|---:|---:|---:|---:|---:|
| Decode / Agentic / Quality | `1,072` | `55.32` | `73.02` | `77.7` | `85.0` | `2,470` |
| Prefill (`16k..128k`) | `2,651` | `72.64` | `74.60` | `84.2` | `87.0` | `2,431` |
| Needles (`135k..262k`) | `1,485` | `72.00` | `74.08` | `84.0` | `87.0` | `2,431` |

## `TF_KPROF` Top-3 Bottlenecks (`results/m4_sm121_kprof.md`)
- `C1` Decode: `tf_qwen4_projection` **`77.78%`**, `fp8_expert_kernel<2,2,4>` **`6.90%`**, `q4_route` **`5.26%`**
- `C3` Decode: `tf_qwen4_projection` **`78.94%`**, `fp8_expert_kernel<2,2,4>` **`8.05%`**, `fp8_expert_kernel<1,3,4>` **`4.10%`**
- `32k` Prefill: `tf_qwen4_projection` **`86.71%`**, `fp8_expert_kernel<2,2,4>` **`5.47%`**, `fp8_expert_kernel<1,3,4>` **`2.67%`**
