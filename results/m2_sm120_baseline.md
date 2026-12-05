# M2 `sm_120` Locked `TP=1` Baseline — `Qwen4-35B-A3B-FP8`

- **Ledger ID:** `BASE-QWEN4-35B-FP8-SM120`
- **TensorFold Branch / Image:** `qwen4-blackwell-m2` (`e1e2c1efb`, base `origin/main` `20cf98c02`) / `tensorfold-qwen4:m2-sm120` (`f34fbcd82345`, `tensorfold-native 1.3.10`, CUDA `13.3.1`, `-Dsm=120`)
- **Hardware:** `1x NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`sm_120`, GPU 0, `300.00 W` hard power cap enforced on both GPUs)
- **Runtime Policy:** `Qwen4 MoE, TFQ5 routed weights with bf16 activations` (`tokenizer-compat/` fallback active)

## 1. Pillar 1 — Decode Speed (`--context 524288 --parallel 3`, `reps=3`)
| Metric | Measured M2 | Notes |
|---|---:|---|
| `C1` (1-stream greedy) | `28.64 tok/s` | `10.61%` of `270.01 tok/s` roofline (`9.43x` headroom); `C1_SHA=643fdd031a5a` (`3/3`) |
| `C2` (2-stream greedy) | `45.02 tok/s` | — |
| `C3` (3-stream greedy) | `54.59 tok/s` | — |
| `S1` (1-stream sampled) | `30.35 tok/s` | — |
| `S2` (2-stream sampled) | `43.22 tok/s` | — |
| **`DEC_GEO`** | **`39.18 tok/s`** | Geometric mean of `C1, C2, C3, S1, S2` |

## 2. Pillar 2 — Agentic Coding (`agentic_copy_bench.py --reps 2`)
- **`GEO_ALL`:** `35.3 tok/s` | **`GEO_RAW`:** `38.7 tok/s` | **`GEO_JSON`:** `32.3 tok/s` | **`AGG`:** `33.8 tok/s` (`2,450` tok / `72.47s`)
- `code_refactor`: `53.1 tok/s` (`py=55.9`, `zig=50.4`)
- `edit_file_json`: `37.4 tok/s` (`py=37.6`, `zig=37.1`)
- `write_file_json`: `28.0 tok/s` (`py=26.2`, `zig=29.8`)
- `diff_patch`: `28.2 tok/s` (`py=24.3`, `zig=32.7`)

## 3. Pillar 3 — Prefill (`--context 524288 --parallel 3`, `reps=3`)
| Size | Prompt Tokens | Median (`tok/s`) | All Reps (`tok/s`) | Roofline (`sm120-300w`) |
|---:|---:|---:|---|---:|
| `16k` | `16,451` | **`190.49`** | `191.34, 188.86, 190.49` | `52,185.18` (`0.365%`, `274x` headroom) |
| `32k` | `32,831` | **`190.23`** | `190.23, 190.07, 190.29` | — |
| `64k` | `65,605` | **`189.67`** | `189.84, 189.67, 189.22` | — |
| `128k` | `131,140` | **`188.44`** | `188.41, 188.44, 188.76` | — |

*Bottleneck diagnosis (`results/m2_sm120_kprof.md`):* `native_admission.zig:45` caps chunk width `--window <= 16` and `tf_qwen4_projection` runs unfused BF16 `weight_only`, accounting for **80.05%** of `PF32k` GPU time (`3.03M` launches) and **70.75% / 71.57%** of `C1 / C3` decode time.

## 4. Pillar 4 — Long-Context Needles & VRAM Bounds
| Label | Server Config | Prompt Tokens | Cached | Prefill (`tok/s`) | Decode (`tok/s`) | Result | Idle -> Peak VRAM |
|---|---|---:|---:|---:|---:|---|---|
| `needle_135k` | `ctx=524288, p=3` | `135,279` | `688` | `184.48` | `28.47` | **PASS** (`gilded-prism-4557`) | `74,678` -> `82,916 MiB` (`80.97 GiB`) |
| `needle_262k` | `ctx=524288, p=3` | `262,556` | `16` | `183.58` | `28.08` | **PASS** (`gilded-prism-4557`) | `74,678` -> `82,916 MiB` (`80.97 GiB`) |
| `needle_500k` | `ctx=524288, p=3` | `501,121` | `16` | `181.65` | `27.23` | **PASS** (`gilded-prism-4557`) | `74,678` -> `82,916 MiB` (`80.97 GiB`) |
| `needle_980k` | `ctx=1048576, p=1` | `982,038` | `688` | `177.54` | `25.36` | **PASS** (`gilded-prism-4557`) | `60,568` -> `60,724 MiB` (`59.30 GiB`) |

## 5. Pillar 5 — Quality & Exactness
- **Standard Eval (`--no-think --max-tokens 2048`):** `Math 10/10 (100.0%)`, `Code 5/5 (100.0%)`, `tokens_per_solve = 269.4`
- **`Hard-20`:** **`18/20 (90.0%)`** (`Math 12/12`, `Code 6/8`; failed `C4_regex_star_dot_plus`, `C6_lru_ttl_cache`)
- **`exact.py`:** **PASS (`6/6` identical `serial`/`nodraft`/`conc`, `10` drafts accepted)**
- **Eager HF Block-FP8 Reference Parity (`transformers 5.26.0`, `strict=True`):** **`7/7` exact greedy top-1 match** (`hf_top8_rank = 0` on all 7 prompts, including a `0.0000` top-2 logit margin tiebreak on `"The largest planet in our solar system is"`).
- **HTTP Endpoints & Constrained Generation:** `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `tool_choice: "required"` (`get_weather`), and `response_format: json_schema` all passed HTTP 200.

## 6. Pillar 6 — Power Telemetry & Static Hygiene
- **Power (`16,902` 1Hz GPU 0 samples):** `avg = 291.61 W`, `active (>120W) = 295.17 W`, `512k_p3 avg = 291.81 W` (`max = 307.30 W`), `1m_p1 avg = 299.85 W` (`max = 303.43 W`), hard cap `300.00 W` verified on both GPU 0 and GPU 1 throughout; max temp `88 C`.
- **Static & Unit Gates:** `pr_check.py --base origin/main` (`0` errors, `0` new lean/cycle/cross-family issues), `tools` unittests (`144` ok, `3` skipped), `tools/zig` unittests (`357` ok, `47` skipped), Zig host/cuda/server test suites PASS.
- **`ptxas -v` Audit (`sm_80..sm_121a`, CUDA `13.3.1`):** M2 touched 0 `.cu` files; `qwen4_projection.cu`, `qwen4_ple.cu`, `qwen4_gdn.cu` show `0B stack / 0B spills` across all 7 targets; pre-existing upstream `fp8_experts.cu` (`8B/4B` on `sm_120..121a` for `<1,3,4>`/`<1,0,4>`) and `flashnext_batch.cu` (`fn_gdn_fused_h8: 80B/88B/1336B` on `sm_120..121a`) recorded for M3/M4 targeting.
