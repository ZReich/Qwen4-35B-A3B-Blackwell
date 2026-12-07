# Frontier Phase 2 (`M-FP2-B5-SM120`) Patches for `Qwen4-35B-A3B-FP8` on `sm_120`

This directory holds the `git format-patch` series (plus `CREDITS.md`) for the `M-FP2-B5-SM120` release candidate `tensorfold-qwen4:fn-sm120-b5` (`1c96900d2d`) on RTX PRO 6000 Blackwell Max-Q (`sm_120`, `<= 300.00 W`), applied cleanly on top of the verified Batch 4 `FN-2+` baseline `a6d86e3bb6a9a55d41353391a1fe3bed2639f096` (`tensorfold-qwen4:fn-sm120-r2`).

- **Base commit**: `a6d86e3bb6a9a55d41353391a1fe3bed2639f096`
- **Promoted HEAD**: `1c96900d2d93c7438169f28f69341589e227ae58`
- **Docker image**: `tensorfold-qwen4:fn-sm120-b5` (`sha256:0280a384a7c8ca5a78f614a9350fa7dde02ce21eabe04d45afb25069fbacea75`)

## Patch Inventory

| Patch | Commit | Feature | Summary |
|---|---|---|---|
| `0001-flashnext-fn-b5-s1-port-MQ3B2-DFLASH2_FP8-1-PARITY-1.patch` | `965432733d` | `MQ3B2` Cross-Pollination (`DFLASH2_FP8=1` + `PARITY=1` + `uint4` rerank) | Quantizes 5L DFlash2 projections to `MXFP8` (`TF_FLASHNEXT_DFLASH2_FP8=1`), flips `TF_FLASHNEXT_WINDOW_GRAPH_PARITY` default to `1` and wires `parity` into `SharedKey`, and upgrades `fn_head_rerank_top64` to 512 threads + `uint4` loads + `floor_v = rmax - 15.875f` gating while preserving `DeviceBuffer` and `cuda_ple_gpu`. |
| `0002-feat-flashnext-port-Opus-W10-D02-online-sparse-draft.patch` | `2917e69d98` | `Opus W10-D02` (`DRAFTER_BIAS`) | Ports online sparse drafter bias (`TF_FLASHNEXT_DRAFTER_BIAS=1`, default ON) into `cuda_dflash.zig` / `cuda_dflash_select.zig` (`0` flips). |
| `0003-feat-flashnext-preserve-settle-parity-in-RollbackKey.patch` | `65debb641e` | `RollbackKey` settle parity | Preserves `retainSettleGraphs()` `parity` (`seq.state[0].ptr < layer.state_out`) as a shape bucket inside `RollbackKey.init` (`cuda_window_graph.zig`), preventing alternating settle-pointer cache thrashing on `1x C1` & `C3`. |
| `0004-fix-flashnext-preserve-DFlash2-bias-in-noteVerify-cl.patch` | `1c96900d2d` | `Opus W10-D02` runtime fix + `MXFP8` log fix | Fixes `Drafter.noteVerify` in `cuda_dflash.zig` so `last_pos`/`last_len`/`last_drafts`/`bias_id`/`bias_val` survive verify rounds (`96/120` active draft diffs vs `DRAFTER_BIAS=0`), clears bias fields in `Drafter.restart` on new-request slot reuse, adds host unit test coverage in `cuda_dflash_select.zig`, and updates `cuda_dflash_load.zig` to log `MXFP8` vs `BF16` accurately. |

## Verification Summary (`1x C1` First, 4-Leg Fresh-Restart `A-B-B-A` vs `a6d86e3bb6`)

- **`1x` Code (`C1`, Greedy) `256`-tok**: **`291.12` vs `278.90` tok/s (`+4.38%`)**, `A=(274.69, 283.11)`, `B=(290.77, 291.48)`, `C1_SHA=efed6c0bdc46`
- **`1x` Code (`C1`, Greedy) `1024`-tok**: **`328.69` vs `300.85` tok/s (`+9.25%`)**, `A=(303.22, 298.48)`, `B=(328.50, 328.87)`, `C1_SHA=a3db978785ba`
- **`1x` Sampled (`S1`, `T=0.7`)**: **`240.13` vs `226.79` (`+5.88%` @ 256)** | **`250.38` vs `237.30` (`+5.51%` @ 1024)**
- **Multi-Stream & `DEC_GEO`**: `C2 = 437.56 vs 416.02 (+5.18%)` @ 256 / `489.87 vs 441.41 (+10.98%)` @ 1024; `C3 = 557.76 vs 524.52 (+6.34%)` @ 256 / `574.50 vs 547.96 (+4.84%)` @ 1024; `S2 = 287.25 vs 282.78 (+1.58%)` @ 256 / `313.43 vs 306.01 (+2.42%)` @ 1024; **`DEC_GEO = 345.19 vs 329.82 (+4.66%)`** @ 256 / **`373.40 vs 350.42 (+6.56%)`** @ 1024
- **Isolated `Opus W10-D02` (`DRAFTER_BIAS=0` vs `1`) 4-Leg `A-B-B-A` on `1c96900d2d`**: `96/120` draft round diffs (`0/16` flips, `Hard-20 19/20`), `1x C1 @ 256 = +0.89%` (`290.53 -> 293.11`), `1x C1 @ 1024 = +6.06%` (`311.75 -> 330.65`), `DEC_GEO @ 256 = +0.86%`, `DEC_GEO @ 1024 = +4.87%`
- **Agentic (`reps=2`)**: **`GEO_ALL = 625.35 vs 621.85 (+0.56%)`**, `GEO_JSON = 722.20 vs 716.15 (+0.84%)`, `AGG = 636.70 vs 632.40 (+0.68%)`
- **Cold Prefill (`16k/32k/64k/131k`)**: Thermal steady-state `rep2` parity (`+0.29%`, `+0.20%`, `+0.23%`, `+0.02%` vs `A2`: `12,865 / 12,777 / 12,440 / 11,664` tok/s; raw 4-leg `-1.49%..-1.95%` reflects `A1` starting at cold 39C chassis before 300 W steady state)
- **Quality & Needles**: `Math 10/10`, `Code 5/5`, **`Hard-20 19/20 (95.0%)`** (`12/12` Math, `7/8` Code), `135k` Needle PASS (`11,138.45` PF / `146.64` dec), `256k` Needle PASS (`10,095.62` PF / `101.37` dec)
- **Exactness, 7-SM `ptxas`, Static & `memcheck`**: **`0` exact flips** (`6/6` `r1_vs_r2`, `6/6` `r1_vs_b4`, `2/2` `plain_vs_draft`, `1/1` `warm_pad3072`, `4/4` `s4_parallel`), **`0/0/0 B` spills** on `fn_head_rerank_top64` across `sm_80..sm_121a`, `pr_check.py` `0` errors, `env_names.py` `0` problems, `compute-sanitizer --tool memcheck` exit `0`, **`ERROR SUMMARY: 0 errors`**.
