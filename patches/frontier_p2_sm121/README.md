# Frontier Phase 2 (`M-FP2-B4-SM121`) Patches for `Qwen4-35B-A3B-FP8` on DGX Spark (`sm_121`)

This directory contains the exported `git format-patch` commit (and `CREDITS.md`) for the `M-FP2-B4-SM121` (`sm_121`, single DGX Spark) release candidate `tensorfold-qwen4:fp2-b4-sm121` (`dc5665024`), applied cleanly on top of the M4 Track B (`2989cc40d`) baseline (`tensorfold-qwen4:trackb-tb2-sm121`).

- **Base tree**: `2989cc40d3c30bd4f527e3ee8e569076b9d928e8` (`flashnext(tb2-c): HEAD_FP8 MXFP8 lm_head + FR-B2-07 Top-64 BF16 rerank`)
- **Promoted commit**: `dc566502426da509977ad5ec79b24016a937f8f0` (`flashnext(fp2): W6-Z01 SLOT-TILT 448B per-slot DFlash2 logit tilt`, clean re-authored cherry-pick of `b123fbdc3`)
- **Docker image tag**: `tensorfold-qwen4:fp2-b4-sm121` (`sha256:7cba726bcac3353518fdf8026946c9756f7e1e59145b36b38a8d70e2e0c39820`)

## Patch Inventory

| Patch | Wave / Feature | What it changes |
|---|---|---|
| `0001-flashnext-fp2-W6-Z01-SLOT-TILT-448B-per-slot-DFlash2.patch` | `W6-Z01` (`SLOT-TILT`) | Adds 448B per-slot DFlash2 logit bias (`tilt_b[7][64] i8` + 248,320-entry `tilt_bucket[VOCAB] u8`, calibrated offline across 192 prompts / 24,337 records) in `cuda_dflash_select.zig`, gated by `TF_FLASHNEXT_SLOT_TILT` (default enabled). Zero `.cu`/`.cuh` files modified (`9 files, +24/-2`). |

## Verification Summary (`1x C1` First)

Swapped-host 4-leg `A-B-B-A` (`spark-2` `A1` -> `spark-1` `B1` -> `spark-2` `B2` -> `spark-1` `A2`) against `tensorfold-qwen4:trackb-tb2-sm121` (`2989cc40d`):

- **`1x C1 climb_bench`**: `67.81` vs `65.79` tok/s geomean (**`+3.08%`**)
- **`1x C1 bench_streams` (per-stream)**: Code `55.50` vs `55.20` (`+0.55%`), Prose `54.15` vs `52.80` (`+2.56%`)
- **Pinned `C1_SHA`**: `efed6c0bdc46` across all 4 legs (`0` flips)
- **`exact.py`**: `6/6 PASS (569 accepted)` + `--pad 3072`: `6/6 PASS (524 accepted)` on both `B1` (`spark-1`) and `B2` (`spark-2`)
- **`Hard-20`**: `19/20 (95.0%)` (Math `10/10`, Code `5/5`) on both `B1` and `B2`
- **Long-context Needles (`B1`)**: `135k` (`135,279` tok, `3881.76` prefill tok/s, `36.16` decode tok/s) & `262k` (`262,556` tok, `3484.45` prefill tok/s, `32.07` decode tok/s) -> PASS (`gilded-prism-4557`)
- **Safety / Cleanliness**: `python3 tools/pr_check.py` `0 error(s)`, `/opt/zig/zig build test-environment-host` PASS, `0` `.cu` files modified, `compute-sanitizer --tool memcheck --error-exitcode 1` (`S=1` + `C=4`) -> `ERROR SUMMARY: 0 errors`.
