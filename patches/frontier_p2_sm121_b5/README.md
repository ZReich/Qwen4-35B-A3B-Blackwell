# Frontier Phase 2 (`M-FP2-B5-SM121`) Patches for `Qwen4-35B-A3B-FP8` on DGX Spark (`sm_121`)

This directory contains the exported `git format-patch` series (plus `CREDITS.md`) for the `M-FP2-B5-SM121` (`sm_121`, single DGX Spark) release candidate `tensorfold-qwen4:fp2-b5-sm121` (`510e67aec`), applied cleanly on top of the Batch 4 (`dc5665024`) baseline (`tensorfold-qwen4:fp2-b4-sm121`).

- **Base tree**: `dc566502426da509977ad5ec79b24016a937f8f0` (`flashnext(fp2): W6-Z01 SLOT-TILT 448B per-slot DFlash2 logit tilt`)
- **Promoted HEAD**: `510e67aece4ab18f1e749eb1fc87ab857e0e1d5b` (over `2838b88294bd7ca9bd58d2164f70b1981f8c52d4`)
- **Docker image tag**: `tensorfold-qwen4:fp2-b5-sm121` (`sha256:9019e5195d3d6a01067df6354ff72f660017d22604d99a5fb0615dc2c36997d3`)

## Patch Inventory

| Patch | Feature / Fix | What it changes |
|---|---|---|
| `0001-flashnext-fp2-b5-p1-port-DFLASH2_FP8-1-PARITY-1-uint.patch` | `DFLASH2_FP8=1` + `PARITY=1` + `uint4` rerank + `RollbackKey` parity + `W10-D02` (`DRAFTER_BIAS=1`) | Ports 5-layer DFlash2 MXFP8 quantization (`TF_FLASHNEXT_DFLASH2_FP8=1`), CUDA window-graph parity (`TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1` across `SharedKey` and `RollbackKey`), 512-thread `uint4`-vectorized `fn_head_rerank_top64`, `Opus W10-D02` online sparse drafter bias (`TF_FLASHNEXT_DRAFTER_BIAS=1`), and `dr.slot_tilt_on = false` test init (`13 files, +314/-58`). |
| `0002-flashnext-fp2-b5-preserve-DFlash2-slot-bias-across-n.patch` | `W10-D02` `noteVerify` + `restart` slot-bias fix | Preserves `last_pos`, `last_len`, `last_drafts`, `bias_id`, and `bias_val` across `Drafter.noteVerify()` calls (previously wiped on every verify round) and cleanly resets them in `Drafter.restart()` on slot reuse, plus a Zig unit test (`1 file, +51/-1`). |

## Verification Summary (`1x C1` First)

Swapped-host 4-leg `A-B-B-A` (`spark-2` `A1` -> `spark-1` `B1` -> `spark-2` `B2` -> `spark-1` `A2`) against `tensorfold-qwen4:fp2-b4-sm121` (`dc5665024`):

- **`1x C1 climb_bench`**: `68.33` vs `67.98` tok/s geomean (**`+0.52%`**; cumulative `+3.86%` over M4 Track B `2989cc40d` `65.79`)
- **`1x C1 bench_streams` prose (per-stream)**: `54.55` vs `53.33` tok/s (**`+2.28%`**)
- **`climb_bench C2` / `C3` / `DEC_GEO`**: `99.18` vs `93.99` (**`+5.52%`**) / `123.62` vs `118.65` (**`+4.19%`**) / `79.66` vs `77.87` (**`+2.30%`**)
- **`W10-D02` live proof (`DRAFTER_BIAS=0` vs `=1`)**: `106/152` draft-token diffs (`129/152` total round diffs), `1x C1` `69.05 > 68.99` (`+0.09%`), `C2` `100.51 > 97.38`, `C3` `124.27 > 121.34`, `0` flips
- **Pinned `C1_SHA`**: `efed6c0bdc46` across all 4 legs (`0` flips)
- **`exact.py`**: `6/6 PASS (572 accepted)` + `--pad 3072`: `6/6 PASS (523 accepted)` on both `B1` (`spark-1`) and `B2` (`spark-2`)
- **`Hard-20`**: `19/20 (95.0%)` (Math `10/10`, Code `5/5`) on both `B1` (`spark-1`) and `B2` (`spark-2`)
- **Long-context Needles (`B1`)**: `135k` (`135,279` tok, `3807.03` prefill tok/s, `34.91` decode tok/s) & `262k` (`262,556` tok, `3461.69` prefill tok/s, `25.73` decode tok/s) -> PASS (`gilded-prism-4557`)
- **Safety / Cleanliness**: `python3 tools/pr_check.py --base dc5665024` `0 error(s)`, `lean_check.py` `0` new, 4 Zig host test suites PASS, 7-SM `ptxas -v` on `fn_head_rerank_top64` `0/0/0 B` stack/spills across `sm_80..sm_121a`, `compute-sanitizer --tool memcheck --error-exitcode 1` (`S=1` + `C=4`) -> `ERROR SUMMARY: 0 errors` (exit `0`).
