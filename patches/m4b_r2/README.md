# `patches/m4b_r2/`

M4B Round 2 patch series for **Qwen4-35B-A3B-FP8** on `sm_121` (NVIDIA GB10, 48 SMs).

- **Base commit**: `a801362be` (`qwen4-blackwell-m4b-r1`, i.e., `20cf98c026e8b692bb06ce5c2c873e5f524b5df3` + `patches/m2_baseline/0001..0003.patch` + `patches/m4b_r1/0001..0002.patch`).
- **Branch**: `qwen4-blackwell-m4b-r2` (`783d3c1e3` -> `107bc20c0`).
- **Apply**:
  ```bash
  git am ../patches/m2_baseline/000*.patch
  git am ../patches/m4b_r1/000*.patch
  git am ../patches/m4b_r2/000*.patch
  ```
- **Contents**:
  - `0001-qwen4-M4B-R2-Part-A-B-unified-M3-R2a-stack-DENSE_FP8.patch` (`783d3c1e3`):
    - **Round 1 carry-forwards & GDN `qmmf_group` fix**: `!std.math.isFinite(v) => return error.Qwen4NonFiniteWeight` guard + unit test (`dense_fp8.zig`, `cuda_storage.zig`); promote `TF_QWEN4_DENSE_FP8` default `1 -> 2` (`.no_hc`) in `environment.zig` + `qwen4_cuda.zig`; fix GDN `qmmf_group` grouping in `gpu_ops.zig` under `TF_QWEN4_QMMF_SAFE=1` so `(w.qkv, w.z)` group via `qmmf_group` while `.none` (`w.b, w.a`) fall back cleanly to exact `weight_only`.
    - **Unified M3 Round 2a stack**: `EXP-072b` fused HC kernels (`qwen4_hc_fused.cu`, `qwen4_hc_embed_broadcast`, `qwen4_hc_dense_mix8_clean`, `qwen4_hc_writeback_norm`), `decode_graphs.zig` + `gpu_ops.zig` (`flushWriteback()` + unconditional `scratch.rewind(layer_mark)` in `finishLayer`), `engine.zig` (`forwardGraphed`), `cuda_draw.zig` prestaged batch draw, `cuda/launch.zig` mutex, `flashnext_attn.cu` `fn_qsa_scores_4x4/8x4` + prefill `gy` cap (`5.09x` faster QSA score pass), and `sm_80..sm_121a` spill fixes (`fp8_experts.cu`, `flashnext_hc.cu`, `flashnext_batch.cu`, `qmmf_body.cuh`), while preserving `TF_QWEN4_QMMF_SAFE=1`, `.hf_fp8` policy string, and `F32` GDN recurrent state default (`C11`).
  - `0002-qwen4-M4B-R2-Part-C-Patch-0094-0098-JSON-DUAL-SAM16-.patch` (`6f6fd91eb`):
    - **`Patch 0094/0098` Pure-CPU Speculative Copy (`EXP-120/126`)**: `json_copy.zig` (`JSON-DUAL-SAM16` raw + JSON-escaped prompt suffix proposer) & `diff_mirror.zig` (`DIFF-MIRROR` unified-diff shadow suffix proposer) directly under `zig/src/families/qwen4/` (`0` cross-family edges), `.copy_guard`, `.first_copy_rows=8`, `sm_121` `.window_costs` / `.shared_costs` / `.fill_lanes` in `lanes_adapter.zig`, `h.host.proposers` in `native_host.zig`, and env registration (`TF_QWEN4_JSON_COPY`, `TF_QWEN4_DIFF_MIRROR`, `TF_QWEN4_COPY_GUARD`, `TF_QWEN4_COPY_MIN_MATCH`, `TF_QWEN4_FIRST_COPY_ROWS`, `TF_QWEN4_FILL_LANES`).
  - `0003-qwen4-sm121-GPU-direct-FP8-PLE-gather-and-release-mm.patch` (`9a2513dfd`):
    - **`FR-B1-S22` (`TF_QWEN4_PLE_GPU=0|1|2`, default `2=auto`)**: standalone `qwen4_ple_gather.cu` (`F8_E4M3` GPU-direct sharded PLE gather), `cuda_ple.zig`, `device_weights.zig`, `engine.zig` (`sms < 96` + budget-checked `auto` fallback), `load_cache.zig` (`releaseMode(..., !e.weights.ple_gpu_on)` closing PLE mmaps when GPU PLE active), and `PleIdStage` (`<= 2 KiB`) in `decode_graphs.zig` + `gpu_ops.zig`.
  - `0004-qwen4-fix-json_copy-tokenizer-compat-fallback-and-BP.patch` (`107bc20c0`):
    - Added `tokenizer` / `tokenizer-compat` fallback in `json_copy.zig` (`loadTokenizerFallback`) so `TF_QWEN4_JSON_COPY=1` and `TF_QWEN4_DIFF_MIRROR=1` load Qwen4's served `tokenizer-compat/tokenizer.json`, made `TF_QWEN4_JSON_COPY` and `TF_QWEN4_DIFF_MIRROR` independently toggleable in `native_host.zig` + `json_copy.zig`, and added byte-level BPE space (`\xC4\xA0`) / newline (`\xC4\x8A`) diff cues in `diff_mirror.zig`.
