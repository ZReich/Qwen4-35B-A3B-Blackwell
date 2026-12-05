# M2 Baseline TensorFold Patch Series (`qwen4-blackwell-m2`)

- **Target repo:** `ashhart/TensorFold` (`origin/main` @ `20cf98c026e8b692bb06ce5c2c873e5f524b5df3`)
- **Author:** `Zach Reichert <ZReich@users.noreply.github.com>`
- **Base -> Head:** `20cf98c02..e1e2c1efb` (3 patches, pure LF, `0` CRLF, `0` privacy leaks)

## Patches
1. `0001-qwen4-admit-HF-block-FP8-qwen4_moe-checkpoints-and-r.patch` (`6cad3548f`): Admits HF fine-grained block-FP8 (`128x128`, dynamic, `F32` `weight_scale_inv`) `qwen4_moe` checkpoints via `families/qwen4/` (`quant.zig`, `weights.zig`, `moe_quant.zig`, `cuda_fp8_experts.zig`, `cuda_gpu.zig`, `engine.zig`), `native/cuda_open.zig`, and `native/qwen4_cuda.zig` (`defaultContext = 8192` to prevent 1M KV OOM on startup).
2. `0002-server-support-tokenizer-compat-fallback-for-tokeniz.patch` (`9d93b4215`): Adds `tokenizer-compat/` directory fallback across `server/hf_text_files.zig`, `server/hf_text.zig`, and xgrammar `compilerFor` in `server/server.zig`.
3. `0003-cuda-port-TF_KPROF-event-profiler-Patch-0088.patch` (`e1e2c1efb`): Ports `TF_KPROF` / `TF_KPROF_EVERY` CUDA event kernel profiling into `cuda/launch.zig`, `platform/environment.zig`, and `docs/environment-names.md`.
