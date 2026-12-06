# Credits & Attribution

This repository builds on open-source inference engines, model checkpoints, quantization tools, and Blackwell optimization research. All external work and prior art referenced or adapted here is explicitly credited below.

| Project / Model / Idea | Author / Organization | Link | License | How Used or Referenced |
|---|---|---|---|---|
| **Qwen4-35B-A3B-FP8** | Qwen / Alibaba | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Apache-2.0 | Target checkpoint (`qwen4_moe` hybrid 30x GDN + 10x QSA + 256E MoE + PLE + HC). |
| **TensorFold** | `ashhart` | [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | Apache-2.0 | Native Zig + CUDA (`flashnext`) inference engine for `sm_120` and `sm_121`. |
| **Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** | `devopsfortunato` (adapted from `MiaAI-Lab`) | [devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) | Apache-2.0 | Fast `flashnext` + `DFlash2` foundation patches (`0001..0011` on `TensorFold@3d0b1b50`) on which our `M3`, `M4`, and `MQ3B` optimizations layer. |
| **Qwen4-35B-A3B-Dflash2** | `RadixArk` | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Open-source | 0.40B 5-layer causal block-diffusion drafter (`cb9d9b2187`). |
| **ExLlamaV3 & exl3-fast-quant** | `turboderp` & `MiaAI-Lab` | [turboderp/exllamav3](https://github.com/turboderp/exllamav3), [MiaAI-Lab/exl3-fast-quant](https://github.com/MiaAI-Lab/exl3-fast-quant) | MIT / Open-source | EXL3 quantization engine & fast Hadamard/LDL/scale-search acceleration used to convert `EXL3-3090-v1` in `30.2 min`. |
| **local-ai-lab** | Zach Reichert (`ZReich`) | [ZReich/local-ai-lab](https://github.com/ZReich/local-ai-lab) | Apache-2.0 | Blackwell `sm_120`/`sm_121` Speed Climb methodology, `roofline.py`, `TF_KPROF`, `JSON-DUAL-SAM16`, `DIFF-MIRROR`, and `A-B-B-A` gate tooling. |
| **SealKV & HybridQuant** | Lijie Yang, Tri Dao et al.; Minseok Shin | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), [arXiv:2611.38968](https://arxiv.org/abs/2611.38968) | CC BY 4.0 / Open | Hybrid KV/GDN precision reallocation and GDN recurrent state drift analysis. |
