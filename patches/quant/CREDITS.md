# Credits and Attributions (`patches/quant/`)

Both the legacy `MQ2..MQ3A` `families/qwen4/` EXL3 series (`patches/quant/0001..0010`) and the production `MQ3B1..MQ3B2` `flashnext` series (`patches/quant/flashnext/`) build on:

- **ashhart/TensorFold** (`@ashxhart` on X, `https://github.com/ashhart/TensorFold`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`).
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, adapted from **MiaAI-Lab**, `@MiaAI_lab` on X): Apache-2.0.
- **turboderp-org/exllamav3** (`https://github.com/turboderp-org/exllamav3`): MIT. EXL3 `QTIP` 256D trellis quantization format, `mcg` codebook, and `exl3_experts.cu`.
- **MiaAI-Lab/exl3-fast-quant** (`@MiaAI_lab` on X, `https://github.com/MiaAI-Lab/exl3-fast-quant`): MIT (`exl3-fast-quant`) / Apache-2.0 (`exl3_mxfp8.cu`). Fast Hadamard/`block_ldl`/`fast_g_scale`/`id(H_data)` `shared_gu_in` conversion (`EXL3-3090-v1`) and Blackwell `exl3_mxfp8.cu`.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b2187`): Unspecified in HF card; derived from Apache-2.0 Qwen4.
- **z-lab/dflash** (`https://github.com/z-lab/dflash`): MIT.
- **fish2lab** (`https://github.com/ggml-org/llama.cpp/pull/33685`): MIT. Control-tensor BF16/Q8 firewall (`hc_*`, `in_proj_a/b`, `ple_conv1d`).
- **SealKV** (`https://arxiv.org/abs/2612.02036`, CC BY 4.0) & **HybridQuant** (`https://arxiv.org/abs/2611.38968`, arXiv Non-exclusive 1.0 / `skytinstone/hybridquant`, MIT).
- **Bench Lab** (`@0xironyAditya`, `@plotarmordev`, `https://arxiv.org/abs/2611.15671`, CC BY 4.0; `Level5Tech/clef-quant-bench`, Apache-2.0 / CC BY 4.0).

See [`flashnext/CREDITS.md`](flashnext/CREDITS.md) and root [`../../CREDITS.md`](../../CREDITS.md) for the complete table.
