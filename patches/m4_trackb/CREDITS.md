# Credits and Attributions (`patches/m4_trackb/`)

This Track B `flashnext` + `DFlash2` build for `Qwen4-35B-A3B-FP8` on DGX Spark (`sm_121`, 48 SMs) builds directly on:

- **TensorFold** (`ashhart`, `@ashxhart` on X, `https://github.com/ashhart/TensorFold`, base commit `3d0b1b5043a04b595c9ec5241af0f731054613df` + cherry-picked fixes up to `831997cab`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`; see `NOTICE` and `THIRD_PARTY_NOTICES.md`).
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, `patches/0001..0011`, scripts & tools): Apache-2.0, adapted from **MiaAI-Lab** (`@MiaAI_lab` on X, `https://github.com/MiaAI-Lab/exl3-fast-quant`, `Inkling-2-Mini-DGX-Spark-TensorFold`, and `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, Copyright 2026 MiaAI-Lab).
- **Qwen/Qwen4-35B-A3B-FP8** (`@Alibaba_Qwen` on X, `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`): Apache-2.0.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`): Unspecified in HF card; derived from Apache-2.0 Qwen4. DFlash2 block-diffusion drafter.
- **z-lab/dflash** (Jian Chen, Yesheng Liang, Zhijian Liu, `https://github.com/z-lab/dflash`): MIT. DFlash block-diffusion speculative decoding method.
- **HybridQuant** (`Minseok Shin`, `https://arxiv.org/abs/2611.38968`, `arXiv Non-exclusive 1.0` / `skytinstone/hybridquant`, `MIT`): `F32` GDN state precision protection (`C11`).
- **Frontier Contributors**: Universal and model-specific research insights from `Astra 6.2`, `Gemini 4 Neon`, `Opus 5.5`, and `Grok 4.7` (`W6-U04`, `W6-NEON-09`, `FR-B2-07`, `JSON-DUAL-SAM16`, `DIFF-MIRROR`).
