# Credits and Attributions

This Track B `flashnext` + `DFlash2` build for `Qwen4-35B-A3B-FP8` on DGX Spark (`sm_121`, 48 SMs) builds directly on:

- **TensorFold** (`https://github.com/ashhart/TensorFold`, base commit `3d0b1b5043a04b595c9ec5241af0f731054613df` + cherry-picked fixes up to `831997cab`): Copyright 2026 TensorFold contributors. Licensed under the Apache License, Version 2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`; see `NOTICE` and `THIRD_PARTY_NOTICES.md`).
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`patches/0001..0011`, scripts & tools): Apache License, Version 2.0, adapted from **MiaAI-Lab** (`Inkling-2-Mini-DGX-Spark-TensorFold` and `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, `Copyright 2026 MiaAI-Lab`).
- **Qwen/Qwen4-35B-A3B-FP8**: Apache License, Version 2.0.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`): DFlash2 block-diffusion drafter.
- **z-lab/dflash** (Jian Chen, Yesheng Liang, Zhijian Liu): DFlash block diffusion speculative decoding (MIT).
- **Frontier Contributors**: Universal and model-specific research insights from `Astra 6.2`, `Gemini 4 Neon`, `Opus 5.5`, and `Grok 4.7`.
