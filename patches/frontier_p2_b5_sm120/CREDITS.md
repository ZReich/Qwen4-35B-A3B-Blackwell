# Credits and Attributions (`patches/frontier_p2_b5_sm120/`)

This Track A `flashnext` + `DFlash2` Batch 5 stack for `Qwen4-35B-A3B-FP8` on `sm_120` (NVIDIA RTX PRO 6000 Blackwell Max-Q, `<= 300.00 W`) builds directly on:

- **TensorFold** (`ashhart`, `@ashxhart` on X, `https://github.com/ashhart/TensorFold`, Batch 4 `sm_120` verified base `a6d86e3bb6a9a55d41353391a1fe3bed2639f096`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`; see `NOTICE` and `THIRD_PARTY_NOTICES.md`).
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, `patches/0001..0011`, scripts & tools): Apache-2.0, adapted from **MiaAI-Lab** (`@MiaAI_lab` on X, `https://github.com/MiaAI-Lab/exl3-fast-quant`, `Inkling-2-Mini-DGX-Spark-TensorFold`, and `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, Copyright 2026 MiaAI-Lab).
- **Qwen/Qwen4-35B-A3B-FP8** (`@Alibaba_Qwen` on X, `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`): Apache-2.0.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`): Unspecified in HF card; derived from Apache-2.0 Qwen4. DFlash2 block-diffusion drafter.
- **z-lab/dflash** (Jian Chen, Yesheng Liang, Zhijian Liu, `https://github.com/z-lab/dflash`): MIT. DFlash block-diffusion speculative decoding method.
- **turboderp-org/exllamav3** (`https://github.com/turboderp-org/exllamav3`): MIT & **MiaAI-Lab/exl3-fast-quant** (`@MiaAI_lab`, `https://github.com/MiaAI-Lab/exl3-fast-quant`): MIT (`exl3-fast-quant`) / Apache-2.0 (`exl3_mxfp8.cu`).
- **Bench Lab & Anti-Drift Methodology** (`@0xironyAditya`, `https://benchlab.ironyaditya.xyz/posts/2026-12-05-qwen4-35b-quants-noise-floor/`, `https://arxiv.org/abs/2611.15671`): CC BY 4.0 (`arXiv:2611.15671`).
- **Frontier & Track C Contributors**: Universal and model-specific research insights from `Opus 5.5` (`Opus W10-D02`), `Gemini 4 Neon`, `Grok 4.7`, `Astra 6.2`, and Track C `MQ3B2`.
