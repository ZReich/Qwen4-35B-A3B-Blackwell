# Credits and Attributions (`patches/frontier_p2_sm121_b5/`)

This Track B `flashnext` + `DFlash2` Batch 5 stack for `Qwen4-35B-A3B-FP8` on NVIDIA DGX Spark (`sm_121`) builds directly on:

- **TensorFold** (`ashhart`, `@ashxhart` on X, `https://github.com/ashhart/TensorFold`, Batch 4 `sm_121` verified base `dc566502426da509977ad5ec79b24016a937f8f0`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`; see `NOTICE` and `THIRD_PARTY_NOTICES.md`).
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, `patches/0001..0011`, scripts & tools): Apache-2.0, adapted from **MiaAI-Lab** (`@MiaAI_lab` on X, `https://github.com/MiaAI-Lab/exl3-fast-quant`, `Inkling-2-Mini-DGX-Spark-TensorFold`, and `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, Copyright 2026 MiaAI-Lab).
- **Qwen/Qwen4-35B-A3B-FP8** (`@Alibaba_Qwen` on X, `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`): Apache-2.0.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`): Unspecified in HF card; derived from Apache-2.0 Qwen4. DFlash2 block-diffusion drafter.
- **z-lab/dflash** (Jian Chen, Yesheng Liang, Zhijian Liu, `https://github.com/z-lab/dflash`): MIT. DFlash block-diffusion speculative decoding method.
- **turboderp-org/exllamav3** (`https://github.com/turboderp-org/exllamav3`, MIT) & **Bench Lab** (`@0xironyAditya`, `https://arxiv.org/abs/2611.15671`, CC BY 4.0).
- **Frontier & Lab Contributors**:
  - `server1` (`sm_120`) Batch 5 core commits (`965432733d`: `DFLASH2_FP8=1` + `PARITY=1` `SharedKey` + `uint4`/512-th `fn_head_rerank_top64`; `65debb641e`: `RollbackKey` settle parity) and `d14a194ced` (`mxfp8LayerBytes` VRAM bound) from Track C `MQ3B2` / Track A `M-FP2-B5-SM120`.
  - `Opus W10-D02` online sparse drafter bias (`TF_FLASHNEXT_DRAFTER_BIAS=1`, `2917e69d98`), verified live on `sm_121` after fixing `Drafter.noteVerify` / `Drafter.restart` slot-bias lifetime in `cuda_dflash.zig`.
  - `Opus 5.5`, `Gemini 4 Neon`, `Grok 4.7`, and `Astra 6.2` frontier research dossiers.
