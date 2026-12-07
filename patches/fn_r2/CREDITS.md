# Credits and Attributions (`patches/fn_r2/`)

This Track A Round 2 (`FN-2+`) `flashnext` + `DFlash2` patch series (`7eb5b8891675..a6d86e3bb6`) on `sm_120` (NVIDIA RTX PRO 6000 Blackwell Max-Q, `<= 300.00 W`) builds directly on:

- **ashhart/TensorFold** (`@ashxhart` on X, `https://github.com/ashhart/TensorFold`, `PR #6554` / `7eb5b8891675` base): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`).
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, adapted from **MiaAI-Lab**, `@MiaAI_lab` on X): Apache-2.0.
- **Qwen/Qwen4-35B-A3B-FP8** (`@Alibaba_Qwen` on X, `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`): Apache-2.0.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`): Unspecified in HF card; derived from Apache-2.0 Qwen4.
- **z-lab/dflash** (Jian Chen, Yesheng Liang, Zhijian Liu, `https://github.com/z-lab/dflash`): MIT.
- **tonyd2wild** (`https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark`, MIT) & **sojufx** (`https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe`, Apache-2.0): Related MXFP8 `lm_head` explorations paired here with `FR-B2-07` exact Top-64 BF16 rerank (`fn_head_rerank_top64`).
- **ZReich/local-ai-lab** & Frontier (`W6-U04 GITTINS-BLOCK`, `FR-B2-07`, `PLE_GPU AUTO-ON`, `7-SM 0 B spill` fixes): Apache-2.0.
