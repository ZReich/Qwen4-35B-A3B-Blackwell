# Credits and Attributions (`patches/fn_r1/`)

This Track A Round 1 (`FN-1`) `flashnext` + `DFlash2` patch series (`3d0b1b5043..7eb5b8891675`) on `sm_120` (NVIDIA RTX PRO 6000 Blackwell Max-Q, `<= 300.00 W`) builds directly on:

- **ashhart/TensorFold** (`@ashxhart` on X, `https://github.com/ashhart/TensorFold`, base `3d0b1b5043a04b595c9ec5241af0f731054613df`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`). Native Zig + CUDA (`flashnext`) engine, `qmmf`, `DFlash2` infra, `TF_KPROF` profiler.
- **devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, adapted from **MiaAI-Lab**, `@MiaAI_lab` on X): Apache-2.0. `flashnext` + `DFlash2` foundation (`patches/0001..0011` on `3d0b1b50`).
- **Qwen/Qwen4-35B-A3B-FP8** (`@Alibaba_Qwen` on X, `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`): Apache-2.0.
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`): Unspecified in HF card; derived from Apache-2.0 Qwen4.
- **z-lab/dflash** (Jian Chen, Yesheng Liang, Zhijian Liu, `https://github.com/z-lab/dflash`): MIT. DFlash block-diffusion speculative decoding method.
- **ZReich/local-ai-lab** (Zach Reichert, `https://github.com/ZReich/local-ai-lab`): Apache-2.0. `JSON-DUAL-SAM16`, `DIFF-MIRROR`, `fn_qsa_scores_4x4` `0 B` spill fix, 256-CTA `fn_gdn_rows` prefill, and `188`-SM `sm_120` runtime tuning.
