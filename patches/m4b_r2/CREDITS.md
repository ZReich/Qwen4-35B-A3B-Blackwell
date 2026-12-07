# Credits and Attributions (`patches/m4b_r2/`)

This archived Phase-1 `sm_121` DGX Spark Round 2 (`M4B-R2`) patch series builds on:

- **ashhart/TensorFold** (`@ashxhart` on X, `https://github.com/ashhart/TensorFold`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`).
- **Qwen/Qwen4-35B-A3B-FP8** (`@Alibaba_Qwen` on X, `https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8`): Apache-2.0.
- **HybridQuant** (`Minseok Shin`, `https://arxiv.org/abs/2611.38968`, `arXiv Non-exclusive 1.0` / `skytinstone/hybridquant`, `MIT`): `F32` GDN recurrent state default (`C11`).
- **ZReich/local-ai-lab** (`https://github.com/ZReich/local-ai-lab`): Apache-2.0. `EXP-072b` fused HC, `Patch 0094/0098` `JSON-DUAL-SAM16` & `DIFF-MIRROR`, `FR-B1-S22` GPU-direct FP8 PLE gather, and `fn_qsa_scores_4x4`.
