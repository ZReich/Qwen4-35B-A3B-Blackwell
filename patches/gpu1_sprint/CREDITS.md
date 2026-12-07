# Credits and Attributions (`patches/gpu1_sprint/`)

This `TF_FLASHNEXT_DFLASH_V65K` (`65K+512` L2-pinned NVFP4 `DFlash2` draft vocabulary + `top16` BF16 rerank) prototype patch (later integrated into `patches/m4c/` as `AUTO-ON` for `sm >= 120`) builds on:

- **SSHdotCodes** (`https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000`): Apache-2.0. `65K+512` draft-vocab L2-residency concept adapted into `TF_FLASHNEXT_DFLASH_V65K`.
- **ashhart/TensorFold** (`@ashxhart` on X, `https://github.com/ashhart/TensorFold`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`).
- **RadixArk/Qwen4-35B-A3B-Dflash2** (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`, `cb9d9b2187`): Unspecified in HF card; derived from Apache-2.0 Qwen4.
- **z-lab/dflash** (`https://github.com/z-lab/dflash`): MIT.
