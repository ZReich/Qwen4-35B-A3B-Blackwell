# `patches/m4c/` — Frozen Unified Adaptive `sm_120` + `sm_121` + `EXL3` Patch Series

Pure-LF `git format-patch` series (`1c96900d2d..86f911d076de79a27afec591342014279ef9241f`) unifying:
- **Track A (`sm_120` FP8)**: `1c96900d2d` (`RTX PRO 6000 Max-Q`, `188 SMs`, `<= 300.00 W`)
- **Track B (`sm_121` FP8)**: `510e67aec` (`DGX Spark GB10`, `48 SMs`, `273 GB/s` UMA)
- **Track C (`<= 24 GiB` `EXL3-3090-v1`)**: `a33061edac` (`MQ3B2`, `sealkv3 + KV_FP8_MASK`, `HeadSlot` dual Device/Host BF16 rerank)
- **DFlash2 V65K (`AUTO-ON` for `sm >= 120`)**: `SSHdotCodes` `65,024` static + `512` cold-token FIFO ring `NVFP4` draft vocab + `top16` BF16 rerank against resident `head_slots`, enabled automatically on `sm >= 120` and overridable via `TF_FLASHNEXT_DFLASH_V65K=0`.

## Patch Series (`1c96900d2d..86f911d076de79a27afec591342014279ef9241f`)
1. `0001-feat-flashnext-merge-Tracks-A-B-C-unified-adaptive-s.patch` (`5a48b8c284`): Unified adaptive `sms < 96` silicon gates, Zig `0.17.0 -O ReleaseFast` safety fixes, `EXL3` + `sealkv3` + `HeadSlot` dual rerank, and `cuda_dflash_scratch.zig` extraction.
2. `0002-feat-flashnext-merge-opt-in-TF_FLASHNEXT_DFLASH_V65K.patch` (`7b61727ee1`): `TF_FLASHNEXT_DFLASH_V65K` (`65K+512` `NVFP4` + `top16` BF16 rerank) integration (`Inspired-by: SSHdotCodes`).
3. `0003-feat-flashnext-flip-TF_FLASHNEXT_DFLASH_V65K-to-AUTO.patch` (`86f911d076`): Flip `TF_FLASHNEXT_DFLASH_V65K` to `AUTO-ON` (`sm >= 120`, overridable via `=0`), add `sm >= 120` & override unit tests, and complete `CREDITS.md` attributions (`Inspired-by: SSHdotCodes`, `Credit: tonyd2wild`).

## Apply & Build
```bash
git checkout 1c96900d2d
git am /path/to/patches/m4c/000*.patch
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=ReleaseFast -Dsm=120,121 -Dnative-fp-decode=true fatbins native
```

## Verification Gates on Frozen Commit `86f911d076de79a27afec591342014279ef9241f`
- `python3 tools/pr_check.py --base 1c96900d2d`: `0 error(s)` (`0` new lean findings, `0` new import cycle/cross-family edges)
- `python3 tools/zig/env_names.py`: `889 variables read, 0 problems`
- 11 FlashNext host test suites: `44/44 steps succeeded; 484/484 tests passed`
- 15-suite uncached host run: `114/114 steps succeeded; 1218/1226 tests passed` (`8` platform/hardware-conditional `SkipZigTest` entries: macOS-only `checkpoint_file_cache` / `safetensors_copied_test`, Windows-only `cuda_memory`, and `TF_CLUSTER_PROBES`-gated `topology`)
- 7-SM `nvcc --ptxas-options=-v` (`sm_80..sm_121a`): `0 B` stack frame / `0 B` spill stores / `0 B` spill loads across `flashnext_dflash.cu` (`-O3`), `flashnext_batch.cu` (`-O3 --fmad=false`), `flashnext_attn.cu`, `flashnext_hc.cu`, `fp8_experts.cu`, `exl3_experts.cu`, `exl3_mxfp8.cu`
- `python scripts/privacy_check.py`: `OK: 0 CRLF files, 0 privacy leaks.`

See [`CREDITS.md`](CREDITS.md) for full open-source and community attributions.
