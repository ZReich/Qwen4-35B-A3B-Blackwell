# `patches/m4_trackb/`

Track B (`flashnext` + `RadixArk/Qwen4-35B-A3B-Dflash2`) optimization patch series for **`Qwen/Qwen4-35B-A3B-FP8`** on NVIDIA DGX Spark GB10 (`sm_121`, **48 SMs**, `24.0 MiB` L2, `273 GB/s` LPDDR5X, `121.6 GiB` UMA) with unified adaptive silicon guards (`sms >= 96` vs `sms < 96`) for `sm_120` / `sm_121` parity.

## Exact Commit Base & Provenance
1. **Engine Base**: `ashhart/TensorFold` @ `3d0b1b5043a04b595c9ec5241af0f731054613df` (Apache-2.0 / pre-0.6.0 MIT; `LICENSE`, `LICENSES/MIT.txt`, `NOTICE`, and `THIRD_PARTY_NOTICES.md` preserved intact).
2. **External Qwen4 `flashnext` + `DFlash2` Stack**: `devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold` `patches/0001..0011` (`b3fca3c08..871a4719fed12d47c45fe43ed95b95bf140eba14`, Apache-2.0, adapted from `MiaAI-Lab`).
3. **Upstream `831997cab` Cherry-Picks (7 zero-cost fixes)**:
   - `79e6a7c10` (`c64f30a6e`): `sample_topk_rows.cuh` + `sample.zig` (`tf_topk_merge_rows`)
   - `35257a3f4` (`d5cca5aa0`), `6b682eab6` (`a381881b9`), `f5d25a599` (`c26ad7eea`), `11482e5ab` (`d79493aa8`), `06aa81b90` (`707b3a404`), `96541f834` (`15ebd3e84`): `reply_stops.zig` & incremental stream scan fixes.
4. **Attribution Commit**: `1a3913458` (`CREDITS.md` included in this directory).
5. **Track B Optimization Series (`1a3913458..2989cc40d`, commits `ef409d3bc..2989cc40d`)**:
   - `0001` (`ef409d3bc`): `tb1-a` — eliminate `fn_hc_writeback_norm_moe` `8B/8B/4B` register spills, relax HC fusion `n >= 1`, add `fn_hc_dense_mix8_clean`.
   - `0002` (`5af39dc68`): `tb1-b` — `fn_qsa_scores_4x4*` for `sms < 96` (`sm_121`, `0 B` spills across all 7 SMs) + `TF_FLASHNEXT_GATHER_EARLY=true` (`FR-B2-39`).
   - `0003` (`b0e0f91a4`): `tb1-c` — `JSON-DUAL-SAM16` + `DIFF-MIRROR` CPU copy proposers (`JsonCopy.ProposerApi`, `first_copy_rows=16`, `sm120`/`sm121` cost tables).
   - `0004` (`0ca0ca8aa`): `tb2-a` — zero-spill SMEM-burst GDN `--fmad=false` fix + `W7-NEON-09` Split-V (`sms >= 96 ? 8 : 1`) + `KREG=1` + `<64`-tok copy bypass, keeping `F32` GDN state (`C11`) & exact `512`-block QSA indexer (`C15`).
   - `0005` (`a3ae6bd1f`): `tb2-b` — `FR-B1-S22` auto-budgeted GPU-direct FP8 PLE (`pread` fallback on `1M x C4`), `.priced=true` copy fix, and `sm_121` `TF_FLASHNEXT_FP8_LB1=1`.
   - `0006` (`a0c0856f0`): `tb2-c` — super-linear `W6-U04 GITTINS-BLOCK` + `W6-NEON-09 L35-ASYNC-DFLASH` (`cuda_window_graph` overlap).
   - `0007` (`2989cc40d`): `tb2-c` — `TF_FLASHNEXT_HEAD_FP8=1` (`lm_head` BF16->MXFP8) + `FR-B2-07` (`fn_head_rerank_top64` exact BF16 Top-96 candidate rerank preserving 6/6 bit-identical SHAs to BF16).

## Apply
```bash
git checkout 1a3913458
git am /path/to/patches/m4_trackb/000*.patch
```

## Build (`sm_121`, 48 SMs)
```bash
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dsm=121 -Dnative-fp-decode=true fatbins native
```

## Explicit Attribution
- `ashhart/TensorFold` (Apache-2.0 / pre-0.6.0 MIT; `LICENSE`, `LICENSES/MIT.txt`, `NOTICE`, `THIRD_PARTY_NOTICES.md` preserved)
- `devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold` (Apache-2.0, adapted from `MiaAI-Lab`)
- `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`) & `z-lab/dflash` (MIT)
- `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0)
- Frontier contributors: `Astra 6.2`, `Gemini 4 Neon`, `Opus 5.5`, `Grok 4.7`
