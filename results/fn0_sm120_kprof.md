# FN-0 `TF_KPROF=1` Kernel Profile — `flashnext` + `DFlash2` on `sm_120`

**Image / Commit:** `tensorfold-qwen4:fn-sm120-base` (`fffd1b7f4a85`)  
**Config:** `TF_KPROF=1 TF_KPROF_EVERY=1500 TF_FLASHNEXT_DFLASH_GRAPH=0 TF_FLASHNEXT_WINDOW_GRAPH=0`  
**Uncaptured Profile Run Speeds:** `C1=173.82`, `C3=424.99`, `DEC_GEO=239.45`, `PF32k=12419.03 tok/s`.

## Upstream Attribution & Credits
- **TensorFold Engine (`ashhart/TensorFold`, Apache-2.0; pre-0.6.0 code MIT):** Core Zig inference runtime (`tensorfold-native`), `flashnext` CUDA/Zig architecture, `Fp8Experts`, `qmmf`, and `DFlash2` engine infrastructure by Ash Hart and the TensorFold contributors (`https://github.com/ashhart/TensorFold`, pinned commit `3d0b1b5043a04b595c9ec5241af0f731054613df`).
- **Qwen4-35B-A3B-FP8 Flash Next Recipe (`devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, Apache-2.0, adapted from `MiaAI-Lab`):** `patches/0001..0011` admitting official `Qwen/Qwen4-35B-A3B-FP8` block-FP8 checkpoints, `1M`-context FP8 KV cache, native `DFlash2` CUDA graphs, and Blackwell vectorized FP8 MoE experts (`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`, adapted from `MiaAI-Lab` DGX Spark TensorFold recipes and `z-lab/dflash` MIT).
- **DFlash2 Draft Model (`RadixArk/Qwen4-35B-A3B-Dflash2`):** Unmodified 5-layer causal block-diffusion drafter weights used at pinned HuggingFace revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`).

---

### 1. C1 Single-Stream Decode (94 blocks, 1511.80 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 350.78 | 23.20% | 13424 | 26.13 |
| 2 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 232.52 | 15.38% | 4631 | 50.21 |
| 3 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 101.74 | 6.73% | 4663 | 21.82 |
| 4 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 91.48 | 6.05% | 9329 | 9.81 |
| 5 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 83.91 | 5.55% | 10806 | 7.77 |
| 6 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 75.55 | 5.00% | 4631 | 16.31 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 70.81 | 4.68% | 3068 | 23.08 |
| 8 | `tf_route_logits_few` | 61.14 | 4.04% | 4550 | 13.44 |
| 9 | `fn_hc_dense_mix8` | 44.29 | 2.93% | 9376 | 4.72 |
| 10 | `tf_route_topk` | 35.90 | 2.37% | 4630 | 7.75 |
| 11 | `fn_hc_reduce_act` | 35.04 | 2.32% | 9376 | 3.74 |
| 12 | `fn_hc_normalize_cols` | 34.19 | 2.26% | 9376 | 3.65 |
| 13 | `fn_gdn_rows_late` | 27.01 | 1.79% | 3382 | 7.99 |
| 14 | `tf_qmmf_shared16_half` | 26.51 | 1.75% | 4550 | 5.83 |
| 15 | `_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_` | 26.06 | 1.72% | 4630 | 5.63 |

### 2. Concurrent Multi-Lane Decode (C2/C3/S2) (298 blocks, 5093.20 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 1020.12 | 20.03% | 41391 | 24.65 |
| 2 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 813.97 | 15.98% | 14271 | 57.04 |
| 3 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 348.26 | 6.84% | 14271 | 24.40 |
| 4 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 318.50 | 6.25% | 14601 | 21.81 |
| 5 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 306.79 | 6.02% | 32761 | 9.36 |
| 6 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 287.76 | 5.65% | 29096 | 9.89 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 196.26 | 3.85% | 8029 | 24.44 |
| 8 | `tf_route_logits_few` | 195.23 | 3.83% | 14243 | 13.71 |
| 9 | `fn_hc_dense_mix8` | 141.17 | 2.77% | 28900 | 4.88 |
| 10 | `fn_gdn_lanes_chain` | 116.37 | 2.28% | 10620 | 10.96 |
| 11 | `tf_route_topk` | 109.97 | 2.16% | 14271 | 7.71 |
| 12 | `tf_qmmf_shared16_half` | 109.95 | 2.16% | 14243 | 7.72 |
| 13 | `fn_hc_reduce_act` | 109.23 | 2.14% | 28900 | 3.78 |
| 14 | `fn_hc_normalize_cols` | 103.41 | 2.03% | 28900 | 3.58 |
| 15 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 87.21 | 1.71% | 708 | 123.18 |

### 3. PF32k Uncached Prefill (10 blocks, 2582.70 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `fn_gdn_fused` | 842.28 | 32.61% | 330 | 2552.36 |
| 2 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 266.80 | 10.33% | 440 | 606.36 |
| 3 | `fn_attn_fused_kv8` | 255.13 | 9.88% | 330 | 773.12 |
| 4 | `_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 209.64 | 8.12% | 330 | 635.27 |
| 5 | `fn_hcn_down3` | 154.28 | 5.97% | 800 | 192.85 |
| 6 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 139.76 | 5.41% | 440 | 317.64 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 133.85 | 5.18% | 451 | 296.78 |
| 8 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 112.20 | 4.34% | 922 | 121.69 |
| 9 | `fn_hcn_up3` | 111.54 | 4.32% | 880 | 126.75 |
| 10 | `fn_hc_writeback_moe` | 82.34 | 3.19% | 488 | 168.73 |
| 11 | `_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii` | 65.66 | 2.54% | 1228 | 53.47 |
| 12 | `fn_hc_writeback_slices` | 44.41 | 1.72% | 499 | 89.00 |
| 13 | `tf_qmmf_shared64` | 24.94 | 0.97% | 440 | 56.68 |
| 14 | `fn_qsa_select` | 23.65 | 0.92% | 1305 | 18.12 |
| 15 | `tf_route_logits_wide` | 20.50 | 0.79% | 440 | 46.59 |


## Key Bottlenecks for `FN-1` & `FN-2+`
1. **Prefill #1 Bottleneck — `fn_gdn_fused` (`32.61%`, `2,552.36 us/call`):** Launches only `32` CTAs on `188` SMs (`17.0%` utilization). `CFL-HORIZON` / multi-CTA GDN prefill split targets `2x-3x` prefill speedup!
2. **Decode #1 Bottleneck — BF16 `qmmf_kernel` Dense Projections (`46.21%` top variants in `C1`):** Cherry-picking `PR #6554` MXFP8/NVFP4 dense projections cuts dense DRAM traffic `~1.8x-2.0x`.
3. **Decode #2 Bottleneck — `fp8_expert_kernel` MoE (`20.38%` in `C1`, `22.82%` concurrent):** `FREE_RIDE` MoE on `DFlash2` verify windows (`n >= 2`) + `W5-D2` pad-row verify.
4. **Decode Launch Overhead — Unfused Decode HC (`10.5%` in `C1`):** `fn_hc_dense_mix8` + `fn_hc_reduce_act` + `fn_hc_normalize_cols` + `fn_hc_writeback_*` (`EXP-072b` fusion).
5. **QSA & Attention (`12.42%` in `PF32k`):** `fn_attn_fused_kv8` (`9.88%`) + `qsa_tile::scores<8,4>` (`2.54%`, wire `fn_qsa_scores_4x4` for low rows).
6. **188-SM Runtime Defaults:** `TF_FLASHNEXT_PLE_IO=pread -> mmap`, `TF_FLASHNEXT_GATHER_EARLY=1`, `TF_FLASHNEXT_DECODE_GRAPH=1`, `DFlash2 CH=16 -> 48..64`, `plain_streams` cap at high concurrency, and `FR-B2-39` cross-step Hot-PLE cache.
