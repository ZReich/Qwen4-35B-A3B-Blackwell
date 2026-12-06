# FN-2+ `TF_KPROF=1` Kernel Profile — `flashnext` + `DFlash2` on `sm_120`

**Image / Commit:** `tensorfold-qwen4:fn-sm120-r2` (`a6d86e3bb6`)  
**Config:** `TF_KPROF=1 TF_KPROF_EVERY=20000`  
**Uncaptured Profile Speeds (`1x C1` First):** **`C1=274.99`**, `C2=390.64`, `C3=470.29`, `S1=229.94`, `S2=283.92`, `DEC_GEO=318.90`, **`PF32k=12829.14`**.

## Upstream Attribution & Credits
- **TensorFold Engine:** ashhart/TensorFold (Apache-2.0; pre-0.6.0 code MIT), pinned commit `3d0b1b5043a04b595c9ec5241af0f731054613df` + selective `PR #6554` loaders
- **FlashNext Qwen4 Recipe:** devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold (Apache-2.0, adapted from MiaAI-Lab DGX Spark TensorFold recipes and z-lab/dflash MIT), `W6-U04`, `FR-B2-07`
- **DFlash2 Draft Model:** RadixArk/Qwen4-35B-A3B-Dflash2 unmodified 5-layer causal block-diffusion drafter (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`)

---

### 1. `1x C1` Single-Stream Decode (Window 0: 20000 launches, 234.90 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 44.21 | 18.80% | 672 | 65.79 |
| 2 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 23.18 | 9.90% | 1537 | 15.08 |
| 3 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 20.51 | 8.70% | 672 | 30.53 |
| 4 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 12.38 | 5.30% | 567 | 21.83 |
| 5 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 12.36 | 5.30% | 1171 | 10.56 |
| 6 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 11.12 | 4.70% | 1122 | 9.91 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 7.93 | 3.40% | 363 | 21.85 |
| 8 | `tf_route_logits_few` | 7.65 | 3.30% | 553 | 13.83 |
| 9 | `fn_hc_dense_mix8` | 6.76 | 2.90% | 1362 | 4.96 |
| 10 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 5.39 | 2.30% | 165 | 32.64 |
| 11 | `_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 5.29 | 2.30% | 16 | 330.79 |
| 12 | `fn_hc_reduce_act` | 5.26 | 2.20% | 1362 | 3.86 |
| 13 | `tf_route_topk` | 5.15 | 2.20% | 673 | 7.66 |
| 14 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 5.11 | 2.20% | 330 | 15.49 |
| 15 | `fn_hc_normalize_cols` | 5.05 | 2.10% | 1362 | 3.71 |

### 2. Multi-Lane Decode `C3` Slice (Window 4: 100000 launches, 285.60 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 57.42 | 20.10% | 680 | 84.44 |
| 2 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 31.82 | 11.10% | 1464 | 21.73 |
| 3 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 29.28 | 10.30% | 680 | 43.06 |
| 4 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 20.86 | 7.30% | 1332 | 15.66 |
| 5 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 20.34 | 7.10% | 1164 | 17.47 |
| 6 | `fn_gdn_lanes_chain` | 10.89 | 3.80% | 510 | 21.36 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 9.61 | 3.40% | 425 | 22.60 |
| 8 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 8.50 | 3.00% | 554 | 15.35 |
| 9 | `tf_route_logits` | 7.64 | 2.70% | 480 | 15.93 |
| 10 | `fn_hc_dense_mix8` | 6.80 | 2.40% | 1376 | 4.95 |
| 11 | `tf_qmmf_shared32` | 5.98 | 2.10% | 480 | 12.45 |
| 12 | `fn_hc_reduce_act` | 5.43 | 1.90% | 1376 | 3.94 |
| 13 | `tf_route_topk` | 5.20 | 1.80% | 679 | 7.66 |
| 14 | `fn_hc_normalize_cols` | 5.06 | 1.80% | 1377 | 3.67 |
| 15 | `fn_head_rerank_top64` | 4.74 | 1.70% | 17 | 278.81 |

### 3. `PF32k` Uncached Prefill (Window 7: 160000 launches, 2631.30 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `fn_gdn_rows` | 487.02 | 18.50% | 300 | 1623.39 |
| 2 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 294.06 | 11.20% | 440 | 668.32 |
| 3 | `fn_attn_fused_kv8` | 283.62 | 10.80% | 330 | 859.46 |
| 4 | `_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 237.20 | 9.00% | 330 | 718.78 |
| 5 | `fn_hcn_down3` | 172.56 | 6.60% | 800 | 215.70 |
| 6 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 158.38 | 6.00% | 440 | 359.94 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 146.34 | 5.60% | 451 | 324.47 |
| 8 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 128.43 | 4.90% | 922 | 139.29 |
| 9 | `fn_hcn_up3` | 121.26 | 4.60% | 880 | 137.80 |
| 10 | `fn_hc_writeback_moe` | 90.58 | 3.40% | 611 | 148.25 |
| 11 | `_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii` | 73.92 | 2.80% | 1220 | 60.59 |
| 12 | `fn_gdn_fused_sv8` | 66.11 | 2.50% | 30 | 2203.74 |
| 13 | `fn_gdn_front` | 49.05 | 1.90% | 300 | 163.50 |
| 14 | `fn_hc_writeback_slices` | 46.07 | 1.80% | 620 | 74.31 |
| 15 | `tf_qmmf_shared64` | 28.68 | 1.10% | 440 | 65.19 |
