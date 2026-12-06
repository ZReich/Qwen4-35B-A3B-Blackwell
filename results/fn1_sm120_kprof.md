# FN-1 `TF_KPROF=1` Kernel Profile — `flashnext` + `DFlash2` on `sm_120`

**Image / Commit:** `tensorfold-qwen4:fn-sm120-r1` (`7eb5b8891675`)  
**Config:** `TF_KPROF=1 TF_KPROF_EVERY=1500 TF_FLASHNEXT_DFLASH_GRAPH=0 TF_FLASHNEXT_WINDOW_GRAPH=0 TF_FLASHNEXT_DECODE_GRAPH=0`  
**Uncaptured Profile Speeds (`1× C1` First):** **`C1=193.42`** (vs `173.82` FN-0, `+11.3%`), `C2=328.17`, `C3=445.73` (vs `424.99` FN-0), **`PF32k=13061.42`** (vs `12,419.03` FN-0, `+5.2%`).

## Upstream Attribution & Credits
- **TensorFold Engine:** ashhart/TensorFold (Apache-2.0; pre-0.6.0 code MIT), pinned commit 3d0b1b5043a04b595c9ec5241af0f731054613df
- **FlashNext Qwen4 Recipe:** devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold (Apache-2.0, adapted from MiaAI-Lab DGX Spark TensorFold recipes and z-lab/dflash MIT), patches/0001..0011
- **DFlash2 Draft Model:** RadixArk/Qwen4-35B-A3B-Dflash2 unmodified 5-layer causal block-diffusion drafter weights at pinned revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 (model.safetensors sha256: 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d)

---

### 1. `1× C1` Single-Stream Decode (161 blocks, 2647.70 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 604.39 | 22.83% | 23259 | 25.99 |
| 2 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 406.39 | 15.35% | 7936 | 51.21 |
| 3 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 176.15 | 6.65% | 8095 | 21.76 |
| 4 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 158.08 | 5.97% | 18687 | 8.46 |
| 5 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 157.95 | 5.97% | 16183 | 9.76 |
| 6 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 137.53 | 5.19% | 7936 | 17.33 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 127.35 | 4.81% | 5234 | 24.33 |
| 8 | `tf_route_logits_few` | 108.74 | 4.11% | 7896 | 13.77 |
| 9 | `fn_hc_dense_mix8` | 78.36 | 2.96% | 16072 | 4.88 |
| 10 | `tf_route_topk` | 61.08 | 2.31% | 7936 | 7.70 |
| 11 | `fn_hc_reduce_act` | 58.46 | 2.21% | 16072 | 3.64 |
| 12 | `fn_hc_normalize_cols` | 58.39 | 2.21% | 16072 | 3.63 |
| 13 | `fn_gdn_rows_late` | 50.74 | 1.92% | 5923 | 8.57 |
| 14 | `tf_qmmf_shared16_half` | 50.21 | 1.90% | 7896 | 6.36 |
| 15 | `_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_` | 43.75 | 1.65% | 7936 | 5.51 |

### 2. Concurrent Multi-Lane Decode (`C2`+`C3`) (371 blocks, 6691.60 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 1145.72 | 17.12% | 47104 | 24.32 |
| 2 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 1112.37 | 16.62% | 17796 | 62.51 |
| 3 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 505.33 | 7.55% | 17796 | 28.40 |
| 4 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 380.21 | 5.68% | 37127 | 10.24 |
| 5 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 363.23 | 5.43% | 16684 | 21.77 |
| 6 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 328.38 | 4.91% | 33217 | 9.89 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 234.37 | 3.50% | 5140 | 45.60 |
| 8 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 227.32 | 3.40% | 8693 | 26.15 |
| 9 | `tf_route_logits_few` | 224.02 | 3.35% | 16276 | 13.76 |
| 10 | `fn_hc_dense_mix8` | 177.81 | 2.66% | 36037 | 4.93 |
| 11 | `fn_gdn_lanes_chain` | 155.44 | 2.32% | 12570 | 12.37 |
| 12 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 142.90 | 2.14% | 8117 | 17.61 |
| 13 | `tf_route_topk` | 137.43 | 2.05% | 17796 | 7.72 |
| 14 | `fn_hc_reduce_act` | 136.54 | 2.04% | 36038 | 3.79 |
| 15 | `tf_qmmf_shared16_half` | 135.57 | 2.03% | 16276 | 8.33 |

### 3. `PF32k` Uncached Prefill (11 blocks, 2463.50 ms)

| Rank | Kernel | Time (ms) | Share | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `fn_gdn_rows` | 470.78 | 19.11% | 300 | 1569.27 |
| 2 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 282.89 | 11.48% | 440 | 642.93 |
| 3 | `fn_attn_fused_kv8` | 272.25 | 11.05% | 330 | 825.00 |
| 4 | `_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 226.70 | 9.20% | 330 | 686.97 |
| 5 | `fn_hcn_down3` | 163.82 | 6.65% | 800 | 204.78 |
| 6 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 152.14 | 6.18% | 440 | 345.77 |
| 7 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 141.97 | 5.76% | 451 | 314.79 |
| 8 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 122.16 | 4.96% | 922 | 132.49 |
| 9 | `fn_hcn_up3` | 114.65 | 4.65% | 880 | 130.28 |
| 10 | `fn_hc_writeback_moe` | 87.71 | 3.56% | 516 | 169.98 |
| 11 | `_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii` | 69.89 | 2.84% | 1220 | 57.29 |
| 12 | `fn_gdn_fused` | 58.57 | 2.38% | 60 | 976.17 |
| 13 | `fn_gdn_front` | 47.69 | 1.94% | 300 | 158.97 |
| 14 | `fn_hc_writeback_slices` | 44.79 | 1.82% | 527 | 84.99 |
| 15 | `tf_qmmf_shared64` | 27.29 | 1.11% | 440 | 62.02 |

## Key Kernel Takeaways (`FN-1` -> `FN-2`)
1. **GDN Prefill (`-38.5%` per call):** Replaced `fn_gdn_fused` (`32.61%`, `842.28 ms`, `2,552.36 us/call`, `32` CTAs) with `fn_gdn_front` + `fn_gdn_rows` (`256` CTAs) + `fn_gdn_norm`, cutting GDN to **`19.11%` (`470.78 ms`, `1,569.27 us/call`)**!
2. **Decode #1 Bottleneck (`FN-2` Target):** BF16 `qmmf_kernel` dense projections (~`46%` of `C1`) -> port MXFP8/NVFP4 dense (`PR #6554`) + Blackwell CUTLASS MoE (`20.5%` `C1`).
3. **Prefill #2 & #3 Targets:** `fp8_expert_prompt_kernel` (`17.66%`) and `fn_attn_fused_kv8` (`11.05%`) + `qmmf_prompt` (`19.9%`).
