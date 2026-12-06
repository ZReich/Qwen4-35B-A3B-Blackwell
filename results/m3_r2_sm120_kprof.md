# M3 Round 2 `TF_KPROF=1` Profile (`sm_120`, GPU 1 `:8882`)

- **Candidate Image:** `tensorfold-qwen4:m3-r2-sm120` (`d64efb450`, `TF_QWEN4_DENSE_FP8=safe` locked)
- **Control Reference:** `tensorfold-qwen4:m3-r2a-sm120` (`321825bca`) / `results/m3_r1_sm120_kprof.md`
- **`PF32k` Throughput (with `TF_KPROF=1` overhead):** `2462.85` tok/s
- **GPU 1 Power (`r2_kprof_pwr.csv`):** avg `107.99 W`, max `195.48 W` (`<= 300.00 W` cap)

## Decode `C1` (`seen_launches=600,000`, `total_ms=1776.8`)
| Kernel | Time (ms) | % | Calls | us/call |
|---|---:|---:|---:|---:|
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 390.02 | 22.0% | 19,145 | 20.37 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 256.37 | 14.4% | 4,826 | 53.12 |
| `_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 161.96 | 9.1% | 14,359 | 11.28 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 148.32 | 8.3% | 9,813 | 15.11 |
| `tf_qmmf_group_fp8_c` | 106.39 | 6.0% | 4,787 | 22.22 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 102.21 | 5.8% | 10,889 | 9.39 |
| `qwen4_hc_writeback_norm` | 82.97 | 4.7% | 9,854 | 8.42 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 68.53 | 3.9% | 4,826 | 14.20 |
| `qwen4_gdn_chain` | 64.73 | 3.6% | 3,620 | 17.88 |
| `qwen4_hc_activation` | 52.23 | 2.9% | 14,720 | 3.55 |
| `q4_route` | 50.36 | 2.8% | 4,866 | 10.35 |
| `qwen4_hc_dense_mix8_clean` | 39.81 | 2.2% | 9,854 | 4.04 |
| `_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 28.38 | 1.6% | 4,786 | 5.93 |
| `tf_qmmf_group_bf16_half_c` | 27.87 | 1.6% | 3,590 | 7.76 |
| `_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_` | 22.41 | 1.3% | 4,826 | 4.64 |

## Decode `C3` (`seen_launches=750,000`, `total_ms=1688.8`)
| Kernel | Time (ms) | % | Calls | us/call |
|---|---:|---:|---:|---:|
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 334.93 | 19.8% | 16,544 | 20.24 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 227.30 | 13.5% | 4,176 | 54.43 |
| `qwen4_gdn_chain` | 139.00 | 8.2% | 9,393 | 14.80 |
| `_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 138.75 | 8.2% | 12,407 | 11.18 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 124.78 | 7.4% | 8,479 | 14.72 |
| `tf_qmmf_group_fp8_c` | 91.91 | 5.4% | 4,136 | 22.22 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 89.06 | 5.3% | 9,409 | 9.47 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 76.47 | 4.5% | 4,176 | 18.31 |
| `qwen4_hc_writeback_norm` | 71.75 | 4.2% | 8,456 | 8.48 |
| `q4_route` | 45.86 | 2.7% | 4,176 | 10.98 |
| `qwen4_hc_activation` | 44.15 | 2.6% | 12,632 | 3.49 |
| `fn_attn_chunks_one` | 43.04 | 2.5% | 3,132 | 13.74 |
| `qwen4_hc_dense_mix8_clean` | 34.81 | 2.1% | 8,456 | 4.12 |
| `_ZN7tf_qmmf11qmmf_kernelILi1ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 25.59 | 1.5% | 4,136 | 6.19 |
| `qwen4_hc_pointwise` | 24.87 | 1.5% | 7,308 | 3.40 |

## Prefill `PF32k` (`seen_launches=60,000`, `total_ms=1772.1`)
| Kernel | Time (ms) | % | Calls | us/call |
|---|---:|---:|---:|---:|
| `qwen4_gdn_wy_scan_64` | 334.27 | 18.9% | 299 | 1117.97 |
| `_ZN7tf_qmmf11qmmf_kernelILi1ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 333.89 | 18.8% | 2,087 | 159.99 |
| `fn_attn_chunks_one` | 219.08 | 12.4% | 99 | 2212.96 |
| `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 191.77 | 10.8% | 398 | 481.84 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 142.11 | 8.0% | 2,395 | 59.34 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 96.73 | 5.5% | 1,499 | 64.53 |
| `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 95.84 | 5.4% | 398 | 240.81 |
| `fn_qsa_scores_4x4` | 66.50 | 3.8% | 99 | 671.74 |
| `qwen4_gdn_wy_prepare_64` | 52.73 | 3.0% | 299 | 176.35 |
| `qwen4_hc_pointwise` | 38.44 | 2.2% | 496 | 77.51 |
| `qwen4_hc_writeback_norm` | 37.92 | 2.1% | 804 | 47.17 |
| `qwen4_hc_dense_mix8_clean` | 30.84 | 1.7% | 804 | 38.36 |
| `qwen4_gdn_prep_qk_64` | 18.35 | 1.0% | 298 | 61.56 |
| `q4_mix` | 15.42 | 0.9% | 397 | 38.83 |
| `fn_attn_merge` | 14.49 | 0.8% | 99 | 146.34 |
