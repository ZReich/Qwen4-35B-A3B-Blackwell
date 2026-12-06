# M3 Round 1 `TF_KPROF=1` Profile (`sm_120`, GPU 1 `:8882`)

- **Candidate Image:** `tensorfold-qwen4:m3-r1-sm120`
- **Baseline Reference:** `results/m2_sm120_kprof.md` (`tensorfold-qwen4:m2-sm120`)
- **`PF32k` Throughput (with `TF_KPROF=1` overhead):** `2371.25 tok/s` (`[2370.56, 2371.94]`, up from `190.23 tok/s`)

## Before vs. After Summary (M2 -> M3 Round 1)
- **`tf_qwen4_projection`:** Eliminated (`70.75%` C1 / `71.57%` C3 / `80.05%` PF32k -> **`0.0%`**); replaced by `tf_qmmf` (`qmmf.Lane`) + `tf_qmmf_group_bf16_c` / `half_c` (`qmmf_group`).
- **`q4_route`:** **`80.75 us/call` (`9.99%` C1)** -> **`10.41 us/call` (`3.1%` C1)** (~7.8x faster, 1-warp 32-lane parallel top-8).
- **Prefill Chunk Width & Chunk-WY:** `window=16` -> `prefill_rows=2048` (`head_last_only=true`) + 2x-TF32 `qwen4_gdn_wy` (`BT=64`); `PF32k` kernel launches dropped ~100x (`3.03M` -> `~30k`/run), `qwen4_gdn_wy_scan_64` at `15.9%` (`1.12 ms/call`) + `wy_prepare_64` at `2.5%` (`177.93 us/call`).

## 1. Decode `C1` (`seen_launches=700,000`, `total_ms=483.9`)
| Kernel | Time (ms) | % | Calls | us/call |
|---|---:|---:|---:|---:|
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 98.75 | 20.4% | 11,540 | 8.56 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 81.22 | 16.8% | 1,438 | 56.48 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 43.38 | 9.0% | 2,948 | 14.72 |
| `tf_qmmf_group_bf16_c` | 42.34 | 8.7% | 1,114 | 38.00 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 41.32 | 8.5% | 1,797 | 22.99 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 22.79 | 4.7% | 1,438 | 15.85 |
| `qwen4_hc_activation` | 20.55 | 4.2% | 5,788 | 3.55 |
| `qwen4_gdn_chain` | 17.02 | 3.5% | 1,078 | 15.79 |
| `q4_route` | 14.97 | 3.1% | 1,438 | 10.41 |
| `fn_hc_dense_mix8` | 12.82 | 2.6% | 2,912 | 4.40 |
| `tf_qmmf_group_bf16_half_c` | 11.94 | 2.5% | 1,437 | 8.31 |
| `qwen4_hc_pointwise` | 11.26 | 2.3% | 3,234 | 3.48 |
| `fn_hc_normalize_cols` | 10.55 | 2.2% | 2,912 | 3.62 |
| `fn_hc_writeback0` | 10.47 | 2.2% | 2,912 | 3.60 |
| `fn_attn_chunks_one` | 9.26 | 1.9% | 359 | 25.80 |

## 2. Decode `C3` (`seen_launches=750,000`, `total_ms=493.7`)
| Kernel | Time (ms) | % | Calls | us/call |
|---|---:|---:|---:|---:|
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 87.13 | 17.6% | 10,053 | 8.67 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 72.91 | 14.8% | 1,253 | 58.19 |
| `qwen4_gdn_chain` | 40.45 | 8.2% | 2,817 | 14.36 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 38.45 | 7.8% | 2,566 | 14.98 |
| `tf_qmmf_group_bf16_c` | 36.69 | 7.4% | 970 | 37.83 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 36.20 | 7.3% | 1,565 | 23.13 |
| `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 24.24 | 4.9% | 1,253 | 19.35 |
| `fn_attn_chunks_one` | 23.32 | 4.7% | 939 | 24.84 |
| `qwen4_hc_activation` | 17.90 | 3.6% | 5,041 | 3.55 |
| `q4_route` | 14.02 | 2.8% | 1,253 | 11.19 |
| `fn_hc_dense_mix8` | 12.43 | 2.5% | 2,536 | 4.90 |
| `qwen4_hc_pointwise` | 11.95 | 2.4% | 3,444 | 3.47 |
| `tf_qmmf_group_bf16_half_c` | 10.33 | 2.1% | 1,252 | 8.25 |
| `fn_hc_writeback0` | 9.14 | 1.9% | 2,536 | 3.60 |
| `fn_hc_normalize_cols` | 9.07 | 1.8% | 2,536 | 3.58 |

## 3. Prefill `PF32k` (`seen_launches=60,000`, `total_ms=1896.7`)
| Kernel | Time (ms) | % | Calls | us/call |
|---|---:|---:|---:|---:|
| `qwen4_gdn_wy_scan_64` | 300.68 | 15.9% | 269 | 1117.76 |
| `fn_qsa_scores` | 299.25 | 15.8% | 90 | 3325.02 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 236.71 | 12.5% | 1,005 | 235.53 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 206.00 | 10.9% | 3,690 | 55.83 |
| `fn_attn_chunks_one` | 201.36 | 10.6% | 90 | 2237.32 |
| `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 175.57 | 9.3% | 359 | 489.04 |
| `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` | 88.50 | 4.7% | 359 | 246.51 |
| `qwen4_hc_pointwise` | 68.67 | 3.6% | 808 | 84.99 |
| `_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` | 60.53 | 3.2% | 727 | 83.26 |
| `qwen4_gdn_wy_prepare_64` | 47.86 | 2.5% | 269 | 177.93 |
| `fn_hc_normalize_cols` | 46.22 | 2.4% | 727 | 63.58 |
| `fn_hc_dense_mix8` | 30.90 | 1.6% | 728 | 42.45 |
| `fn_hc_writeback0` | 19.02 | 1.0% | 727 | 26.17 |
| `qwen4_gdn_prep_qk_64` | 16.56 | 0.9% | 269 | 61.58 |
| `q4_mix` | 13.85 | 0.7% | 359 | 38.57 |
