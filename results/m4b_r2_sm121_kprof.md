# M4B Round 2 `TF_KPROF` Profile — `sm_121` (`spark-2`, NVIDIA GB10, 48 SMs)

Configuration: `TF_GRAPH_CACHE=0` (`TF_KPROF=1`, `TF_KPROF_EVERY=25000` decode / `1500` prefill), `TF_QWEN4_QMMF=1`, `TF_QWEN4_QMMF_SAFE=1`, `TF_QWEN4_DENSE_FP8=2` (`no_hc`), `TF_QWEN4_PLE_GPU=2` (active, `F8_E4M3` GPU gather), `TF_QWEN4_JSON_COPY=1`, `TF_QWEN4_DIFF_MIRROR=1`.

## Decode `C1` (`325000` launches, `698.2 ms` in kernels)

| % Time | ms | Calls | us/call | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 26.0% | 181.60 | 4195 | 43.29 | `tf_qwen4_projection` |
| 23.1% | 161.20 | 4005 | 40.25 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 16.6% | 115.80 | 1563 | 74.09 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 10.1% | 70.44 | 763 | 92.32 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 6.3% | 43.74 | 1735 | 25.21 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 4.9% | 34.04 | 763 | 44.62 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 2.1% | 14.79 | 571 | 25.90 | `qwen4_gdn_chain` |
| 2.0% | 13.88 | 1544 | 8.99 | `qwen4_hc_writeback_norm` |
| 1.4% | 9.72 | 763 | 12.74 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 1.2% | 8.42 | 763 | 11.03 | `q4_route` |
| 1.2% | 8.18 | 1544 | 5.30 | `qwen4_hc_dense_mix8_clean` |
| 1.1% | 7.42 | 2307 | 3.22 | `qwen4_hc_activation` |
| 0.7% | 4.93 | 191 | 25.80 | `fn_attn_chunks_one` |
| 0.6% | 4.05 | 763 | 5.31 | `_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_` |
| 0.5% | 3.66 | 954 | 3.83 | `qwen4_hc_pointwise` |
| 0.5% | 3.51 | 19 | 184.79 | `tf_qmmf_group_bf16_c` |
| 0.4% | 2.79 | 763 | 3.65 | `qwen4_dense_act` |
| 0.4% | 2.77 | 763 | 3.63 | `q4_mix` |
| 0.3% | 1.95 | 191 | 10.19 | `fn_attn_prep` |
| 0.2% | 1.09 | 19 | 57.42 | `tf_argmax_rows_i32_kernel` |
| 0.1% | 1.02 | 191 | 5.32 | `fn_qsa_scores_4x4` |
| 0.1% | 1.01 | 191 | 5.31 | `fn_attn_merge` |
| 0.1% | 0.81 | 191 | 4.26 | `fn_qsa_pool` |
| 0.1% | 0.63 | 191 | 3.29 | `fn_qsa_select` |
| 0.1% | 0.45 | 19 | 23.75 | `qwen4_ple_gate` |
| 0.0% | 0.20 | 19 | 10.62 | `qwen4_ple_gather` |
| 0.0% | 0.14 | 19 | 7.38 | `qwen4_ple_conv` |

## Decode `C3` (`150000` launches, `741.6 ms` in kernels)

| % Time | ms | Calls | us/call | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 21.0% | 155.65 | 3627 | 42.91 | `tf_qwen4_projection` |
| 18.9% | 140.48 | 3462 | 40.58 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 16.4% | 121.51 | 659 | 184.38 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 13.9% | 103.10 | 1351 | 76.31 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 8.3% | 61.53 | 659 | 93.37 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 5.4% | 39.89 | 1499 | 26.61 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 5.0% | 37.44 | 1482 | 25.26 | `qwen4_gdn_chain` |
| 1.7% | 12.49 | 1334 | 9.36 | `qwen4_hc_writeback_norm` |
| 1.2% | 8.87 | 660 | 13.44 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 1.0% | 7.56 | 660 | 11.45 | `q4_route` |
| 0.9% | 6.98 | 1335 | 5.22 | `qwen4_hc_dense_mix8_clean` |
| 0.9% | 6.85 | 495 | 13.84 | `fn_attn_chunks_one` |
| 0.9% | 6.52 | 1993 | 3.27 | `qwen4_hc_activation` |
| 0.6% | 4.39 | 495 | 8.87 | `fn_attn_prep` |
| 0.6% | 4.11 | 1154 | 3.56 | `qwen4_hc_pointwise` |
| 0.5% | 3.48 | 660 | 5.28 | `_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_` |
| 0.4% | 2.97 | 16 | 185.68 | `tf_qmmf_group_bf16_c` |
| 0.4% | 2.71 | 48 | 56.37 | `tf_argmax_rows_i32_kernel` |
| 0.4% | 2.70 | 660 | 4.09 | `qwen4_dense_act` |
| 0.4% | 2.61 | 495 | 5.27 | `fn_qsa_scores_4x4` |
| 0.3% | 2.51 | 659 | 3.81 | `q4_mix` |
| 0.3% | 2.10 | 495 | 4.23 | `fn_qsa_pool` |
| 0.3% | 1.93 | 495 | 3.90 | `fn_attn_merge` |
| 0.2% | 1.61 | 495 | 3.26 | `fn_qsa_select` |
| 0.1% | 1.01 | 48 | 21.05 | `qwen4_ple_gate` |
| 0.0% | 0.30 | 48 | 6.16 | `qwen4_ple_conv` |
| 0.0% | 0.27 | 16 | 17.09 | `qwen4_ple_gather` |

## Prefill `32k` (`2048`-row chunks) (`21000` launches, `829.7 ms` in kernels)

| % Time | ms | Calls | us/call | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 28.2% | 233.86 | 217 | 1077.71 | `tf_qwen4_projection` |
| 13.3% | 110.52 | 208 | 531.34 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 9.8% | 81.23 | 10 | 8123.27 | `fn_attn_chunks_one` |
| 9.2% | 76.48 | 30 | 2549.36 | `qwen4_gdn_wy_scan_32` |
| 7.6% | 63.03 | 40 | 1575.73 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 4.4% | 36.89 | 40 | 922.18 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 3.7% | 30.86 | 81 | 380.98 | `qwen4_hc_writeback_norm` |
| 3.3% | 27.42 | 80 | 342.74 | `qwen4_hc_dense_mix8_clean` |
| 2.9% | 24.03 | 80 | 300.36 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 2.7% | 22.60 | 93 | 243.01 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 2.6% | 21.68 | 30 | 722.52 | `qwen4_gdn_wy_prepare_32` |
| 2.0% | 16.47 | 10 | 1646.54 | `fn_qsa_scores_4x4` |
| 1.9% | 15.95 | 50 | 319.04 | `qwen4_hc_pointwise` |
| 1.7% | 14.05 | 40 | 351.31 | `q4_mix` |
| 1.3% | 10.40 | 10 | 1039.77 | `fn_attn_merge` |
| 1.2% | 9.88 | 30 | 329.27 | `qwen4_gdn_norm_gate` |
| 0.9% | 7.64 | 30 | 254.72 | `qwen4_gdn_prep_vg_32` |
| 0.9% | 7.13 | 30 | 237.58 | `qwen4_gdn_prep_qk_32` |
| 0.5% | 4.28 | 1 | 4277.15 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 0.5% | 4.09 | 10 | 409.31 | `fn_qsa_select` |
| 0.5% | 3.92 | 39 | 100.48 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 0.3% | 2.66 | 10 | 266.19 | `fn_attn_prep` |
| 0.1% | 0.91 | 39 | 23.35 | `q4_route` |
| 0.1% | 0.90 | 120 | 7.50 | `qwen4_hc_activation` |
| 0.1% | 0.82 | 1 | 818.27 | `qwen4_ple_conv` |
| 0.1% | 0.57 | 39 | 14.50 | `qwen4_dense_act` |
| 0.1% | 0.52 | 1 | 515.14 | `qwen4_ple_gate` |
| 0.0% | 0.27 | 40 | 6.64 | `_ZN10tf_experts12plan_offsetsEiiiPiS0_S0_` |
| 0.0% | 0.26 | 40 | 6.55 | `_ZN10tf_experts9plan_rankEPKiiiPiS2_` |
| 0.0% | 0.24 | 40 | 5.97 | `_ZN10tf_experts12plan_scatterEPKiiiS1_S1_Pi` |
| 0.0% | 0.11 | 1 | 111.04 | `qwen4_ple_gather` |
| 0.0% | 0.08 | 10 | 8.18 | `fn_qsa_pool` |

## Key Round 2 Kernel Deltas vs M4B Round 1 (`sm_121`, 48 SMs)
- **`fn_qsa_scores_4x4` (`PF32k`)**: **`16.47 ms` (`2.0%`, `1646.54 us/call`)** vs Round 1 `fn_qsa_scores` **`75.49 ms` (`9.2%`, `8388.21 us/call`)** — **`5.09x` faster** (`-59.02 ms` per 10-layer QSA chunk).
- **`EXP-072b` Fused HC (`qwen4_hc_writeback_norm` + `qwen4_hc_dense_mix8_clean`)**: replaced separate `fn_hc_normalize_cols` + `fn_hc_writeback0` + pointwise activation passes (`8.99 us/call` + `5.30 us/call` in `C1`), halving HC launch count.
- **`FR-B1-S22` (`qwen4_ple_gather`)**: GPU-direct `F8_E4M3` PLE gather in **`10.62 us/call` (`C1`) / `17.09 us/call` (`C3`) / `111.04 us/call` (`PF32k`)**, `< 0.1%` kernel time while eliminating CPU PLE mmap reads and H2D PLE stalls.
- **Remaining Roofline Bottlenecks**: `tf_qwen4_projection` (`26.0%` `C1`, `21.0%` `C3`, `28.2%` `PF32k` — protected small-N/router calls under `QMMF_SAFE=1`) + `qmmf` (`47.4%` `C1`) + `fp8_expert` (`15.0%` `C1` / `24.7%` `C3`) dominate decode.
