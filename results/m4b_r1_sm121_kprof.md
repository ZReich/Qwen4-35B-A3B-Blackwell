# M4B Round 1 Iteration 2 `TF_KPROF` Profile — `sm_121` (`spark-2`, NVIDIA GB10, 48 SMs)

Configuration: `TF_QWEN4_QMMF=1`, `TF_QWEN4_QMMF_SAFE=1` (`n < 64` + `.mlp.gate` on exact `weight_only`), `TF_QWEN4_QMMF_PIN_SK1=0`, `TF_QWEN4_DENSE_FP8=2` (`no_hc`), `TF_QWEN4_LMHEAD_FP8=0`, `TF_QMMF_HALF_BN=1`.

## Decode `C1` (`3475000` launches, `631.0 ms` window, `TF_KPROF_EVERY=25000`)

| % Time | ms | Calls | us/call | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 25.7% | 162.36 | 3740 | 43.41 | `tf_qwen4_projection` (`QMMF_SAFE=1` small-N/router exact `weight_only`) |
| 19.4% | 122.58 | 1870 | 65.55 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 16.7% | 105.49 | 1394 | 75.68 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 10.0% | 63.19 | 679 | 93.06 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 6.3% | 39.75 | 1546 | 25.71 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 4.9% | 31.09 | 679 | 45.79 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 3.7% | 23.04 | 1700 | 13.55 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 2.1% | 13.19 | 510 | 25.87 | `qwen4_gdn_chain` |
| 1.4% | 8.78 | 2737 | 3.21 | `qwen4_hc_activation` |
| 1.3% | 8.00 | 680 | 11.77 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 1.2% | 7.43 | 680 | 10.93 | `q4_route` |
| 1.1% | 7.24 | 1377 | 5.26 | `fn_hc_dense_mix8` |
| 1.0% | 6.40 | 1376 | 4.65 | `fn_hc_normalize_cols` |
| 0.8% | 5.17 | 1529 | 3.38 | `qwen4_hc_pointwise` |
| 0.7% | 4.53 | 1376 | 3.29 | `fn_hc_writeback0` |
| 0.7% | 4.49 | 170 | 26.43 | `fn_attn_chunks_one` |
| 0.6% | 3.61 | 680 | 5.30 | `_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_` |
| 0.5% | 3.29 | 17 | 193.78 | `tf_qmmf_group_bf16_c` |

## Decode `C3` (`1725000` launches, `727.2 ms` window, `TF_KPROF_EVERY=25000`)

| % Time | ms | Calls | us/call | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 19.4% | 140.87 | 3281 | 42.93 | `tf_qwen4_projection` (`QMMF_SAFE=1` small-N/router exact `weight_only`) |
| 18.3% | 132.94 | 596 | 223.06 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 14.2% | 103.33 | 1557 | 66.36 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 12.4% | 90.33 | 1160 | 77.87 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 9.2% | 67.18 | 596 | 112.71 | `_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 5.3% | 38.52 | 1341 | 28.72 | `qwen4_gdn_chain` |
| 4.9% | 35.82 | 1287 | 27.83 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 2.7% | 19.83 | 1414 | 14.02 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi32ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 1.6% | 11.86 | 447 | 26.54 | `fn_attn_chunks_one` |
| 1.1% | 7.96 | 2401 | 3.31 | `qwen4_hc_activation` |
| 1.0% | 7.58 | 160 | 47.34 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi32ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 1.0% | 7.08 | 565 | 12.53 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi32ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 0.9% | 6.79 | 596 | 11.39 | `q4_route` |
| 0.9% | 6.41 | 1208 | 5.31 | `fn_hc_dense_mix8` |
| 0.9% | 6.35 | 1639 | 3.87 | `qwen4_hc_pointwise` |

## Prefill `32k` (`21000` launches, `825.0 ms`, `2048`-row chunks, `TF_KPROF_EVERY=1500`)

| % Time | ms | Calls | us/call | Kernel |
| ---: | ---: | ---: | ---: | --- |
| 25.7% | 212.27 | 196 | 1083.00 | `tf_qwen4_projection` (`QMMF_SAFE=1` small-N/router exact `weight_only`) |
| 12.1% | 99.76 | 187 | 533.47 | `_ZN7tf_qmmf11qmmf_kernelILi3ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 9.2% | 75.49 | 9 | 8388.21 | `fn_qsa_scores` |
| 8.7% | 72.01 | 9 | 8000.68 | `fn_attn_chunks_one` |
| 8.4% | 69.01 | 27 | 2556.07 | `qwen4_gdn_wy_scan_32` |
| 6.8% | 56.44 | 36 | 1567.91 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 4.2% | 34.85 | 36 | 968.08 | `_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi` |
| 3.3% | 26.98 | 81 | 333.04 | `qwen4_hc_pointwise` |
| 3.2% | 26.16 | 73 | 358.42 | `fn_hc_dense_mix8` |
| 2.8% | 23.13 | 73 | 316.82 | `fn_hc_normalize_cols` |
| 2.6% | 21.85 | 73 | 299.33 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 2.5% | 20.66 | 84 | 245.97 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |
| 2.0% | 16.60 | 27 | 614.80 | `qwen4_gdn_wy_prepare_32` |
| 1.5% | 12.69 | 36 | 352.58 | `q4_mix` |
| 1.1% | 9.16 | 73 | 125.50 | `fn_hc_writeback0` |
| 1.1% | 8.99 | 9 | 999.13 | `fn_attn_merge` |
| 1.1% | 8.72 | 27 | 322.80 | `qwen4_gdn_norm_gate` |
| 0.8% | 6.68 | 27 | 247.28 | `qwen4_gdn_prep_vg_32` |
| 0.8% | 6.32 | 27 | 233.89 | `qwen4_gdn_prep_qk_32` |
| 0.5% | 4.19 | 1 | 4193.47 | `_ZN7tf_qmmf11qmmf_kernelILi4ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii` |

## Roofline & Round 2 Optimization Targets (`sm_121` 48 SMs)
- **Decode (`C1` / `C3`)**: `qmmf` (`47.4%` C1 / `38.9%` C3), `tf_qwen4_projection` (`25.7%` C1 / `19.4%` C3 — 220 protected small-N/router calls/token from `QMMF_SAFE=1`), and `fp8_expert_kernel` (`14.9%` C1 / `27.5%` C3) account for ~88% of decode kernel time; Round 2 CUDA Graph capture (`decode_graphs.zig`) + `EXP-072b` fused HC (`~5%`) + `FR-B1-S22` GPU PLE gather will eliminate launch/CPU overhead.
- **Prefill (`32k`)**: `tf_qwen4_projection` (`25.7%`, `212.27 ms` — protected small-N/router calls at 2048 rows), QSA attention (`19.6%` total: `fn_qsa_scores` `9.2%` + `fn_attn_chunks_one` `8.7%` + `fn_attn_merge` `1.1%` + `fn_qsa_select` `0.4%`), `qmmf` (`18.1%`), `qwen4_gdn_wy` (`BT=32` `36 KiB` Chunk-WY `13.0%` total), `fp8_expert_prompt_kernel` (`11.1%`), and HC (`10.4%`).
