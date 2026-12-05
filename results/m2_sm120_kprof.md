# M2 `sm_120` `TF_KPROF` Kernel Profile & Roofline Comparison

- **Image:** `tensorfold-qwen4:m2-sm120` (`qwen4-blackwell-m2` @ `e1e2c1efb`)
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`sm_120`, 188 SMs, 96 GiB GDDR7, `1,792 GB/s` peak / `1,523 GB/s` eff, `300.00 W` cap)
- **Settings:** `--context 524288 --parallel 3 --max-tokens 32768`, `enable_thinking: false`

## 1. Roofline Gap Summary (`results/roofline_ceilings.json`)
| Workload | Measured M2 | Roofline Ceiling (`sm120-300w`) | % of Roofline | Headroom |
|---|---:|---:|---:|---:|
| Decode `C1` (1-stream greedy) | `28.64 tok/s` (`29.58` w/ kprof) | `270.0 tok/s` (`260.3` @128k) | `10.6%` | `9.4x` |
| Decode `DEC_GEO` (`C1/C2/C3/S1/S2`) | `39.18 tok/s` | — | — | — |
| Prefill `32k` (`32,831` tok) | `190.23 tok/s` | `~52,185 tok/s` (mixed TC) | `0.36%` | `274x` |

## 2. Decode `1-Stream` (`C1`, `TF_KPROF=1 TF_KPROF_EVERY=25000`)
`15` kprof blocks, `375,000` uncaptured launches, **`8,233.25 ms`** total GPU kernel time:

| Rank | Kernel | Time (ms) | % GPU | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `tf_qwen4_projection` | `5,825.01` | **70.75%** | `164,322` | `35.45` |
| 2 | `q4_route` | `822.81` | **9.99%** | `10,190` | `80.75` |
| 3 | `fp8_expert_kernel<2,2,4>` (`gate_up`) | `568.03` | **6.90%** | `10,190` | `55.74` |
| 4 | `fp8_expert_kernel<1,3,4>` (`down_bf16`) | `167.17` | **2.03%** | `10,190` | `16.41` |
| 5 | `qwen4_hc_activation` | `144.31` | `1.75%` | `41,017` | `3.52` |
| 6 | `qwen4_gdn_chain` | `131.45` | `1.60%` | `7,644` | `17.20` |
| 7 | `fn_hc_dense_mix8` | `99.52` | `1.21%` | `20,635` | `4.82` |
| 8 | `qwen4_hc_pointwise` | `81.24` | `0.99%` | `22,928` | `3.54` |
| 9 | `fn_hc_writeback0` | `75.51` | `0.92%` | `20,636` | `3.66` |
| 10 | `fn_hc_normalize_cols` | `74.28` | `0.90%` | `20,636` | `3.60` |
| 11 | `tf_experts::plan_kernel` | `53.15` | `0.65%` | `10,190` | `5.22` |
| 12 | `fn_attn_chunks_one` | `42.95` | `0.52%` | `2,547` | `16.86` |
| 13 | `q4_mix` | `35.64` | `0.43%` | `10,190` | `3.50` |
| 14 | `qwen4_dense_act` | `35.41` | `0.43%` | `10,190` | `3.47` |
| 15 | `tf_argmax_rows_i32_kernel` | `17.50` | `0.21%` | `250` | `70.00` |

## 3. Decode `3-Stream` (`C3`, `TF_KPROF=1 TF_KPROF_EVERY=25000`)
`19` kprof blocks, `475,000` uncaptured launches, **`12,047.88 ms`** total GPU kernel time:

| Rank | Kernel | Time (ms) | % GPU | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `tf_qwen4_projection` | `8,622.09` | **71.57%** | `185,810` | `46.40` |
| 2 | `q4_route` | `937.17` | **7.78%** | `11,523` | `81.33` |
| 3 | `fp8_expert_kernel<2,2,4>` (`gate_up`) | `688.90` | **5.72%** | `11,523` | `59.78` |
| 4 | `qwen4_gdn_chain` | `487.20` | **4.04%** | `23,493` | `20.74` |
| 5 | `fp8_expert_kernel<1,3,4>` (`down_bf16`) | `248.93` | **2.07%** | `11,523` | `21.60` |
| 6 | `qwen4_hc_activation` | `163.92` | `1.36%` | `46,380` | `3.53` |
| 7 | `fn_attn_chunks_one` | `134.70` | `1.12%` | `7,830` | `17.20` |
| 8 | `fn_hc_dense_mix8` | `119.92` | `1.00%` | `23,334` | `5.14` |
| 9 | `qwen4_hc_pointwise` | `110.54` | `0.92%` | `30,876` | `3.58` |
| 10 | `fn_hc_normalize_cols` | `83.34` | `0.69%` | `23,334` | `3.57` |

## 4. Prefill `32k` (`32,817` tokens, `TF_KPROF=1 TF_KPROF_EVERY=1500`)
`2,019` kprof blocks, `3,028,500` uncaptured launches, **`163,155.21 ms`** total GPU kernel time:

| Rank | Kernel | Time (ms) | % GPU | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `tf_qwen4_projection` | `130,601.46` | **80.05%** | `1,327,926` | `98.35` |
| 2 | `qwen4_gdn_chain` | `9,692.55` | **5.94%** | `61,764` | `156.93` |
| 3 | `q4_route` | `6,931.88` | **4.25%** | `82,352` | `84.17` |
| 4 | `fp8_expert_kernel<2,2,4>` (`gate_up`) | `5,724.67` | **3.51%** | `82,352` | `69.51` |
| 5 | `fp8_expert_kernel<1,3,4>` (`down_bf16`) | `2,806.45` | **1.72%** | `82,352` | `34.08` |
| 6 | `qwen4_hc_activation` | `1,155.96` | `0.71%` | `331,467` | `3.49` |
| 7 | `fn_attn_chunks_one` | `1,013.09` | `0.62%` | `20,588` | `49.21` |
| 8 | `fn_hc_dense_mix8` | `912.19` | `0.56%` | `166,763` | `5.47` |
| 9 | `fn_hc_normalize_cols` | `708.65` | `0.43%` | `166,763` | `4.25` |
| 10 | `qwen4_hc_pointwise` | `702.29` | `0.43%` | `185,292` | `3.79` |

## 5. Primary M3 Optimization Targets Identified by `TF_KPROF`
1. **Replace `tf_qwen4_projection` (`70.8–71.6%` decode, `80.05%` prefill) + raise prefill window `> 16`:** Stock `qwen4_projection` runs unfused BF16 `weight_only` in `16`-token prompt chunks (`3.03M` launches at `32k`!). Moving to `qmmf` / cuBLASLt Tensor Core GEMM + wider prefill chunks + `EXP-054` Dense-FP8 (`8 bpp` dense projections + `lm_head`) attacks both compute (prefill `274x` gap) and memory bandwidth (`9.4x` decode gap).
2. **Parallelize `q4_route` (`10.0%` C1, `7.8%` C3, `4.25%` PF32k, `80.75 us/call`):** Currently runs with `block.x = 1` serial thread! Warp/block-parallel top-8 softmax routing drops `80.75 us` to `< 4 us`.
3. **CUDA Graph capture + Hyper-Connection fusion (`EXP-072b`):** Eliminates per-step host launch overhead across the ~`1,480` kernel launches per decode token (`qwen4_hc_*`, `fn_hc_*`, `q4_mix`, `qwen4_dense_act`).
4. **CPU Speculative Copy Stack (`Patch 0094` `JSON-DUAL-SAM16` + `Patch 0098` `DIFF-MIRROR`):** Boosts agentic copy decode (`GEO_ALL=35.3`, `GEO_JSON=32.3`) via multi-token draft verification.
5. **Hybrid KV & GDN compression (`Patch 0095-v2` `ANCHOR2` + `EXP-061b` INT8 GDN):** Compresses the `23,680 B/tok` BF16 QSA KV cache to fit `1M` context at `PARALLEL=3` instead of `PARALLEL=1`.
