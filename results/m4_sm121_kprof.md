# M4A `sm_121` `TF_KPROF` Kernel Profile & Roofline Comparison

- **Image:** `tensorfold-qwen4:m4-sm121` (`sha256:f15bfe72a58d9931b6b77036ba7d9a549f23bf764e0f819232d017b47330dcb3`)
- **GPU:** `NVIDIA GB10` (`sm_121`, 20 SMs, 121 GiB unified LPDDR5X, `273 GB/s` peak / `235 GB/s` eff, `120 TFLOPS` mixed TC eff)
- **Settings:** `--context 524288 --parallel 3 --max-tokens 32768 --no-update-check`, `enable_thinking: false`

## 1. Roofline Gap Summary (`results/roofline_ceilings.json`)
| Workload | Measured M4A (`sm_121`) | Roofline Ceiling (`sm121`) | % of Roofline | Headroom |
|---|---:|---:|---:|---:|
| Decode `C1` (1-stream greedy) | `13.34 tok/s` (`16.59` w/ kprof) | `41.66 tok/s` eff (`48.40` peak) | `32.0%` | `3.12x` |
| Decode `DEC_GEO` (`C1/C2/C3/S1/S2`) | `15.86 tok/s` | — | — | — |
| Prefill `32k` (`32,829` tok) | `55.93 tok/s` (`54.24` w/ kprof) | `~17,395 tok/s` (mixed TC) | `0.32%` | `311x` |

## 2. Decode `1-Stream` (`C1`, `TF_KPROF=1 TF_KPROF_EVERY=25000`)
`15` kprof blocks, `375,000` uncaptured launches, **`14,594.97 ms`** total GPU kernel time:

| Rank | Kernel | Time (ms) | % GPU | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `tf_qwen4_projection` | `11,352.35` | `77.78%` | `164,322` | `69.09` |
| 2 | `fp8_expert_kernel<2,2,4>` (`gate_up`) | `1,006.86` | `6.90%` | `10,190` | `98.81` |
| 3 | `q4_route` | `767.88` | `5.26%` | `10,190` | `75.36` |
| 4 | `fp8_expert_kernel<1,3,4>` (`down_bf16`) | `490.81` | `3.36%` | `10,190` | `48.17` |
| 5 | `qwen4_gdn_chain` | `225.81` | `1.55%` | `7,644` | `29.54` |
| 6 | `qwen4_hc_activation` | `135.43` | `0.93%` | `41,017` | `3.30` |
| 7 | `fn_hc_dense_mix8` | `109.26` | `0.75%` | `20,635` | `5.29` |
| 8 | `fn_hc_normalize_cols` | `83.35` | `0.57%` | `20,636` | `4.04` |
| 9 | `qwen4_hc_pointwise` | `82.43` | `0.56%` | `22,928` | `3.60` |
| 10 | `fn_hc_writeback0` | `70.27` | `0.48%` | `20,636` | `3.41` |
| 11 | `tf_experts::plan_kernel` | `54.86` | `0.38%` | `10,190` | `5.38` |
| 12 | `fn_attn_chunks_one` | `44.13` | `0.30%` | `2,547` | `17.33` |

## 3. Decode `3-Stream` (`C3`, `TF_KPROF=1 TF_KPROF_EVERY=25000`)
`19` kprof blocks, `475,000` uncaptured launches, **`32,018.55 ms`** total GPU kernel time:

| Rank | Kernel | Time (ms) | % GPU | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `tf_qwen4_projection` | `25,274.37` | `78.94%` | `185,810` | `136.02` |
| 2 | `fp8_expert_kernel<2,2,4>` (`gate_up`) | `2,577.48` | `8.05%` | `11,523` | `223.68` |
| 3 | `fp8_expert_kernel<1,3,4>` (`down_bf16`) | `1,313.96` | `4.10%` | `11,523` | `114.03` |
| 4 | `q4_route` | `877.19` | `2.74%` | `11,523` | `76.13` |
| 5 | `qwen4_gdn_chain` | `813.51` | `2.54%` | `23,493` | `34.63` |
| 6 | `qwen4_hc_activation` | `153.34` | `0.48%` | `46,380` | `3.31` |
| 7 | `fn_attn_chunks_one` | `138.12` | `0.43%` | `7,830` | `17.64` |
| 8 | `qwen4_hc_pointwise` | `127.04` | `0.40%` | `30,876` | `4.11` |
| 9 | `fn_hc_dense_mix8` | `124.74` | `0.39%` | `23,334` | `5.35` |
| 10 | `fn_hc_normalize_cols` | `101.72` | `0.32%` | `23,334` | `4.36` |
| 11 | `fn_hc_writeback0` | `81.28` | `0.25%` | `23,334` | `3.48` |
| 12 | `fn_attn_prep` | `78.74` | `0.25%` | `7,830` | `10.06` |

## 4. Prefill `32k` (`32,821` tokens, `TF_KPROF=1 TF_KPROF_EVERY=1500`)
`2013` kprof blocks, `3,019,500` uncaptured launches, **`585,483.94 ms`** total GPU kernel time:

| Rank | Kernel | Time (ms) | % GPU | Calls | us/call |
|---:|---|---:|---:|---:|---:|
| 1 | `tf_qwen4_projection` | `507,675.75` | `86.71%` | `1,323,982` | `383.45` |
| 2 | `fp8_expert_kernel<2,2,4>` (`gate_up`) | `32,048.80` | `5.47%` | `82,107` | `390.33` |
| 3 | `fp8_expert_kernel<1,3,4>` (`down_bf16`) | `15,651.32` | `2.67%` | `82,107` | `190.62` |
| 4 | `qwen4_gdn_chain` | `13,385.85` | `2.29%` | `61,581` | `217.37` |
| 5 | `q4_route` | `6,488.69` | `1.11%` | `82,107` | `79.03` |
| 6 | `fn_attn_chunks_one` | `2,176.21` | `0.37%` | `20,527` | `106.02` |
| 7 | `fn_qsa_scores` | `1,492.48` | `0.25%` | `20,527` | `72.71` |
| 8 | `qwen4_hc_activation` | `1,120.78` | `0.19%` | `330,482` | `3.39` |
| 9 | `qwen4_hc_pointwise` | `1,053.44` | `0.18%` | `184,742` | `5.70` |
| 10 | `fn_hc_normalize_cols` | `924.79` | `0.16%` | `166,267` | `5.56` |
| 11 | `fn_hc_dense_mix8` | `908.43` | `0.16%` | `166,267` | `5.46` |
| 12 | `fn_hc_writeback0` | `637.30` | `0.11%` | `166,268` | `3.83` |

## 5. Primary M4B `sm_121` Optimization Targets Identified by `TF_KPROF`
1. **Replace `tf_qwen4_projection` (`77.78%` C1, `78.94%` C3, `86.71%` PF32k) + raise prefill chunk size `>16`:** Stock `qwen4_projection` runs unfused BF16 `weight_only` in 16-token chunks (`3.02M` launches at `32k`). Moving to `qmmf` / cuBLASLt Tensor Core GEMM + wider prefill chunks + `EXP-054` Dense-FP8 attacks both prefill (`311x` gap) and decode (`3.12x` gap).
2. **Parallelize `q4_route` (`5.26%` C1, `75.36 us/call`):** Serial single-thread top-8 softmax routing.
3. **CUDA Graph capture + Hyper-Connection fusion (`EXP-072b`) + `sm_121` silicon tile laws (`Patch 0099` 128-col L2-cached `down` tiles + `L2_STAGE`/`L2_PREFETCH`):** Cuts per-token launch overhead and maximizes LPDDR5X (`273 GB/s`) reuse across 20 SMs.
4. **CPU Speculative Copy Stack (`Patch 0094` `JSON-DUAL-SAM16` + `Patch 0098` `DIFF-MIRROR`):** Accelerates agentic copy (`GEO_ALL=13.3`, `GEO_JSON=13.0` tok/s) bit-exactly.
