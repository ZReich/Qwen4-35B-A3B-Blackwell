# Qwen4-35B-A3B-EXL3-3090-v1 — MQ3A `TF_KPROF` Kernel Profile (`sm_120`, 300 W Max-Q)

**Date**: 2026-12-06 (`MQ3A` Iteration 2)  
**Hardware**: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, `300.00 W` cap)  
**Engine**: `TensorFold` (`qwen4-blackwell-quant` @ commit `d628cebd2`, `M3-R1` port + Iter-2 EXL3 parity fixes)  
**Checkpoint**: `Qwen4-35B-A3B-EXL3-3090-v1` (EXL3 MCG `2.6333` bpw routed experts + host-mmap FP8 PLE)  
**Baseline Policy (`QMMF=0`, Exact Parity Defaults)**: All `MQ3A` live runs enforce `TF_QWEN4_QMMF=0` (`cuda_qmmf` / `.qmmf_bf16` disabled pending M3 Iteration 2 remediation), while leaving `.fp8g` (`qmmf` Tensor Core `fp8g` path) active via `TF_QWEN4_DENSE_FP8=1`. Default `TF_QWEN4_EXL3_PROMPT_MXFP8=0` (exact `dec_si` prefill parity across `rows = 1..512`, opt-in `=1` also CTA-barrier & `1/32` microscaling fixed), `TF_QWEN4_GDN_QUANT=bf16`, `TF_QWEN4_KV_CACHE=bf16`, `TF_QWEN4_GDN_INT8=0`, `TF_QWEN4_PREFILL_ROWS=512`.

---

## 1. Summary & Physics Diagnosis

`TF_KPROF=1` on committed `d628cebd2` confirms the dominant bottleneck under `TF_QWEN4_QMMF=0` across both single-request (`1×` `C1`) decode and prefill:

1. **Scalar `tf_qwen4_projection` (`.wo` BF16 fallback on GDN projections) dominates GPU time:**
   - Under **`P1`** (`TF_QWEN4_DENSE_FP8=1`, `TF_QWEN4_HEAD_MODE=fp8`, `TF_QWEN4_QMMF=0`), QSA, HC, `shared_expert`, and `lm_head` run on Tensor Core `tf_qmmf_kernel` (`.fp8g`), while the `30` GDN layers' BF16 `in_proj_qkv/z` and `out_proj` remain `.bf16` (`TF_QWEN4_GDN_QUANT=bf16`) and fall back to scalar `tf_qwen4_projection`.
   - In **`P1` `1×` Decode (`C1`, `B=1`)**: `tf_qwen4_projection` consumes **`64.8%`–`64.9%`** (`242.60 ms / 373.8 ms`, `39.21 us/call`), holding `A-B-B-A` plain `C1` decode to **`44.39 tok/s`** (`1.42×` vs `FP8` `31.33 tok/s`; `B=3` `C3` = **`118.63 tok/s`** with `58.7%` projection share; `DEC_GEO` = **`68.82 tok/s`**).
   - In **`P1` Prefill (`PF32k`, `QMMF=0`, `MXFP8=0` default)**: `tf_qwen4_projection` consumes **`81.9%`** (`6,514.06 ms / 7,952.1 ms`, `2,466.51 us/call`), capping `PF32k` at **`1,234.75 tok/s`** (`3.21×` vs `FP8` `384.73 tok/s`).
   - Under **`P2`** (`TF_QWEN4_DENSE_FP8=0`, `HEAD_MODE=auto`, `QMMF=0`), all dense projections + `lm_head` stay BF16 on scalar `tf_qwen4_projection`, reaching **`80.9%`** of `C1` decode time (`347.73 ms / 429.9 ms`, `34.33 us/call`; `C1 = 33.25 tok/s`).

2. **`M3-R1` & Iter-2 Fixed EXL3 Kernels Are Clean & Lean:**
   - **Exact `dec_si` Prefill Default (`TF_QWEN4_EXL3_PROMPT_MXFP8=0`)**: Uses `tf_exl3_grouped_dec_1_si` (`2.4%`, `190.45 ms / 7,952.1 ms`) + `tf_exl3_grouped_dec_1` (`1.6%`, `126.11 ms`) = **`4.0%`** total at `PF32k` (`~2.2%` net delta vs `MXFP8=1` while achieving `<= 8.28e-7` prefill-vs-decode parity across `rows = 1..512`).
   - **Chunk-WY (`qwen4_gdn_wy_scan_64` + `qwen4_gdn_wy_prepare_64` + `qwen4_gdn_prep_qk_64`)**: `3.5%` combined at `PF32k` (`224.22 ms` scan + `36.18 ms` prepare + `12.30 ms` prep_qk), gated off cleanly when `TF_QWEN4_DETERMINISTIC_SPLITK=1` for bit-exact multi-row parity (`2.25e-7` at `rows=512`).
   - **1-Warp `q4_route`**: `10.43–10.46 us/call` (`1.8%` of `P1` `C1` decode).

---

## 2. `TF_KPROF` Kernel Tables (`d628cebd2`, `TF_QWEN4_QMMF=0`)

### 2.1 `P1` (`DENSE_FP8=1`, `HEAD_MODE=fp8`) — `1×` `C1` Decode (`B=1`, Window: `800,000` launches, `374.4 ms`)

| Kernel | Time (ms) | Share (%) | Calls | Avg (us/call) | Role |
|---|---:|---:|---:|---:|---|
| `tf_qwen4_projection` | 242.66 | 64.8% | 6,188 | 39.22 | BF16 GDN scalar `.wo` fallback (`QMMF=0`) |
| `tf_qmmf_kernel<3,16,64,1,4,4,0,1,0>` | 40.84 | 10.9% | 3,297 | 12.39 | `.fp8g` QSA/HC/shared Tensor Core GEMV |
| `tf_qmmf_kernel<3,16,64,1,4,4,0,0,0>` | 9.72 | 2.6% | 644 | 15.09 | `.fp8g` `lm_head` / unsplit dense Tensor Core |
| `qwen4_hc_activation` | 8.69 | 2.3% | 2,528 | 3.44 | HC activation pointwise |
| `tf_exl3_grouped_dec_1_si` | 7.48 | 2.0% | 628 | 11.91 | EXL3 MCG gate/up (`shared_gu_in`) |
| `qwen4_gdn_chain` | 6.89 | 1.8% | 471 | 14.62 | F32 GDN recurrent decode step |
| `q4_route` | 6.57 | 1.8% | 628 | 10.46 | 1-warp MoE router Top-8 |
| `fn_hc_dense_mix8` | 6.13 | 1.6% | 1,273 | 4.82 | Hyper-Connection 8-stream mix |
| `tf_exl3_grouped_dec_1` | 5.99 | 1.6% | 628 | 9.53 | EXL3 MCG down projection |
| `qwen4_hc_pointwise` | 4.91 | 1.3% | 1,413 | 3.48 | HC residual/norm pointwise |
| `fn_hc_writeback0` + `normalize_cols` | 9.27 | 2.4% | 2,544 | 3.65 | HC stream writeback + RMSNorm |
| `tf_exl3_gateup_epilogue` + `down_combine` | 6.91 | 1.8% | 1,256 | 5.51 | EXL3 SwiGLU epilogue + routed combine |
| `fn_attn_chunks_one` | 3.87 | 1.0% | 157 | 24.68 | QSA BF16 attention kernel |
| `tf_experts::plan_kernel` | 3.22 | 0.9% | 628 | 5.13 | MoE grouping/routing plan |

### 2.2 `P1` (`DENSE_FP8=1`, `HEAD_MODE=fp8`) — `3×` `C3` Concurrent Decode (`B=3`, Window: `920,000` launches, `594.4 ms`)

| Kernel | Time (ms) | Share (%) | Calls | Avg (us/call) | Role |
|---|---:|---:|---:|---:|---|
| `tf_qwen4_projection` | 348.75 | 58.7% | 8,763 | 39.80 | BF16 GDN scalar `.wo` (`QMMF=0`) |
| `tf_qmmf_kernel<3,16,64,1,4,4,0,1,0>` | 58.07 | 9.8% | 4,673 | 12.43 | `.fp8g` Tensor Core dense projections |
| `qwen4_gdn_chain` | 28.83 | 4.9% | 2,001 | 14.41 | F32 GDN recurrent step (`B=3`) |
| `tf_exl3_grouped_dec_1_si` | 21.27 | 3.6% | 890 | 23.89 | EXL3 MCG gate/up (`B=3`) |
| `fn_attn_chunks_one` | 16.84 | 2.8% | 669 | 25.17 | QSA BF16 attention kernel |
| `tf_qmmf_kernel<3,16,64,1,4,4,0,0,0>` | 13.20 | 2.2% | 912 | 14.47 | `.fp8g` `lm_head` / unsplit dense |
| `tf_exl3_grouped_dec_1` | 12.96 | 2.2% | 889 | 14.57 | EXL3 MCG down (`B=3`) |
| `qwen4_hc_activation` | 12.56 | 2.1% | 3,581 | 3.51 | HC activation pointwise |
| `q4_route` | 9.84 | 1.7% | 890 | 11.05 | 1-warp MoE router |

### 2.3 `P1` (`DENSE_FP8=1`, `HEAD_MODE=fp8`) — `PF32k` Prefill (`MXFP8=0` Exact Default, Window: `96,000` launches, `7,952.1 ms`)

| Kernel | Time (ms) | Share (%) | Calls | Avg (us/call) | Role |
|---|---:|---:|---:|---:|---|
| `tf_qwen4_projection` | 6,514.06 | 81.9% | 2,641 | 2,466.51 | BF16 GDN scalar `.wo` (`QMMF=0`) |
| `tf_qmmf_kernel<3,64,64,1,4,4,0,0,1>` | 251.38 | 3.2% | 1,397 | 179.94 | `.fp8g` Tensor Core prefill `64x64` tiles |
| `qwen4_gdn_wy_scan_64` | 224.22 | 2.8% | 201 | 1,115.52 | Chunk-WY recurrent scan (`bt=64`) |
| `tf_exl3_grouped_dec_1_si` | 190.45 | 2.4% | 268 | 710.64 | Exact EXL3 MCG gate/up (`MXFP8=0` default) |
| `fn_attn_chunks_one` | 157.97 | 2.0% | 67 | 2,357.75 | QSA sparse attention chunks |
| `fn_qsa_scores` | 148.72 | 1.9% | 67 | 2,219.67 | QSA indexer top-2048 scoring |
| `tf_exl3_grouped_dec_1` | 126.11 | 1.6% | 268 | 470.56 | Exact EXL3 MCG down (`MXFP8=0` default) |
| `qwen4_hc_pointwise` | 53.44 | 0.7% | 603 | 88.63 | HC pointwise |
| `tf_exl3_down_combine` | 51.76 | 0.7% | 268 | 193.15 | Routed expert output combine |
| `qwen4_gdn_wy_prepare_64` | 36.18 | 0.5% | 201 | 180.02 | Chunk-WY WY matrix prepare (`bt=64`) |
| `qwen4_gdn_prep_qk_64` | 12.30 | 0.2% | 201 | 61.17 | Chunk-WY Q/K prep (`bt=64`) |

### 2.4 `P2` (`DENSE_FP8=0`, `HEAD_MODE=auto`) — `1×` `C1` Decode (`B=1`, Window: `800,000` launches, `429.9 ms`)

| Kernel | Time (ms) | Share (%) | Calls | Avg (us/call) | Role |
|---|---:|---:|---:|---:|---|
| `tf_qwen4_projection` | 347.73 | 80.9% | 10,129 | 34.33 | All dense BF16 + `lm_head` on scalar `.wo` (`QMMF=0`) |
| `qwen4_hc_activation` | 8.82 | 2.1% | 2,528 | 3.49 | HC activation |
| `tf_exl3_grouped_dec_1_si` | 7.56 | 1.8% | 628 | 12.05 | EXL3 MCG gate/up |
| `qwen4_gdn_chain` | 6.84 | 1.6% | 471 | 14.52 | F32 GDN recurrent step |
| `q4_route` | 6.66 | 1.5% | 628 | 10.61 | 1-warp MoE router |
| `tf_exl3_grouped_dec_1` | 6.04 | 1.4% | 628 | 9.62 | EXL3 MCG down |

---

## 3. Physics Actionable Targets for `MQ3B` Speed Climb

1. **Eliminate the `64.8%` `1×` `C1` decode / `81.9%` `PF32k` `tf_qwen4_projection` wall:**
   - Either re-enable fixed `qmmf_bf16` once M3 Iteration 2 remediation lands, OR evaluate `TF_QWEN4_GDN_QUANT=fp8` (`EXP-072a`) with `MQ2` KL/GDN-state certification (`P1` + `qmmf` / `fp8` GDN removes ~`14x` latency per dense GDN prefill call and ~`3.2x` per decode call).
   - Expected physics ceiling on `300 W` Max-Q once `tf_qwen4_projection` leaves hot path:
     - `P1` `1×` `C1` Decode: **`44.39 tok/s` -> `>100-130+` tok/s** plain (then CUDA graph / `DFlash2` / `MTP` toward `MQ3C` `>= 250-350+ tok/s`).
     - `P1` Prefill `PF32k`: **`1,234.75 tok/s` -> `~4,500-6,000+ tok/s`**.
2. **Preserve `P2`-level anti-drift (`KLD_net = 0.0253`, `98.15%` STT, `0.18` GDN rel-RMS) with `P1` speed:**
   - Note that after fixing `rows>=16` in Iter 2, **`P1` jumped to `14/20` Hard-20 (`McNemar p=0.25 PASS`)**, beating Iter-1 `P1` (`11/20, p=0.03125`) and matching/beating `P2` (`13/20, p=0.125`) on reasoning parity while keeping `1×` `C1` `+33.5%` faster than `P2`.
