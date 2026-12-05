# Qwen4-35B-A3B-FP8 Blackwell Speed-of-Light Roofline Ceilings

Generated directly from `scripts/roofline.py` against `configs/qwen4_35b_a3b_fp8_config.json`.

## Plain-English Summary

- **Why memory bandwidth governs single-stream decode:** Generating one token requires streaming every active weight used for that token out of GPU memory (GDDR7 on `sm_120`, LPDDR5X on `sm_121`). Smaller active byte counts per token translate directly into higher maximum tokens/second.
- **Why dense BF16 dominates the official checkpoint:** Although `Qwen4-35B-A3B-FP8` stores routed MoE experts in 8-bit FP8 (`1.007 B` active params = `1.007 GB`), it keeps `2.317 B` active dense/head/control parameters (30 GDN layers, 10 QSA attention layers, 81 Hyper-Connection mixers, shared experts, and the 248k-vocab `lm_head`) in 16-bit BF16 (`4.634 GB`), totaling **`5.640 GB/tok`** (`3.323 B` compute-active parameters).
- **Why `EXP-054` (Dense-FP8) unlocks huge decode headroom:** Converting the `1.745 B` large dense projections to 8-bit FP8 drops weight traffic to **`3.896 GB/tok`** (Arm A, `+44.8%` ceiling), and also quantizing `lm_head` drops it to **`3.387 GB/tok`** (Arm B, `+66.5%` ceiling).
- **Why prefill stays fast even at 128k context:** Because `30/40` layers use constant-state GDN (`linear_attention`) and the `10/40` full-attention (QSA) layers cap attended tokens via `indexer_budget=2048`, prefill compute rises by only `~2.1%` between `16k` and `128k` context.

## Compute-Active Parameter Census (`3,323,425,920` = `3.323 B`)

| Component | Parameters | Share | Notes |
|---|---:|---:|---|
| GDN Projections (30L) | 1,006,632,960 | 30.3% | `in_proj_qkv`, `in_proj_z`, `out_proj` |
| QSA Attention Projections (10L) | 272,629,760 | 8.2% | `q_proj` (`2x` sigmoid gate), `k_proj`, `v_proj`, `o_proj` |
| Hyper-Connections (80 blocks + 1 mixer) | 339,738,624 | 10.2% | Low-rank `256` mix projections (`W=8192`) |
| Shared Expert (40L) | 125,829,120 | 3.8% | Always-on BF16 dense expert (`I=512`) |
| Routed MoE Top-8 (40L) | 1,006,632,960 | 30.3% | 8 of 256 experts active per token (`F8_E4M3` + `F32` scale) |
| Protected Smalls + PLE GPU Dense | 63,403,136 | 1.9% | Routers, QSA indexer, norms, conv1d, `layers.1.ple` dense |
| LM Head (`vocab=248320`) | 508,559,360 | 15.3% | Output vocabulary projection |
| **Total Compute-Active** | **3,323,425,920** | **100.0%** | Excludes lookup-only `embed_tokens` & host-RAM `ple.ngram_embedding` |

## Hardware Speed-of-Light Matrix (`sm120-300w` vs `sm121`)

| Scenario | Read / tok (GB) | `sm120-300w` 85% BW (tok/s) | `sm120-300w` Peak / Drafted (tok/s) | `sm121` 85% BW (tok/s) | `sm121` Peak / Drafted (tok/s) |
|---|---:|---:|---:|---:|---:|
| Official FP8 MoE + BF16 Dense (Weights Only) | 5.640 | **270.0** | 317.7 peak | **41.7** | 48.4 peak |
| Official FP8 MoE + BF16 Dense + 128k Baseline State | 5.850 | **260.3** | 306.3 peak | **40.2** | 46.7 peak |
| EXP-054 Dense-FP8 Arm A (Weights Only) | 3.896 | **390.9** | 460.0 peak | **60.3** | 70.1 peak |
| EXP-054 Dense-FP8 Arm A + 128k Compressed State | 3.975 | **383.2** | 450.8 peak | **59.1** | 68.7 peak |
| EXP-054 Dense-FP8 Arm B (+FP8 LM Head, Weights Only) | 3.387 | **449.6** | 529.1 peak | **69.4** | 80.6 peak |
| EXP-054 + NVFP4 gate_up Projection | 3.030 | **502.6** | 591.3 peak | **77.5** | 90.1 peak |
| Sub-FP8 EXL3 3.5 bpw MoE + FP8 Dense/Head | 2.821 | **540.0** | 635.3 peak | **83.3** | 96.8 peak |
| Sub-FP8 EXL3 2.5 bpw MoE + FP8 Dense/Head | 2.695 | **565.2** | 665.0 peak | **87.2** | 101.3 peak |
| EXP-054 Arm B + Drafted Decode (accept=2.5) | 3.387 | **449.6** | 529.1 / **618.3** | **69.4** | 80.6 / **95.4** |
| EXP-054 Arm B + Drafted Decode (accept=3.2) | 3.387 | **449.6** | 529.1 / **791.4** | **69.4** | 80.6 / **122.1** |

## Prefill Compute Roofline Ceilings

| Platform | Mixed Tensor Core Envelope | 16k Context Ceiling (tok/s) | 128k Context Ceiling (tok/s) |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q (`sm120-300w`) | 360 TFLOPS | ~52,185 | ~51,098 |
| DGX Spark GB10 (`sm121`) | 120 TFLOPS | ~17,395 | ~17,033 |
