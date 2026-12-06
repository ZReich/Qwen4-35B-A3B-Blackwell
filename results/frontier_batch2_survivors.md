# Frontier Batch 2 Zero-Drift Quantization — Survivors & Stage-3 Zombie Synergies

- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (real weights on `server1` RTX PRO 6000 `sm_120`, `<= 300.00 W`)
- **Reference Engine/Chip Noise Floor (`eta_0`):** `0.0071` (`B=1` vs `B=8` `kld_40chunk`, `stt_40chunk=97.187%`, `thin_margin_stt=86.079%`; `EXL3_GR_MIX_TILED=0 vs 1`: `0.000000`)
- **Oracle Baseline:** `PPL_40=6.14223`, `PPL_120=1.70664`
- **Counts:** `50/50` Stage-1 Math PASS | **`6/50` Stage-2 PASS** (`6` Policy/Conditional/Deferred/Invalid, `38` honest KILLs) | **`4/8` Stage-3 Zombie-Synergies PASS**
- **<= 24 GiB Composite Recipes (incl. +0.474 GiB `FR-B2-07` sidecar + state + 2.0 GiB scratch):** Recipe A (`3.125b PLE`): `20.959` GiB host-rerank / `21.433` GiB GPU sidecar (`23.338` GiB runtime, `fits_24gib=True`); Recipe A (`4b PLE`): `23.455` GiB weights / `25.834` GiB runtime (`fits_24gib=False`); Recipe B (`3.5b MoE + Host PLE`): `17.493` GiB GPU weights w/ sidecar (`19.872` GiB runtime + `20.48` GiB P1 FP8 / `11.52` GiB P2 IQ4 host PLE, `fits_24gib=True`).
- **Stage-3 Evaluation Scope:** `ZOMBIE-B2-1`, `ZOMBIE-B2-1b_4bPLE`, `ZOMBIE-B2-2`, `ZOMBIE-B2-6` (P1 FP8), and `ZOMBIE-B2-6_P2_IQ4` all evaluate **ALL `40L x 64/256E (25%)` `gates+ups+downs` + hooked `ngm.forward` PLE**; M-Quant full `40L x 256E` EXL3 checkpoint verification is required for `<= 0.05` absolute KLD.

## M5 Bench-Lab Chart Series (Baselines, Survivors, & Stage-3 Zombies)

| ID | Type | eta_0 | KLD_total | KLD_net | STT% | McNemar (n10, n01, p) | GDN 512 / 32k | GPU / Host PLE (GiB) |
|---|---|---:|---:|---:|---:|---|---|---|
| `REF-FP8-B1vsB8` | oracle_fp8_ref | 0.0071 | 0.0071 | 0.0 | 97.187 | (0, 0, 1.0) | 0.024237 / 0.418191 | 33.76 / 38.15 |
| `BASE-GDN-INT8` | unprotected_baseline | 0.0071 | None | None | None | (None, None, None) | 0.128194 / 3.009848 | 0.0146 / None |
| `BASE-UNPROT-2B-CTRL` | unprotected_baseline | 0.0071 | 4.937247 | 4.930147 | 19.374 | (2175, 4, 0.0) | None / None | None / None |
| `BASE-C11-PROT-CTRL` | unprotected_baseline | 0.0071 | 0.010284 | 0.003184 | 96.429 | (23, 21, 0.880396) | None / None | None / None |
| `BASE-ZOMBIE6-CTRL` | unprotected_baseline | 0.0071 | 0.085602 | 0.078502 | 87.451 | (41, 61, 0.059401) | 0.042615 / 0.355043 | 22.71 / 0.0 |
| `BASE-3B-LMHEAD` | unprotected_baseline | 0.0071 | 0.027523 | 0.020423 | 90.876 | (28, 31, 0.794844) | None / None | 0.178 / None |
| `BASE-2.5B-DRAFT-LMHEAD` | unprotected_baseline | 0.0071 | 0.005246 | -0.001854 | 96.57 | (7, 10, 0.629059) | None / None | 0.148 / None |
| `BASE-4B-PLE-IQ4` | unprotected_baseline | 0.0071 | 0.020591 | 0.013491 | 95.24 | (25, 23, 0.885433) | None / None | 0.0 / 11.52 |
| `BASE-2B-PLE` | unprotected_baseline | 0.0071 | 0.089405 | 0.082305 | 91.531 | (51, 47, 0.762036) | None / None | 0.0 / 5.76 |
| `BASE-4B-NVFP4-RTN-TRUNK` | unprotected_baseline | 0.0071 | 0.05276 | 0.04566 | 91.536 | (49, 46, 0.837556) | None / None | 1.2005 / None |
| `FR-B2-07` | stage2_survivor | 0.0071 | 0.002867 | -0.004233 | 97.407 | (3, 2, 1.0) | None / None | 0.664 / None |
| `FR-B2-22` | stage2_survivor | 0.0071 | 0.080478 | 0.073378 | 89.839 | (46, 31, 0.110016) | None / None | None / None |
| `FR-B2-26` | stage2_survivor | 0.0071 | None | None | None | (None, None, None) | 0.000953 / 0.024906 | 0.0293 / None |
| `FR-B2-37` | stage2_survivor | 0.0071 | 0.040723 | 0.033623 | 93.611 | (31, 30, 1.0) | None / None | None / None |
| `FR-B2-39` | stage2_survivor | 0.0071 | 0.0 | -0.0071 | 100.0 | (0, 0, 1.0) | None / None | 0.0 / 11.52 |
| `FR-B2-44` | stage2_survivor | 0.0071 | 0.03509 | 0.02799 | 93.263 | (None, None, None) | None / None | None / None |
| `B2-ZOMBIE-1` | stage3_zombie | 0.0071 | 0.074091 | 0.066991 | 90.68 | (42, 40, 0.912157) | 0.035746 / 0.056544 | 21.433 / 0.0 |
| `B2-ZOMBIE-1b_4bPLE` | stage3_zombie | 0.0071 | 0.063823 | 0.056723 | 90.734 | (44, 47, 0.834081) | 0.035746 / 0.056544 | 23.455 / 0.0 |
| `B2-ZOMBIE-2` | stage3_zombie | 0.0071 | 0.085602 | 0.078502 | 87.451 | (41, 61, 0.059401) | 0.042615 / 0.355043 | 22.71 / 0.0 |
| `B2-ZOMBIE-3` | stage3_zombie | 0.0071 | 0.037197 | 0.030097 | 93.288 | (34, 29, 0.614655) | 0.153448 / 0.283155 | None / None |
| `B2-ZOMBIE-4` | stage3_zombie | 0.0071 | 0.03631 | 0.02921 | 92.984 | (18, 27, 0.232693) | None / None | None / None |
| `B2-ZOMBIE-5` | stage3_zombie | 0.0071 | 0.010959 | 0.003859 | 96.228 | (26, 16, 0.164149) | None / None | None / None |
| `B2-ZOMBIE-6` | stage3_zombie | 0.0071 | 0.049407 | 0.042307 | 91.575 | (35, 41, 0.566573) | 0.035746 / 0.056544 | 17.493 / 20.48 |
| `B2-ZOMBIE-6_P2_IQ4` | stage3_zombie | 0.0071 | 0.053796 | 0.046696 | 91.409 | (36, 39, 0.817554) | 0.035746 / 0.056544 | 17.493 / 11.52 |

## Stage-2 Survivors (Strict `verdict == PASS`)

| ID | Name | Key Measured Anti-Drift Metrics | Target Files | Attribution |
|---|---|---|---|---|
| `FR-B2-07` | Exact-Rerank Top-64 FP8/BF16 LM Head + Grammar Row Union | Miss=0.000000; KLD 0.005246->0.002867 (KLD_net=-0.004233); n10 7->3 (0.664 GiB w/ 0.474 GiB sidecar). | `TensorFold/zig/src/families/qwen4/model.zig` | Synthesis of Opus 5.5 OPUS-13 (RERANK Exact-Rerank LM Head) + Astra 6.2 ASTRA-25 (Grammar Row Union) |
| `FR-B2-22` | Targeted Mini-QAD / Rank-16 SVDQ Folded Into HC-Mixers & Sensitive Writers | SelfQuant L 0.132155->0.12834; KLD 0.08324->0.080478. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/model.zig` | Synthesis of Grok 4.7 Gap-5 (grok47_sota_quant_and_eval.md) + Grok 4.6 E24 (HC-mixer compensation bus) + E21 (SVDQ rank-16 residual, arXiv:2411.05007) + G38 (SelfQuant, arXiv:2611.40586) |
| `FR-B2-26` | BFP15-64B Block-32 Shared-Exponent 15-Bit Mantissa GDN Recurrent State | 30 MiB/req; L0 512=0.000953, 32k=0.024906 (16.8x cleaner than BF16, 106.6x vs INT8). | `TensorFold/zig/kernels/cuda/qwen4_gdn.cu`, `TensorFold/zig/src/families/qwen4/cuda_gdn.zig`, `TensorFold/zig/src/families/qwen4/state.zig`, `TensorFold/zig/src/families/qwen4/model.zig` | [Gemini 4 Neon NEON-22 + Shin 2026 arXiv:2611.38968] |
| `FR-B2-37` | PLE-Gated Residual Lyapunov Outlier Firewall | PASS: KLD=0.040723 (net=0.033623), STT=93.611%, thinSTT=73.775%, n10=31, J=0.8235. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/ple.zig`, `TensorFold/zig/src/families/qwen4/model.zig` | [Grok D20] |
| `FR-B2-39` | Engram Receipt + Token-Hash Lookahead Async PLE Prefetch (Zero Page-Fault Jitter) | Engram Receipt dedup saved 29.32% host reads at exact KLD=0.0. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/ple.zig`, `TensorFold/zig/src/families/qwen4/model.zig` | [Astra 6.2 ASTRA-24 + Grok D19 + UFR EXP-027] |
| `FR-B2-44` | 1-Bit Trellis Parity Twin for Antithetic Batch-2 First-Order Error Cancellation | L32..39 KLD 0.054155->0.03509 (-35.2%); STT 91.375->93.263%; B1=6.17us B2=4.14us. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/kernels/cuda/flashnext_attn.cu`, `TensorFold/zig/src/families/qwen4/cuda_attention.zig`, `TensorFold/zig/src/families/qwen4/model.zig` | [Gemini 4 Neon NEON-13] |

## Stage-2 Policy Matrix, Conditional & Deferred Items (Excluded from Survivors)

| ID | Verdict | Name | Measured Summary | Target Files |
|---|---|---|---|---|
| `FR-B2-20` | **CONDITIONAL** | Blackwell E2M1 / E4M3-Snapped QTIP Trellis Codebook (Zero-Transcode MMA) | CONDITIONAL (L20_256E_g_u_d_real_cal_ids_post_ldlq_snap): Unc=0.014088 vs E4M3=0.01417 (0.58% delta); M1=0.67x, M2048=2.01x. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/model.zig` |
| `FR-B2-40` | **POLICY_MATRIX** | White-Space Gap 3: Dual-Platform PLE Residency & Precision Decision Matrix (BF16/FP8/Q8 vs 3-Bit/IQ4 on sm_121 UMA vs sm_120) | POLICY_MATRIX: P1(FP8 20.5G) KLD=0.011351 J=0.9033 [REC]; P2(IQ4 11.5G) KLD=0.020591; P3(NEON11 7.7G) KLD=0.046312 [KILLED]. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/ple.zig`, `TensorFold/zig/src/families/qwen4/model.zig` |
| `FR-B2-45` | **DEFERRED_TO_TENSORFOLD** | Single-Pass Warp-Ballot Deterministic IEEE-Float Radix Top-512 QSA Indexer (Fixing FR-B1-S15 & HF#45) | DEFERRED_TO_TENSORFOLD: 1000 tie-heavy mismatches=0 (overlap=1.0); 128K sep=61.72us vs det=104.49us (0.59x). | `TensorFold/zig/kernels/cuda/flashnext_attn.cu`, `TensorFold/zig/src/families/qwen4/cuda_attention.zig`, `TensorFold/zig/src/families/qwen4/model.zig` |
| `FR-B2-47` | **DEFERRED_TO_TENSORFOLD** | Cross-Chip sm_120 / sm_121 Bit-Identical Trellis Reconstruction & Hardware-Legal Scale Verifier | DEFERRED_TO_TENSORFOLD: EXL3 BC vs hgemm max_diff=0.000122; UE4M3_legal=True. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/model.zig` |
| `FR-B2-49` | **HARNESS_INVALID** | B10 Speculative MTP n_max=2 >= 0.62 Quant-Fidelity Gate & MTP Trunk-Residual Co-Calibration | HARNESS_INVALID (Grok B10 n_max=2>=0.62): stateful Gen Ref n1=0.0 n2=0.0; B24-4b n1=0.0 n2=0.0. | `exl3-fast-quant/exllamav3/modules/quant/exl3_lib/quantize.py`, `exl3-fast-quant/exllamav3/conversion/convert_model.py`, `TensorFold/zig/src/families/qwen4/mtp.zig`, `TensorFold/zig/src/families/qwen4/model.zig` |
| `FR-B2-50` | **DEFERRED_TO_TENSORFOLD** | Zero-Drift Device-Side GDN/PLE State Commit-Rollback Contract & Bit-Exact Rewind Tape | DEFERRED_TO_TENSORFOLD: tape_64tok_rms=0.0, wy_k16_rms=NaN (diverged), ple_ring_err=0.0. | `TensorFold/zig/kernels/cuda/qwen4_gdn.cu`, `TensorFold/zig/src/families/qwen4/cuda_gdn.zig`, `TensorFold/zig/src/families/qwen4/state.zig`, `TensorFold/zig/src/families/qwen4/model.zig` |

## Stage-3 Zombie-Synergy & Composite <= 24 GiB Stacks

| Stack | Verdict | Scope | GPU / Host (GiB) | KLD_total | KLD_net | STT% | McNemar (n10, n01, p) | GDN 32k rel-RMS |
|---|---|---|---|---:|---:|---:|---|---:|
| `B2-ZOMBIE-1` (ZOMBIE-B2-1_RecipeA_3.125bPLE) | **PASS** | 40L x 64/256E (25%) g+u+d + hooked PLE | 21.433 / 0.0 | 0.074091 | 0.066991 | 90.68% | (42, 40, 0.912157) | 0.056544 |
| `B2-ZOMBIE-1b_4bPLE` (ZOMBIE-B2-1b_RecipeA_4bPLE_Control) | **KILL** | 40L x 64/256E (25%) g+u+d + hooked PLE | 23.455 / 0.0 | 0.063823 | 0.056723 | 90.734% | (44, 47, 0.834081) | 0.056544 |
| `B2-ZOMBIE-2` (ZOMBIE-B2-2_ZOMBIE6_Control) | **CONTROL** | 40L x 64/256E (25%) g+u+d + hooked PLE | 22.71 / 0.0 | 0.085602 | 0.078502 | 87.451% | (41, 61, 0.059401) | 0.355043 |
| `B2-ZOMBIE-3` (ZOMBIE-B2-3) | **KILL** | L32..39 / 4-layer subset | N/A / N/A | 0.037197 | 0.030097 | 93.288% | (34, 29, 0.614655) | 0.283155 |
| `B2-ZOMBIE-4` (ZOMBIE-B2-4) | **PASS** | L32..39 / 4-layer subset | N/A / N/A | 0.03631 | 0.02921 | 92.984% | (18, 27, 0.232693) | N/A |
| `B2-ZOMBIE-5` (ZOMBIE-B2-5) | **KILL** | L32..39 / 4-layer subset | N/A / N/A | 0.010959 | 0.003859 | 96.228% | (26, 16, 0.164149) | N/A |
| `B2-ZOMBIE-6` (ZOMBIE-B2-6_RecipeB_17.49GiB_P1_FP8_HostPLE) | **PASS** | 40L x 64/256E (25%) g+u+d + hooked PLE | 17.493 / 20.48 | 0.049407 | 0.042307 | 91.575% | (35, 41, 0.566573) | 0.056544 |
| `B2-ZOMBIE-6_P2_IQ4` (ZOMBIE-B2-6_RecipeB_17.49GiB_P2_IQ4_HostPLE) | **PASS** | 40L x 64/256E (25%) g+u+d + hooked PLE | 17.493 / 11.52 | 0.053796 | 0.046696 | 91.409% | (36, 39, 0.817554) | 0.056544 |
