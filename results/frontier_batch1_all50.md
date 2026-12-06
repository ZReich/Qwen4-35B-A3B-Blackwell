# Frontier Batch 1 Complete 50-Idea & Zombie-Synergy Ledger (`Qwen/Qwen4-35B-A3B-FP8`)

> **Filter Summary:** **50** brand-new ideas (`FR-B1-S01..S25`, `FR-B1-Q01..Q25`) + **6** Zombie-Synergy combinations (`ZOMBIE-1..6`) evaluated across Stage-1 Math/Roofline Verification, Stage-2 Real-Weights GPU Sweeps (`server1`, `RTX PRO 6000 Blackwell Max-Q sm_120`, `<= 300.00 W`), Stage-3 Synergies, and Iteration-2 Remediation (`Q12/Q13` true backward LDLQ, `Q01/S17` disjoint `22K` calib, `S01/S15/S21/S16/S25` kernel fixes, `Q06/Z2` `>=248044` special-token FP8 pinning).
> **Oracle Reference (`Qwen/Qwen4-35B-A3B-FP8`):** `PPL = 1.33313` (`Math + Code + Needle_1k`), `56.0252 GiB` (`64,361` tensors), `5.640 GB/tok` official decode (`270.0 tok/s` `sm_120`, `41.7 tok/s` `sm_121`).
> **Pass Bars:** Quality/Lossy `KL <= 0.015`, `Top-1% >= 98.0%`, `NeedleKL <= 0.015` (plus idea-specific Stage-1 bars); Exact/Kernels `>= +5%` CUDA-Graph speedup within spec.

---

## Part A: Speed, CUDA Kernels & Hybrid Architecture (`FR-B1-S01..S25`) — `10 KEEP / 15 KILL`

| ID | Idea | Stage 1 | Stage 2 Measured Metrics (`server1 sm_120`) | Verdict | Kill Reason / Blueprint Note |
|---|---|---|---|---|---|
| `FR-B1-S01` | Packed Multi-Proj Fusion (`GDN in_proj_qkvzab` + `QSA qkv_idx`, `N_qsa=9856`) | PASS (`PW=12352`, `QSA=9856`, `-120` launches) | `B1: 1.42x` vs scalar (`<1.5x`; `1.22x` vs sep cuBLAS); `B4/8/16: 3.13x/5.76x/10.66x` (`1.78x-1.79x` vs sep cuBLAS); `diff=0.0039..0.0156` | **KEEP (`B>=4`)** | `B>=4` passes `>=1.5x` cleanly (`B=1` `1.42x < 1.5x` scalar bar; scalar baseline loops `b` serially) |
| `FR-B1-S02` | HC 4-Stream Spectral Mode Folding (`C=4->2`) | NOTE (`H_res=I_4` in `Qwen4Exp`) | `sigma3/sigma1 = 0.2504 > 0.25`; `rank=2: KL=9.557, Top1=2.35%`; `rank=3: KL=1.308, Top1=66.2%` | **KILL** | Exceeds `0.25` spectral bar & catastrophic `KL` |
| `FR-B1-S03` | HC `W_down` SVD Rank Reduction (`256->64..128`) | PASS (`-254.8 MB` FP8) | `r=64: KL=4.841, Top1=38.3%`; `r=96: KL=0.649`; `r=128: KL=0.301, Top1=91.8%` | **KILL** | All ranks `<=128` fail `KL <= 0.015` |
| `FR-B1-S04` | `SAFE-TOPK-HEAD` Cauchy-Schwarz `248K` Prune | PASS (`tau=993 KB`) | `K1=256/512/768`: `prune=0.00%` (`exact=100%`) | **KILL** | Bound vacuously loose in 2048D (`0% < 40%`) |
| `FR-B1-S05` | Fused `mlp.gate` + Parallel 256E Top-8 Triton | PASS (`-40` launches) | `B1: 0.83x (721.3->864.5 us)`; `B8: 1.01x`; `B16: 1.05x`; `idx_match=75.0..100.0%` | **KILL** | Slower than cuBLAS + tie/order mismatch (`<1.3x`) |
| `FR-B1-S06` | GDN `g_hv` Dual-Tier Fast-Forget Ring | PASS (`16 KB->512 B`) | `g<0.50: 11.4%`, `g<0.70: 16.5% < 20%`; `tau=0.75: KL=0.00245, Top1=100%, NKL=0.00788` | **KILL** | Failed `<20%` Stage-1 bar (resurrected in `ZOMBIE-3`) |
| `FR-B1-S07` | GDN Circular-Ring `conv1d(k=4)+SiLU+L2` | PASS (`1.475 MB` ring) | `B1: 613.2->32.8 us (18.70x)`; `B4: 20.50x`; `B8: 18.84x`; `B16: 16.71x`; `diff<=0.00049` | **KEEP** | Massive CUDA-Graph win (`ring_idx=0` vs 7 eager PyTorch ops) |
| `FR-B1-S08` | GDN Online Low-Rank Factored State (`r=16..32`) | PASS (`2.67x` at `r=24`) | `top16=99.35%`, `top32=99.86%`; `r=16: KL=0.00261, Top1=100%, NKL=0.00978`; `r=32: NKL=0.01356` | **KEEP** | `r=16` & `r=32` pass all bars (`r=24` NKL `0.0165`) |
| `FR-B1-S09` | Zero-Copy `K<=16` GDN Speculative Verify | PASS (`1 KB` SMEM) | `K=8: 2.09x..2.28x`; `K=16: 2.23x..2.41x`; `max_abs_diff <= 0.00049` | **KEEP** | Register-tiled single state load (1-ULP BF16 output diff) |
| `FR-B1-S10` | Cross-Head Paired `(2*hk,2*hk+1)` GDN Kernel | PASS (`2:1` V:K) | `B1: 63.6->71.7 us (0.89x)`; `B4..16: 1.00x..1.02x` | **KILL** | `B1` regression from 2x register pressure |
| `FR-B1-S11` | Cross-Layer QSA Indexer Forwarding (`L_{m-4}->L_m`) | PASS (`10` QSA layers) | `Recall@2048=61.31%` (`>=55%`); `LongNeedleKL=0.00557`; `Top1=95.45%` (`<98%`) | **KILL** | `Top-1 < 98%` (L39 recall `48.1%`; `ZOMBIE-4` also `<98%`) |
| `FR-B1-S12` | QSA Indexer Hot-FP8 / Cold-2b KV Tiering | PASS (`20->2.5 GiB`) | `LongNeedleKL=0.065069 > 0.015`, `Top1=95.45%` | **KILL** | Unrotated cold 2-bit KV breaks Needle KL |
| `FR-B1-S13` | QSA 75% NoPE `96d` Two-Stage Cascade (`2048->512`) | PASS (`2.56x` BW) | `top-512`: `mass=93.98% < 99%`, `LongNeedleKL=0.02123 > 0.015` | **KILL** | Drops `>1%` softmax mass & fails Needle KL |
| `FR-B1-S14` | Fused QSA Single-Pass `chunks+merge+gate` | PASS (`chunks<=4`) | `B1: 1077.7->675.4 us (1.60x)`; `B4: 7.70x`; `B8: 15.32x`; `B16: 19.87x`; `diff<=1e-5` | **KEEP** | `-30` launches/tok (`B16` amplified by `repeat_interleave(8)` HBM in baseline) |
| `FR-B1-S15` | 11-Bit SMEM Radix-Histogram Top-512 (`fn_qsa_select`) | PASS (`8 KB` SMEM) | End-to-end w/ scatter+`topk(4096,512)`: `8K: 0.69x`; `32K..262K: 0.80x` (`exact=True`, clustered guard ok) | **KILL** | Slower than `torch.topk(512)` across `8K..262K` when full scatter+`topk` included |
| `FR-B1-S16` | Shared-Expert Slot-256 Epilogue Fusion | PASS (`F=512` match) | `B1: 2859.5->2465.0 us (1.16x)`; `B4/8/16: 1.19x/1.19x/1.20x`; `diff<=0.003906` | **KEEP** | Pre-packed 9-slot proxy (`diff<=0.0039 <= 0.0156`); `-160` launches/tok |
| `FR-B1-S17` | GPU-VRAM Zipf Hot-Cache (`256-512 MB`) for PLE | NOTE (`160M x 128`) | Disjoint `22K` calib -> unseen eval+needle (`200,336` queries): `2MB=19.83%`, `8MB..512MB=21.03% < 25%` | **KILL** | Fails `<25%` bar on unseen text under `22K` warmup (needs `>=10M`-tok table) |
| `FR-B1-S18` | GDN-Hidden Top-2 Confidence MoE Prefetch | PASS (`6.0 MiB/L`) | Early pre-GDN/QSA gate `Top-2 in actual Top-8 = 67.99% < 75%` | **KILL** | Fails `<75%` Stage-1 recall threshold |
| `FR-B1-S19` | Block-128 Aligned SiLU Zero-Tile Skip (`F=4x128`) | PASS (`[128,128]` align) | `q15 (14.6% < 15%): KL=0.00746, NKL=0.0138`; `q25 (24.1%): KL=0.01615, NKL=0.04687` | **KILL** | Insufficient silence (`<15%`) below `0.015` KL |
| `FR-B1-S20` | `MTP-COPY-ARBITER` (`MTP` + `SAM16`) | PASS (`0.859B` MTP) | Refactor trace: `4.85 -> 5.04 tok/rnd` (`+0.187 < +0.25`) | **KILL** | Missed `+0.25` on copy-heavy refactor; **WIN in `ZOMBIE-5` (`+0.442`)** |
| `FR-B1-S21` | Multi-Stream Overlap Behind 32-CTA GDN (`C>=2`) | PASS (`32/188` SMs) | `B=1 GDN->Router`: **KILLED** (data dep); `C=2` `GDN||GDN: 293.5->153.7 us (1.91x)`, `GDN||Router: 1.38x` | **KEEP (`C>=2`)** | Strictly `C>=2` data-independent overlap (`B=1` single-req `GDN->Router` illegal) |
| `FR-B1-S22` | `sm_121` UMA GPU-Direct PLE Gather + Gate | PASS (`128B` coalesced) | Pinned-host Stage-1: `B1: 4.59x`; `B4..16: 2.60x..2.95x` | **KEEP** | Stage-1 PASS; queued for `sm_121` A-B-B-A |
| `FR-B1-S23` | CUDA-Graph Fork-Stream `shared_expert` Overlap | PASS (`0` router dep) | `B1: 1.12x`; `B4: 1.18x`; `B8/16: 1.17x`; `diff=0.0` | **KEEP** | Ideal companion for EXL3 MoE |
| `FR-B1-S24` | `300W` TDP Prefill Micro-Chunking (`M<4096`) | PASS | `M512: 294.9`, `M1024: 364.0`, `M2048: 427.2`, `M4096: 470.4 tok/s` (`127W, 2347 MHz`) | **KILL** | Monotonic slowdown (`M=4096` optimal) |
| `FR-B1-S25` | Fused `HC+RMSNorm+Dynamic Block-128 FP8` | PASS (`16x128` warp) | Kernel `1.50x..1.52x` (`187.8->125.4 us`, 1-ULP `diff<=0.248`); Full-model `KL=0.00489, Top1=99.30%, NKL=0.01218` | **KEEP** | Halves HC output writes + deletes 80 quant passes |

---

## Part B: Quantization & `<= 24 GiB` Compression (`FR-B1-Q01..Q25`) — `4 KEEP / 21 KILL`

| ID | Idea | Stage 1 | Stage 2 Measured Metrics (`server1 sm_120`) | Verdict | Kill Reason / Blueprint Note |
|---|---|---|---|---|---|
| `FR-B1-Q01` | `PLE-FreqTier` (`Hot-8% FP8 + Cold-92% 3.125b/3.25b`) | PASS (`8.381/8.655 GiB`) | Disjoint `22K` calib (`5.22%` eval hot hit): `PPL=1.31975, KL=0.007114, Top1=98.36%, NKL=0.017599 > 0.015` | **KILL** | Passed `KL`/`Top1`, failed `NeedleKL <= 0.015` on `22K` calib (needs `>=10M`-tok Zipf or `4b` cold) |
| `FR-B1-Q02` | `PLE-SubspaceQuant` (Block-`O(128)` SVD `3.125b`) | NOTE (must be `16xO(128)`) | `top48 energy=49.02% < 80%`; `KL=0.008708, Top1=98.12%, NKL=0.009825` | **KILL** | Fails `<80%` SVD energy bar |
| `FR-B1-Q03` | `PLE-RowScale-RVQ` (`2.625b` 8D RVQ) | NOTE (`+0.125` scale) | `P99/P10=1.33 < 2.0`; `rel_mse=0.058 > 0.04`; `NKL=0.023723 > 0.015` | **KILL** | Fails dynamic-range, MSE, and Needle KL bars |
| `FR-B1-Q04` | `PLE-DeadBucketStrip` (1-bit bitmap) | PASS (`30 MB` meta) | `drop15%: NKL=0.09039`; `drop25%: NKL=0.04457 > 0.015` | **KILL** | Dropping lowest-norm PLE rows breaks Needle |
| `FR-B1-Q05` | `ScalePack-E8M0/UINT8` (`31,488` F32 scales) | NOTE (`UE4M3` 6% step) | `fp8: err=5.88%, KL=0.00482`; `log_u8: err=3.64%, KL=0.00338` | **KILL** | Fails `<=1.5%` rel err & `<=0.0005` KL delta |
| `FR-B1-Q06` | `VocabBand-Head` (`16K+specials>=248044 FP8 + 49K INT4 + 182.5K 2.5b`) | PASS (`0.190 GiB`) | `PPL=1.33592, KL=0.001533, Top1=99.77%, NKL=0.000675` (`204.40 MB/tok` w/ specials) | **KEEP** | `-0.757 GiB` VRAM & `-0.8131 GB/tok` vs BF16 (`-0.3045 GB/tok` vs FP8) |
| `FR-B1-Q07` | `LazyTail-Head` (64-Cluster CS Tail Skip) | PASS (`33.6 MB` L2) | `exact_CS_64cluster_skip=0.00%`, `band0_top1_hit=92.51%` | **KILL** | `0.00% < 60%` Cauchy-Schwarz skip rate |
| `FR-B1-Q08` | `Embed-FreqNVFP4` (`16K FP8 + 232K NVFP4`) | PASS (`0.280 GiB`) | `PPL=1.33329, KL=0.003845 > 0.003, Top1=99.30% < 99.5%, NKL=0.01364` | **KILL** | Missed tight `0.003/99.5%` bar (`ZOMBIE-2` passes global bar) |
| `FR-B1-Q09` | `MTP-2.5b + ViT-Strip` | PASS (`-1.40 GiB`) | `MTP-2.5b: cos=0.8981, top1_agree=29.54%`; `ViT=0.832 GiB` | **KILL** | `MTP-2.5b` draft agreement collapsed (keep ViT `--text-only` strip) |
| `FR-B1-Q10` | `SplitPlane-MoE` (Top2=`4b`, Tail6=`2b` = `2.50b`) | PASS (`0.315 GB/tok`) | `PPL=1.36977, KL=0.071298, Top1=95.54%, NKL=0.218777` | **KILL** | Tail-6 `2-bit` severely degrades Needle (`0.219`) |
| `FR-B1-Q11` | `ShExp-ResidualAnchor` (`shared_expert` ridge) | PASS (`0` VRAM) | `Uncomp 2.5b KL=0.06585 -> Anchored KL=0.07844 (-19.12%)` | **KILL** | Calibration overfit worsened held-out KL |
| `FR-B1-Q12` | `SwiGLU-PairScale` (Jacobian `2b/2.5b/3b`) | PASS (`shared_gu_in`) | True backward LDLQ (`n=16` L23 experts): **`MSE cut = +14.74% > 5%`** | **KEEP** | Flipped from `-23.22%` KILL after fixing Cholesky LDLQ bug (`0%` runtime cost) |
| `FR-B1-Q13` | `DownProj-ShrinkLDLQ` (Ledoit-Wolf Rare Experts) | PASS (`shared_gu_in`) | True backward LDLQ (`n=16` rare experts): **`MSE cut = +36.07% > 4%`** | **KEEP** | Cures rank-deficient rare-expert Hessians (`0%` runtime cost) |
| `FR-B1-Q14` | `GDN-QSA-FisherCurve` (`2.60 bpw` avg) | PASS (`9.75 GiB`) | `Unif 2.60b: KL=0.0913, NKL=0.0812`; `Fisher: KL=0.0893, NKL=0.1424` | **KILL** | Did not beat uniform on `NeedleKL` (`0.142 > 0.081`) |
| `FR-B1-Q15` | `DeadNeuron-MoE-3Way` (`F=448/384` GDN trim) | PASS (`K=64` align) | `F=448: KL=0.01014, NKL=0.04236`; `F=384: KL=0.01614, NKL=0.02957` | **KILL** | Structural neuron trim breaks `NeedleKL > 0.015` |
| `FR-B1-Q16` | `GDN-HeadBit` (`INT4/6/8` by decay horizon) | PASS (`9.8 MB/seq`) | `KL=0.00305, Top1=100%, NKL=0.01323 > 0.010` vs `INT8 (0.00922)` | **KILL** | `INT4` hurt Needle (resurrected in `ZOMBIE-3`) |
| `FR-B1-Q17` | `GDN-SliceNVFP4` (`L0..2+QK FP8, V/Z/out NVFP4`) | PASS (`~0.64 GiB`) | `KL=0.00790 > 0.006, Top1=97.89% < 98%, NKL=0.01587 > 0.010` | **KILL** | Failed without FisherSmooth (resurrected in `ZOMBIE-1`) |
| `FR-B1-Q18` | `HC-RankCompress` (`r=128 + NVFP4`) | PASS (`0.09 GiB`) | `PPL=1.82541, KL=0.350486, Top1=89.44%, NKL=0.250698` | **KILL** | HC `W_down` rank reduction collapses quality |
| `FR-B1-Q19` | `ShExp-WH-NVFP4` (`L3..38 NVFP4, rest FP8`) | PASS (`0.071 GiB`) | `PPL=1.33944, KL=0.00429 (>0.002), Top1=99.06%, NKL=0.010411` | **PASS (Global)** | PASS Global `<=0.015`; missed tight `<=0.002` bar at `KL=0.00429` (RTN NVFP4 proxy); in `ZOMBIE-1` |
| `FR-B1-Q20` | `GDN-HeadScale-QKV` (Per-128-row `global_scale`) | PASS (`0` BW) | `KL=0.00885 > 0.00798` (`EXP-072a`), `NKL=0.02994` | **KILL** | Per-slice `gs` worsened Needle KL vs tensor `gs` |
| `FR-B1-Q21` | `QSA-NoPE-AsymQuant` (`64d RoPE FP8`, rest `NVFP4`) | PASS (`0.152 GiB`) | `KL=0.00707, Top1=98.83%, NKL=0.03396 > 0.010` | **KILL** | Failed without FisherSmooth (resurrected in `ZOMBIE-1`) |
| `FR-B1-Q22` | `NoPE-K-Subspace` (`O(192)` + `1.75b` KV) | PASS (`1.81 bpw`) | `top64 SVD=52.4% < 75%`, `LongNeedleKL=0.79101, Top1=72.73%` | **KILL** | `1.75b` NoPE KV collapsed long-context Needle |
| `FR-B1-Q23` | `QSA-SparseIdx-Q4` (`INT4` 4-tok indexer) | PASS (`2x` scan) | `recall@2048=78.71% < 99%`, `LongNeedleKL=0.02623, Top1=95.45%` | **KILL** | QSA indexer requires `FP8` precision |
| `FR-B1-Q24` | `RMSNorm-FisherSmooth` All-412-Dense `NVFP4` | PASS (`0.914 GiB`) | `2.57x` NeedleKL cut (`0.0704->0.0274`), `KL=0.01311, Top1=97.65%` | **KILL** | `Top1 < 98% & NKL > 0.012` (resurrected in `ZOMBIE-1`) |
| `FR-B1-Q25` | `Untied-EmbedHead-Delta` (`L = E*M + R`) | PASS (`0.42 GiB`) | `R^2=0.3118 >= 0.30`, Bridge `KL=0.04613 > 0.015, Top1=95.77%` | **KILL** | `2.5b` residual `R` fails `KL <= 0.015` |

---

## Part C: Stage-3 Zombie-Synergy (`Kill + Kill = Win`) & Composite `<= 24 GiB` Tests (`ZOMBIE-1..6`)

| ID | Combination Tested | Measured Metrics (`server1 sm_120`) | Verdict | Takeaway |
|---|---|---|---|---|
| `ZOMBIE-1` | `Q24` FisherSmooth + `Q17` + `Q21` + `Q19` w/ `FP8` guard on `HC, L0..2, GDN-QK, QSA-RoPE` | **`PPL=1.31547, KL=0.014509, Top1=98.59%, NKL=0.012428`** | **WIN** | **`1.2005 GiB`** (`-2.0495 GiB`, `-2.2006 GB/tok`); `<0.0005` margin -> Batch-2 `>=400`-chunk `KLD_net` + McNemar re-gate |
| `ZOMBIE-2` | `Q08` Tri-Band Embed (`16K+Specials>=248044 FP8 + 48K INT6 + 184K NVFP4`) | `PPL=1.33234, KL=0.004132, Top1=99.30%, NKL=0.014808` | **PASS (Global)** | **`0.301 GiB`** (`-0.647 GiB`); `<0.0005` NKL margin -> Batch-2 `>=400`-chunk `KLD_net` + McNemar re-gate |
| `ZOMBIE-3` | `S06` (`g<0.50` ring) + `Q16` (`0.50..0.80` INT6, `>0.80` INT8, L0 FP32) | **`PPL=1.33150, KL=0.002611, Top1=99.50%, NKL=0.010721`** | **WIN** | Beats `INT8_L0FP32` KL (`0.002611 < 0.002665`), `-25%` state BW |
| `ZOMBIE-4` | `S11` Selective Fwd (`L15/23/31`) + `Q23` INT4 Indexer | `LongNeedleKL=0.006951, Top1=95.45%` (`< 98%`) | **KILL** | `Top-1 < 98%`; keep QSA indexer in `FP8` |
| `ZOMBIE-5` | `S20` `MTP(t+1)->SAM16(min2)` on JSON Tool-Calls | **`base=3.828 -> arbiter=4.269 tok/rnd (+0.442 > +0.25)`** | **WIN** | Clears `+0.25` bar (`100%` lossless) on JSON tool schemas |
| `ZOMBIE-6` | End-to-End Composite `21.02 GiB <= 24 GiB` (`Q01+Q06+Z1+Z2` + scalar `2.76875b` MoE proxy) | `PPL=1.42661, KL=0.09498, Top1=94.13%, NKL=0.14840` | **DIAGNOSTIC** | `MoE=10.3828 GiB` (`2.76875 bpw`), left `gdn_out` FP8 w/o `FisherSmooth`; proves real `exl3-fast-quant` (`QTIP 256D + Q12 + Q13`) is required for `<=3b` MoE |
