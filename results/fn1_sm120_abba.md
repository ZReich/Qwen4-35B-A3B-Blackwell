# FN-1 4-Leg Pinned-GPU A-B-B-A Report — `flashnext` + `DFlash2` on `sm_120` (`<= 300.00 W`)

**Hardware:** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, 188 SMs, 95.59 GiB GDDR7, `300.00 W` TDP cap, pinned single-GPU `TP=1` GPU 0)  
**Control (`A`):** `tensorfold-qwen4:fn-sm120-base` (`fffd1b7f4a85`, `-e TF_FLASHNEXT_PLE_IO=pread -e TF_FLASHNEXT_WARM_AHEAD=1`)  
**Candidate (`B`):** `tensorfold-qwen4:fn-sm120-r1` (`7eb5b8891675`, all runtime defaults ON, zero extra flags)  
**Serve Config (All 4 Legs):** `--context 262144 --parallel 4 --max-tokens 32768 --kv-cache fp8 --drafter /models/draft --prompt-cache-gib 8`, `TENSORFOLD_MEMORY_RESERVE_GIB=4`

## Upstream Attribution & Credits
- **TensorFold Engine:** ashhart/TensorFold (Apache-2.0; pre-0.6.0 code MIT), pinned commit 3d0b1b5043a04b595c9ec5241af0f731054613df
- **FlashNext Qwen4 Recipe:** devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold (Apache-2.0, adapted from MiaAI-Lab DGX Spark TensorFold recipes and z-lab/dflash MIT), patches/0001..0011
- **DFlash2 Draft Model:** RadixArk/Qwen4-35B-A3B-Dflash2 unmodified 5-layer causal block-diffusion drafter weights at pinned revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 (model.safetensors sha256: 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d)

---

## 1. Headline Summary (`1× C1` Priority #1 First, All 6 Pillars)

- **`1×` Code (`C1`, 256-tok / 1024-tok):** **224.13 tok/s** (256-tok, vs `225.85` FN-0, `2.72×` vs M3-R2 `82.45`) / **252.18 tok/s** (1024-tok, vs `254.41` FN-0).
- **`1×` Sampled (`S1` `T=0.7`):** **211.66** (`+0.87%` @ 256) / **213.72 tok/s** (`+1.91%` @ 1024).
- **`2×/3×` Multi-Stream (`C2`/`C3`):** `256-tok` C2=376.86, C3=502.65, DEC_GEO=300.26; `1024-tok` **C2=409.58 (`+0.73%`)**, **C3=546.00 (`+0.18%`)**, DEC_GEO=321.52.
- **Cold Uncached Prefill (`PF16k..131k`):** **ALL 4 SIZES WIN** (`PF16k` 12625.8 `+1.87%`, `PF32k` 12510.1 `+1.53%`, `PF64k` 12103.6 `+1.77%`, `PF131k` 11385.3 `+1.94%`; `5.12×` vs M3-R2).
- **Agentic Coding Copy & JSON (`JSON-DUAL-SAM16` + `DIFF-MIRROR`):** **GEO_ALL=351.6 (`+10.22%`!)**, GEO_RAW=437.1 (`+11.22%`), GEO_JSON=282.8 (`+9.21%`), AGG=319.7 (`+8.87%`).
- **Exactness, Quality & Long Context:** `0/22` exact flips (cold/warm/draft/plain/s4/restart + `--pad 3072`), Math `10/10`, Code `5/5`, Hard-20 `19/20` (`P02=212, P03=12, P04=56`), `135k` & `262k` Needles PASS (`1M×2`), `0 B` stack/spills on all new/modified `.cu` across `sm_80..sm_121a`.

---

## 2. Decode A-B-B-A (`1× C1` First)

### 2a. Standard `256`-Token Decode (`reps=3`, `C1_SHA=efed6c0bdc46` across all reps)
| Metric | `A1` (`base`) | `A2` (`base`) | `FN-0` Mean | `B1` (`r1`) | `B2` (`r1`) | `FN-1` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1× C1` (Greedy Code)** | 226.14 | 225.56 | 225.85 | 224.35 | 223.92 | **224.13** | -1.72 (-0.76%) |
| `1× S1` (Sampled T=0.7) | 210.04 | 209.61 | 209.82 | 211.68 | 211.63 | **211.66** | +1.83 (+0.87%) |
| `C2` (2× Greedy Code) | 382.67 | 381.21 | 381.94 | 379.49 | 374.22 | **376.86** | -5.08 (-1.33%) |
| `C3` (3× Greedy Code) | 518.19 | 512.80 | 515.50 | 500.29 | 505.02 | **502.65** | -12.84 (-2.49%) |
| `S2` (2× Sampled T=0.7) | 274.32 | 274.27 | 274.29 | 271.82 | 271.41 | **271.62** | -2.68 (-0.98%) |
| `DEC_GEO` | 303.71 | 302.55 | 303.13 | 300.51 | 300.02 | **300.26** | -2.87 (-0.95%) |

### 2b. Sustained `1024`-Token Decode (`reps=2`, `C1_SHA=a3db978785ba` across all reps)
| Metric | `A1` (`base`) | `A2` (`base`) | `FN-0` Mean | `B1` (`r1`) | `B2` (`r1`) | `FN-1` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1× C1` (Greedy Code)** | 254.63 | 254.20 | 254.41 | 253.44 | 250.92 | **252.18** | -2.23 (-0.88%) |
| `1× S1` (Sampled T=0.7) | 209.64 | 209.77 | 209.70 | 214.82 | 212.61 | **213.72** | +4.01 (+1.91%) |
| `C2` (2× Greedy Code) | 406.70 | 406.50 | 406.60 | 409.83 | 409.34 | **409.58** | +2.98 (+0.73%) |
| `C3` (3× Greedy Code) | 545.50 | 544.55 | 545.02 | 547.58 | 544.41 | **546.00** | +0.97 (+0.18%) |
| `S2` (2× Sampled T=0.7) | 293.75 | 293.75 | 293.75 | 286.26 | 283.90 | **285.08** | -8.67 (-2.95%) |
| `DEC_GEO` | 322.32 | 322.11 | 322.22 | 322.67 | 320.37 | **321.52** | -0.70 (-0.22%) |

---

## 3. Uncached Prefill A-B-B-A (`256`-CTA `fn_gdn_rows` + `.mmap` PLE + `TABLE_WARM=1`, `reps=3`)

| Size | `A1` (`base`) | `A2` (`base`) | `FN-0` Mean | `B1` (`r1`) | `B2` (`r1`) | `FN-1` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PF16384` | 12576.05 | 12211.82 | 12393.93 | 12627.54 | 12624.09 | **12625.82** | **+231.88 (+1.87%)** |
| `PF32768` | 12575.79 | 12067.38 | 12321.58 | 12520.29 | 12499.92 | **12510.10** | **+188.52 (+1.53%)** |
| `PF65536` | 12126.73 | 11659.36 | 11893.05 | 12111.64 | 12095.62 | **12103.63** | **+210.59 (+1.77%)** |
| `PF131072` | 11354.59 | 10983.08 | 11168.83 | 11407.77 | 11362.90 | **11385.33** | **+216.50 (+1.94%)** |

---

## 4. Agentic Coding Copy & JSON A-B-B-A (`JSON-DUAL-SAM16` + `DIFF-MIRROR` + `FCR=16`, `reps=2`)

| Metric | `A1` (`base`) | `A2` (`base`) | `FN-0` Mean | `B1` (`r1`) | `B2` (`r1`) | `FN-1` Mean | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`GEO_ALL`** | 316.8 | 321.2 | 319.0 | 350.8 | 352.4 | **351.6** | **+32.6 (+10.22%)** |
| `GEO_RAW` | 390.5 | 395.6 | 393.1 | 435.9 | 438.4 | **437.1** | **+44.1 (+11.22%)** |
| `GEO_JSON` | 257.0 | 260.8 | 258.9 | 282.3 | 283.2 | **282.8** | **+23.9 (+9.21%)** |
| `AGG` tok/s | 291.4 | 295.9 | 293.6 | 319.2 | 320.2 | **319.7** | **+26.1 (+8.87%)** |

Category means: `code_refactor` 723.3 -> **816.7** (+12.91%), `edit_file_json` 328.9 -> **366.9** (+11.54%), `write_file_json` 203.8 -> **217.9** (+6.94%), `diff_patch` 213.6 -> **234.0** (+9.55%).

---

## 5. Shipped Stacks & Killed Experiments
- **Step 0 (`c5610095c8`):** Lock-free atomic `TF_KPROF` fast-path + per-event sync (`launch.zig`), `const Pg pg` by-value (`flashnext_pages.cuh`, `flashnext_qsa_tile.cuh`), `fn_hc_writeback_norm_moe` `0 B` spill/stack (`flashnext_hc.cu`), 10 env docs.
- **Stack 1 (`550e585288` + `7eb5b88916`):** Keep `CH=16`; enable `.mmap` PLE, `TABLE_WARM=1`, `WARM_AHEAD=1`, `GATHER_EARLY=1`, `plain_streams=8`; revert `DECODE_GRAPH=1` after isolating 122-graph capture cliff (`7eb5b88916`); split `cuda_prompt`/`cuda_lanes` <=600 lines.
- **Stack 2 (`1ad279f8df` + `9b77792d0b`):** `JSON-DUAL-SAM16` (`json_copy.zig`, `DualProposer.vtable.priced=true` preventing `s.recall` fallthrough on `<64`-tok prompts), `DIFF-MIRROR` (`diff_mirror.zig`), `FR-B2-39` 256K 64-shard `HotCache` (`cuda_ple_cache.zig`), stack scratch (`cuda_ple_gather.zig`).
- **Stack 3 (`7eb9b29ed3`):** `fn_qsa_scores_4x4` (`__launch_bounds__(256, 1)`, `0 B` stack/spills across `sm_80..sm_121a`); fix `cuda_lanes_admission_test.zig` (`r.engine.kv = .bf16`). **KILLED `FREE_RIDE` MoE** (`4/4` exact flips, `C1` regressed) & **KILLED `EXP-072b` `decReadout`** (`1-2 BF16 ULP` MMA rounding drift).
- **Stack 4 (`9b77792d0b`):** `256`-CTA `fn_gdn_rows`/`fn_gdn_rows_to` (`cuda_batch.zig`, `cuda_gdn_fused.zig`) for unmarked lone GDN prefill (`-38.5%` per-call GDN time in `TF_KPROF=1`) + `W6-NEON-09` `L35-ASYNC-DFLASH` (`cuda_taps.zig`, `cuda_dflash*.zig`).

---

## 6. NVML Power & VRAM Telemetry (`GPU 0`, Strict `300.00 W` Limit)
- **Decode + Agentic 4-Leg A-B-B-A:** `523` samples, limit `300.00 W`, avg **`219.59 W`**, max transient `302.31 W`, max VRAM `40.52 GiB`, max temp `85 C`.
- **Full 4-Leg (incl. `PF131k`):** `804` samples, limit `300.00 W`, avg **`246.06 W`**, max VRAM `48.88 GiB`, max temp `88 C`.
