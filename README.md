# Qwen4-35B-A3B-Blackwell

Single-GPU (`TP=1`) **TensorFold** (`flashnext` + `DFlash2`) optimization, dual-platform Blackwell Speed Climb, and `<= 24 GiB` anti-drift `EXL3` quantization for **`Qwen/Qwen4-35B-A3B-FP8`** across:

- **Discrete Blackwell (`sm_120`)**: NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GiB GDDR7, `1,792 GB/s`, strictly capped at **`<= 300.00 W`**).
- **Unified Blackwell (`sm_121`)**: NVIDIA DGX Spark GB10 (128 GiB unified LPDDR5X, `273 GB/s`).
- **`<= 24 GiB` Consumer-Class Budget (`EXL3-3090-v1`, `2.633 bpw`)**: Sensitivity-calibrated anti-drift EXL3 checkpoint fitting `128K` in `14.9–16.1 GiB` and `262K` + `DFlash2` in `<= 22.1 GiB`.

> **Active Lab Repository:** Both flagship Official-FP8 tracks (`M3` `sm_120` and `M4` `sm_121`) and `MQ3B1` (`<= 24 GiB` EXL3 on `flashnext + DFlash2`) are unanimously verified and live below. Active climbs (`MQ3B2`, `M4C` Spark EXL3, `M-Frontier Phase 2`, and `M5` Final Graduation Certification) continue to push these numbers higher.

---

## Certified Benchmarks (`1x` Single-Stream First)

All numbers below are independently verified with pinned seeds, `0 B` CUDA register spills across `sm_80..sm_121a`, `compute-sanitizer --tool memcheck` (`0` errors), and strict `<= 300.00 W` board power on `sm_120`.

| Build & Platform | **`1x` Single-Stream (`C1`)** | **`1x` Agentic / JSON** | **Cold Prefill** | **Multi-Stream (Secondary)** | **Context, Exactness & Quality** |
|---|---:|---:|---:|---:|---|
| **RTX PRO 6000 (`sm_120`, `<= 300 W`) · Official FP8** (`M3 FN-2+`, `flashnext + DFlash2`) | **`300.14–300.47 tok/s`** *(`1024`-tok, `+20.2%`)* · **`282.1–284.7`** *(`256`-tok, `+26.9%`)* · `1x S1 235.7` | **`600.5–615.2`** `GEO_ALL` · **`696.5–707.5`** `GEO_JSON` *(lossless!)* | **`13,102–13,385`** *(`16K`)* · `12,956–13,404` *(`32K`)* · `11,801` *(`131K`)* | `C2 439.6` · `C3 545.1` · `C8 862.0` | **`980K (~1M)` Needle PASS** (`6,592` PF / `71.1` dec, `71.1 GiB`, `250.2 W` avg) · **`Hard-20 19/20 (95%)`** · `Math 10/10` · `Code 5/5` · `0` flips |
| **DGX Spark GB10 (`sm_121`) · Official FP8** (`M4 TB-PROMOTE`, `flashnext + DFlash2`) | **`65.85 tok/s`** *(`climb_bench`, `+18.01%` vs stock)* · **`55.00`** *(`bench_streams` code)* · **`53.2–53.9`** *(`cold_16k`)* | **`143.1`** `GEO_ALL` · **`164.1`** `GEO_JSON` *(`+160%` lossless!)* | **`4,426–4,523`** *(`16K`)* · `3,617` *(`256K`)* | `C2 104.7` · **`C4 194.1–194.9`** *(`4 x 1M` FP8 KV)* | **`5/5` Needles to `982,038` tok (`~1M`) PASS** · **`Hard-20 19/20 (95%)`** · **`exact 6/6 + 3K-pad 6/6` BF16 bit-identical SHAs** · `1,784/1,784 LOCAL:0` |
| **`<= 24 GiB` Anti-Drift EXL3 (`2.633 bpw`)** (`MQ3B1` on `sm_120`, `flashnext + DFlash2`) | **`300.8–310.4 tok/s`** *(code, `324.0` peak)* · `191.0–217.2` *(reasoning)* · **`136.1–137.7`** *(Plain)* | Active in `MQ3B2` | Active in `MQ3B2` | Active in `MQ3B2` | **`<= 22.11 GiB <= 24.0 GiB`** (`<= 259.5 W`) · **`eval-108 = 98.15%` Top-1 (`KL 0.0151–0.0188`)** · **`Hard-20 18/20 (90%)`** · `0` restart flips (`Plain == DFlash2`) · `135K/262K` Needles PASS |

*(Note: `MQ3B1` EXL3 speeds were measured inside `<= 22.11 GiB` VRAM on `sm_120`; dedicated `MQ3B2` speed climbs and `M4C` DGX Spark EXL3 runs are currently in progress.)*

---

## Key Engineering Breakthroughs Included in `patches/`

1. **`HEAD_FP8=1` + `FR-B2-07` (`fn_head_rerank_top64`) — Byte-Exact Large-Vocab Decode Boost:**
   - Quantizing Qwen4's `248,320`-row `lm_head` to FP8 alone loses `Hard-20` accuracy (`19/20 -> 16/20`). Pairing it with a `0 B`-spill Top-64 exact BF16 rerank kernel (`patches/fn_r2/`, `patches/m4_trackb/`) restores **100% BF16 bit-identical SHAs (`Hard-20 19/20`, `exact 6/6`)** while lifting DGX Spark **`1x C1` `+16%`** (`55.9 -> 65.85` `climb_bench` / `C4 194.9`) and PRO 6000 `1x C1` past **`300 tok/s`**.
   - Optional mapped pinned-host BF16 rerank path (in `MQ3B2`) saves **`-970 MiB` VRAM** while holding full `Hard-20` parity.
2. **Super-Linear Speculation & Pure-Zig Drafting (`GITTINS-BLOCK` + `L35-ASYNC-DFLASH` + `JSON-DUAL-SAM16` + `DIFF-MIRROR`):**
   - Dynamic MoE-union-aware `DFlash2` draft length (`W6-U04`, `alpha=0.035`) + Layer-35 early asynchronous `DFlash2` overlap (`W6-NEON-09`) lifted PRO 6000 `1x C1` **`+20%..+27%`** (`226 -> 300.5`) and Spark `1x C1` `+4.3%` with **`0` flips**.
   - Zero-VRAM pure-Zig `JSON-DUAL-SAM16` + `DIFF-MIRROR` (`FCR=16`) boosted `1x` Agentic JSON **`+148%` (`696.5 tok/s`)** on `sm_120` and **`+160%` (`164.1 tok/s`)** on `sm_121`.
3. **Zero-Spill 7-SM Blackwell CUDA Kernels & Zig 0.17.0 `-O ReleaseFast` Fix:**
   - Cleared `30` local-memory spills in `flashnext_attn.cu` (`0/33.55M` RoPE bit mismatches, `0/0/0 B` spills across `sm_80..sm_121a`, `+4.0%` `PF32k`).
   - Cleared `fn_gdn_fused*` spills under `--fmad=false` (`0/0/0 B` across 7 SMs) + hardware-aware `SPLIT_V = (sms >= 96 ? 8 : 1)` (`-38.5%` `fn_gdn_rows` on `188`-SM `sm_120`) + `PLE_GPU=AUTO-ON` (`19.07 GiB` GPU FP8 PLE gather, safely `AUTO-OFF` at `1M x C4`) + `5.09x` faster `fn_qsa_scores_4x4`.
   - Caught & fixed a Zig 0.17.0 `-O ReleaseFast` miscompile on nested `@max/@min` clamps (`rows * 8 == 0` at `512` tokens) via `noinline clampRows` + `std.math.clamp` (`compute-sanitizer --tool memcheck`: `0 errors`).
4. **`<= 24 GiB` Anti-Drift `EXL3-3090-v1` (`2.633 bpw`, `98.15%` Top-1, `KL = 0.0151`):**
   - Sensitivity-calibrated `40L x 256E` EXL3 conversion (`shared_gu_in=true`, `mcg`, `10.04 GiB` MoE disk, `30.2 min` convert on 1x PRO 6000) protecting Tier-0 controls (`hc_*`, `in_proj_a/b`, `ple_conv1d`, `indexer`, routers — proven `480x` 2-bit KLD firewall in [`results/frontier_batch2_survivors.md`](results/frontier_batch2_survivors.md)) and exact `F32` GDN recurrent state.
   - Fixed live TensorFold EXL3 divergence (`exl3_mxfp8.cu` missing `__syncthreads()` race + `quant_pack.zig` `encodeFp8E4M3` clamp bug), lifting live TensorFold `eval-108` from `88.03% -> 98.15%` Top-1 (`0` exact-restart mismatches `Plain == DFlash2`).

---

## Repository Layout

- `patches/fn_r1/`, `patches/fn_r2/` — Certified `sm_120` RTX PRO 6000 `flashnext + DFlash2` pure-LF `git format-patch` series.
- `patches/m4_trackb/` — Certified `sm_121` DGX Spark `flashnext + DFlash2` pure-LF patch series (`0001..0007` + `CREDITS.md` + `README.md`).
- `patches/quant/` — `<= 24 GiB` EXL3 runtime & parity fix patches (`0001..0010`).
- `patches/m2_baseline/`, `patches/m3_r1/`, `patches/m3_r2/`, `patches/m4b_r1/`, `patches/m4b_r2/` — Archived Phase-1 bring-up receipts.
- `configs/` — Sanitized model `config.json` and `EXL3-3090-v1`/`v2` sensitivity allocation manifests.
- `results/` — Verified `A-B-B-A` receipts, `TF_KPROF` profiles, roofline ceilings, anti-drift quant reports, and Frontier survivor/kill tables.
- `docs/` — Multi-family frontier research dossiers (`docs/hourly_frontier/wave_01..08_*.md`) and public leaderboard scans.
- `scripts/` — `roofline.py`, `privacy_check.py`, benchmark harnesses, and build helpers.
- `tests/` — Reproducible offline unit & E2E verification suite (`python -m unittest discover -s tests -v`).

## Quick Verification

```bash
python scripts/roofline.py --config configs/qwen4_35b_a3b_fp8_config.json --gpu sm120-300w --moe-bpp 8.002 --attn-bpp 16 --dense-bpp 16 --head-bpp 16 --accept 1.0
python -m unittest discover -s tests -v
python scripts/privacy_check.py
```

See [`CREDITS.md`](CREDITS.md) for full open-source attributions and [`LICENSE`](LICENSE) (Apache-2.0).
