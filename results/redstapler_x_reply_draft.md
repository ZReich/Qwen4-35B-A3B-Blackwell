# Draft X Reply to `@redStapler_twit` (`1x` Single-Stream FIRST)

> **Status:** Final M5 Release — populated strictly from frozen `M4C` (`86f911d076de`), `M5 Tier-5` (`d92575efe896`), Apples-to-Apples M5 Parity (`--prompt-cache-gib 0`), Bench-Lab Anti-Drift (`468` prompts), and `SKILL.md §7` `805`-item Graduation receipts.
> **Attachments:** `results/charts/chart_01_benchlab_anti_drift.png`, `results/charts/chart_04_graduation_benchmarks.png`, `results/charts/chart_02_speed_climb_1x.png`, `results/charts/chart_03_public_parity.png`

---

## Draft Post (Thread / Long-Form X Reply)

@redStapler_twit Loved your breakdown of Qwen4-35B-A3B — your two "The Bad" points (2–4 bit quant sensitivity + ~1,000 tok/s prefill from N-gram reads) were the exact two problems we set out to engineer around on Blackwell (`sm_120` PRO 6000 Max-Q `<=300 W` and `sm_121` DGX Spark GB10) using `@ashxhart`'s TensorFold (`flashnext`).

Here is what we measured (`1x` single-stream `c=1` first, `--prompt-cache-gib 0`, pinned seeds, `0 B` CUDA spills, `memcheck 0` errors):

**1) Diagnosing & hardening the 2.6-bit quant cliff (`<= 24 GiB` `EXL3-3090-v1`, `2.633 bpw`):**
- Naive 2–4 bit Qwen4 quants collapse because Hyper-Connections (`hc_*`, discovered by `fish2lab` in `llama.cpp#33685`), GDN recurrent states (`HybridQuant` `arXiv:2611.38968`), and Layer-0 QSA KV (`SealKV` `arXiv:2612.02036`) amplify drift.
- Using `turboderp/exllamav3` + `@MiaAI_lab`'s `exl3-fast-quant` (`shared_gu_in`) with our control-tensor firewall + `F32` GDN state + `sealkv3` (`KV_FP8_MASK=1` L0 protection):
  - **Bench-Lab Anti-Drift (`sm_120` TensorFold, `eta_0 = 0.0338`):** `eval-108` **`96.30%` Same-Top-Token** (`KLD_net 0.0036`, McNemar `n10=2 / n01=2, p=1.000`). Across **`468` paired prompts** (motivated by `@0xironyAditya` & `@plotarmordev` / `arXiv:2611.15671`), `87.39%` STT and **zero statistically significant McNemar harm (`n10=15 / n01=12, p=0.701`)** — whereas unprotected Q4 KV triggers significant harm (`n10=17 / n01=5, p=0.017*`).
  - **Footprint & `1x` Speed (`sm_120 <= 300 W`):** Fits `C1..C3 @ 262K` in `<= 22.24 GiB` (`255K` Needle PASS at **`21.28 GiB`**) and `C4 @ 261.8K` in `<= 23.84 GiB` at **`316.50 tok/s` `1x` `8K` code** (`295.08` `climb@1024`, `120.14` Plain `8K`; `1x` Agentic JSON `722.4 tok/s`).
  - **Honest `805`-Item Graduation Gate (`SKILL.md §7`):** Official FP8 hits **`626/805 (77.76%)`** (`AIME24 25/30`, `AIME25 27/30`, `GPQA-D 160/198`, `LCB-60 32/60`, `HE+ 151/164`, `BFCL 89/120`, `JSON 40/40`, `Diff 39/40`, `256k 8/8`). At `2.633 bpw`, `EXL3-3090-v1` hits **`596/805 (74.04%)`** — matching/beating FP8 on `AIME24` (`25/30`), `JSON` (`40/40`), `256k` (`8/8`), and **`BFCL-120` (`91/120`)**, while honestly failing our strict `QUALITY_FAIL` bar on 40-layer router Jaccard (`0.767 < 0.80`), 32k GDN RMS (`0.190 > 0.15`), and `diff-40` (`29/40`).

**2) Fixing Prefill & `1x` Interactivity (`86f911d076de` + `d92575ef`, `V65K` `AUTO-ON`, `--prompt-cache-gib 0`):**
- **RTX PRO 6000 (`sm_120`, strictly `<= 300.00 W`):**
  - **`1x` Single-Stream Decode:** **`337.22 tok/s`** (`climb@1024`, `305.73` `@256`; **8K `DFlash2` code `316.72`** / struct `249.56` / prose `174.79`; **8K Plain `120.1–120.3`**; **128K `DFlash2` code `292.55`**; `1x` Agentic JSON **`704.2–722.2 tok/s`** via `JSON-DUAL-SAM16` + `DIFF-MIRROR`).
  - **Cold Prefill (`8K / 16K / 32K / 131K`):** **`12,748 / 12,667 / 12,620 / 11,671 tok/s`** (`13,437` `M4C 16K`, **`>12x–13x`** faster than ~1,000 tok/s!) + **`3/3` Needles to `982K (~1M)` PASS** (`72.67 GiB`, `PLE_GPU AUTO-ON`).
- **DGX Spark GB10 (`sm_121`, `273 GB/s`):**
  - **`1x` Single-Stream Decode:** **`103.66 tok/s`** (`climb@1024`; **8K `DFlash2` code `104.47`** / struct `115.70` / **128K code `110.66`**; `EXL3-3090-v1` + `V65K` `AUTO-ON` + `TABLE_WARM=1`, incl. `18.03 GiB` `<=24 GiB` parity mode `88.72`) | **`79.44 tok/s`** (Official FP8 `climb@1024`; `8K` code `71.92`, `128K` code `80.82`, `Hard-20 19/20`, `0` flips).
  - **Cold Prefill & `1M` Context:** **`4,517–4,535 tok/s` (`16K/32K` FP8)** / **`3,661–4,402 tok/s` (`EXL3`)**, **`3/3` Needles to `982K` (`~1M`) PASS** on both FP8 (`18.62` dec) and EXL3 (`21.75` dec).

Huge credit to `@Alibaba_Qwen`, `@ashxhart` (`ashhart/TensorFold`), `@MiaAI_lab` (`exl3-fast-quant`), `devopsfortunato`, `RadixArk` + `z-lab` (`DFlash2`), `turboderp` (`ExLlamaV3`), `@SSHdotCodes` (`SSHdotCodes`, `V65K` `65K+512` draft-vocab concept), `@tonyd2wild` (`tonyd2wild`, `TABLE_WARM=1`), `@sojufx` + `@Pett_K`, `@LowKey88`, `robbert229`, `tsarihan`, `sfumato-ai/seppia`, `Grawnch`, `ISTA-DASLab`, `aktor-lab` (`@lasse_ai`, `@niklaslenz_ai`), and `@0xSero`!

Pure-LF patches, full JSON receipts, & Bench-Lab/Graduation/Speed/Parity charts attached (`chart_01..04`).
