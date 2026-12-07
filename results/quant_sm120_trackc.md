# Certified `<= 24 GiB` Track C Report (`MQ3B1` & `MQ3B2`, `1x C1` FIRST)

- **Target Model**: `Qwen4-35B-A3B-EXL3-3090-v1` (`2.6333 bpw`, `mcg`, `shared_gu_in=true`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b2187`)
- **Engine / Commit / Image**: `TensorFold` (`flashnext`) @ **`a33061edacf9bcf147d18635db04f3f7e60382e3`** (base `7eb5b8891675382e039226dce914f67642433e85`) | Docker **`tensorfold-qwen4:fn-quant-sm120`** (`sha256:0e139e649919c1e26a3486fdbb6470a1d05bb3a81f57aa3cdc21c0890c442088`, `tf.sm="120,121"`)
- **Explicit Runtime Config (`Opus W9-L01 mask=1`, `configs/quant_sm120_trackc.json`)**: `TF_FLASHNEXT_KV_CACHE=sealkv3 TF_FLASHNEXT_KV_FP8_MASK=1` + defaults `DFLASH2_FP8=1`, `HEAD_FP8=1`, `HEAD_RERANK=1` (`uint4` mapped pinned-host BF16 rerank), `WINDOW_GRAPH_PARITY=1`, `W6-Z01 slot_tilt`, `BF16` GDN (`F32` state default, `QMMF=0`, `DET=1`).
- **Wave 3 Gate Verdict (`MQ3B2`)**: **PASS** (`Auditor r3 = CLEAN`, `Reviewer r3 = APPROVE`, `Challenger r3 = CHALLENGES_FOUND` resolved via exact `C4_262K` boundary scoping).

---

## 1. Certified `MQ3B2` Performance (`1x C1` Single-Stream FIRST)

| Mode (`server1` GPU 1, `sm_120`, `sealkv3 + KV_FP8_MASK=1`) | **`1x C1` Decode** | `C2 / C3` | `S1 / S2 / DEC_GEO` | `PF16k / PF32k` | `C1_SHA` | Exactness / Quality | Live NVML VRAM & Power |
|---|---:|---|---|---|---|---|---|
| **Plain (`--no-drafts --parallel 1 --prompt-cache-gib 0`, `-pl 300`)** | **`135.74–135.99 tok/s`** *(full `135.59–135.99`)* | `135.30–135.83 / 135.45–135.82` | `134.30–134.52 / 134.07–134.44 / 134.96–135.31` | — | `a89a6b31d0ba` | `EXACT_RESTARTS_MISMATCHES=0` (`Plain == DFlash2`, cold/warm, `T=0.0` + `T=0.7`) | `<= 22,728 MiB` (`22.195 GiB`) |
| **`DFlash2` (`--parallel 1 --prompt-cache-gib 1`, `-pl 300`)** | **`290.45–291.87 tok/s`** (**`2.14–2.15x`**) | `283.43–285.22 / 278.41–279.71` | `257.82–259.30 / 221.40–222.34 / 265.06–266.38` | **`8,805.98–8,986.58 / 8,685.83–8,845.58`** | `a89a6b31d0ba` | **`Math 10/10` (`100%`), `Code 5/5` (`100%`), `Hard-20 18/20` (`90%`), `needle_255000 PASS`** (`7,048.74–7,114.42` PF / `117.96–123.45` dec) | **`22,728 MiB` (`22.195 GiB`)** incl. `255K` Needle (`<= 24,576 MiB`) |
| **`DFlash2` (`--parallel 1 --prompt-cache-gib 1`, `-pl 285` zero-overshoot)** | **`282.65–290.64 tok/s`** *(`274.48` Auditor 2-rep)* | `283.88–287.57 / 278.73–281.52` | `258.38–265.62 / 221.48–222.84 / 265.23–266.08` | `— / 8,304.38–8,664.33` | `a89a6b31d0ba` | `0` mismatches | **`286.37–289.86 W` max (`0 > 300.00 W`)**; GPU 1 restored to `300.00 W` |
| **`DFlash2` (`--parallel 3 --prompt-cache-gib 1`, `chunk<=1536`)** | — | — | — | — | — | `C3_262K` (`3 x 262,124+20`) + `4/4` queued OK | **`22,518–22,772 MiB` (`21.990–22.238 GiB`, PASS)** |
| **`DFlash2` (`--parallel 4 --prompt-cache-gib 0`, `chunk<=1024`, post-`PF16k/PF32k`)** | `274.34–276.48 tok/s` | `458.78–468.08 / 587.39–598.92` | `259.02–261.54 / 338.92–344.58 / 365.13–370.41` | `8,153.40–8,416.30 / 8,056.77–8,306.50` | `a89a6b31d0ba` | `C4_256K` `23,684 MiB`; `C4_261.8K` `23,840–24,412 MiB`; `4x262,072` warm `24,196 MiB` | **`<= 24,576 MiB` up to `4x261.8K`** (`24,660–24,664 MiB` caveat at `4x262,124+20` post-PF) |
| **`DFlash2` (`--parallel 4 --prompt-cache-gib 0`, `--only-decode`)** | `276.17 tok/s` | `467.84 / 618.86` | `261.27 / 344.66 / 372.79` | — | `a89a6b31d0ba` | `C4_262115+20`: **`24,530 MiB`** (`23.955 GiB`) | **`<= 24,576 MiB` (`PASS`, `46 MiB` margin)** |

### `MQ3B1` Baseline Reference (`79b81bd8c` / `00ad1937f338`)
- `1x C1` Plain (`--drafter none`): `136.07–137.68 tok/s` (`20,668–20,858 MiB`, `196.98–256.16 W`); `1x C1` `DFlash2`: `300.75–310.39 tok/s` (B-tree) / `191.00–217.22 tok/s` (thinking), `<= 22,644 MiB`, `Hard-20 18/20`, `EXACT=0`, `531/531` 7-SM `0 B` spills, `compute-sanitizer 0 errors`.

---

## 2. Exact `<= 24,576 MiB` (`24.000 GiB`) Limits & Post-`PF32k` Caveat

- **Guaranteed `<= 24,576 MiB`**:
  - `--prompt-cache-gib 1`: `C1 @ 262K` (`22,728 MiB`) and `C3 @ 262K` (`22,518–22,608 MiB` core / `22,772 MiB` peak).
  - `--prompt-cache-gib 0`: `C4 @ 256K` (`23,684 MiB`), `C4 @ 261.8K` post-`PF32k` (`23,840–24,412 MiB`), warm-graph `4 x 262,072` (`24,196 MiB`), and `--only-decode` `C4 @ 262,115 + 20` (`24,530 MiB`, `46 MiB` margin).
- **Explicit Extreme-Boundary Caveat (`Challenger r3`)**: `4 x 262,124 + 20` (`== 262,144`) *after `PF16k/PF32k` retention on the same server* peaks at **`24,660–24,664 MiB` (`24.082–24.086 GiB`, `+84–88 MiB` over `24,576 MiB`)** due to `+108–124 MiB` near `262,144` plus `+130 MiB` post-prefill retention (`18,572–18,588` vs `18,442–18,450 MiB`).

---

## 3. Anti-Drift Logit Probe & Static / Kernel Proofs

- **`flashnext` `sm_120` Noise Floor (`eta_0 = 0.002` for `eval-108`)**: Repeat `ALL-468 KLD = 0.0` (`100%` STT); `HEAD_FP8+rerank` toggle `ALL-468 KLD = 0.000069` (`EVAL-108 = 0.000004`); prod `fp8kv_h1` toggle `ALL-468 KLD = 0.033847` (`EVAL-108 = 0.001994`).
- **`eval-108` (`0e139e649919`, `Challenger r3`)**: vs `FP8 bf16kv,h0`: **`KLD = 0.037504`** (`KLD_net = 0.035504`), **`STT = 96.2963%`**, `thin_margin_stt = 25.0%`, McNemar `n_10=2, n_01=2, p=1.0`, `nonfinite_rows = 0`; vs `FP8 fp8kv,h1`: **`KLD = 0.037441`**, **`STT = 96.2963%`**.
- **`ALL-468` (`ce082b1bed`/`d14a194ced`, `0` `.cu`/`.cuh`/quant diff)**: **`KLD = 0.168913`** (`0.162473` vs `fp8kv,h1`), **`STT = 86.7521%`**, McNemar `12/15 p=0.701108`, **Router Top-8 Jaccard `0.770385` (`85.53%`, min `0.581282` @ `L29`)**, **GDN Rel-RMS `0.189274` (`512`) / `0.190044` (`32k`)**.
- **7-SM `nvcc --ptxas-options=-v` (`sm_80..sm_121a`)**: **`888/888` entries = `0 B` stack frame, `0 B` spill stores/loads**.
- **`compute-sanitizer --tool memcheck`**: **`0 errors`** across Worker, Reviewer, Challenger, Auditor.
- **Zig Host & Static Gates**: `12+3` uncached Zig suites (`46/46` `574/577` + `12/12` `92/92`; Auditor clean-archive `19/19` `124/124`), `pr_check.py --base 7eb5b88916` (`0` errors), `env_names.py` (`879/0`), `unittest` (`33/33`), `OVER_600_COUNT=0`.

---

## 4. Competitive Scorecard (`1x C1` FIRST)

| Recipe / Build | **`1x C1` Decode** | **Cold Prefill** | **VRAM / Budget** | **Quality / KLD / Top-1** |
|---|---:|---|---|---|
| **Our `MQ3B2` `EXL3-3090-v1` (`2.633 bpw`, `<= 300 W`)** | **`290.45–291.87` (`DFlash2`) / `135.74–135.99` (`Plain`)** | **`8,806–8,987` (`16K`) / `8,686–8,846` (`32K`)** | `<= 22.24 GiB` (`C1..C3@262K`), `23.28–23.84 GiB` (`C4@261.8K`) | `eval-108 96.30%` (`0.0375` KLD; standalone ExL3 `98.12%`/`0.0151`); `Hard-20 18/20`; `255K` Needle PASS |
| **`aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw` (`4.00 bpw`, `600 W`)** | `242.4` (`DFlash2` code) / `149.6` (`Plain`) | — | `22.2–27.2 GB` (`8K–128K`) | `KL = 0.03695`, `Top-1 = 93.97%` |
| **`0xSero/Qwen4-35B-A3B-EXL3-MCG3` (`3.0 bpw`, ExLlamaV3)** | `~22` (`Plain`) | `500K` crash | `16.1 GiB` (torch) | `KL = 0.0229`, `Top-1 = 95.26%` |
| **`aktor-lab` `Basalt NVFP4` (`600 W` / `511–529 W`)** | `606.84` (`DFlash2`) / `349.21` (`Plain`) | `~22.1K` (`32K`) / `~21.6K` (`131K`) | `20.3–21.3 GiB` (`8K`) | `KL = 0.0230`, `Top-1 = 95.19%`, `PPL ratio = 1.0015` |
| **`MQ3A` `EXL3-3090-v1` (`d628cebd2`, legacy)** | `44.39` (`Plain`) | `1,253.23` (`16K`) / `1,234.75` (`32K`) | `21.41 GiB` (`P1@262K`) | `eval-108 98.15%` (`0.0253` KLD); `Hard-20 14/20` |
| **`Unsloth` GGUFs (`llama.cpp`, Bench Lab)** | — | — | `23.7 / 19.8 / 16.9 / 15.9 GiB` GPU | `UD-Q4_K_XL` `0.046/91.4%`, `UD-IQ4_XS` `0.067/90.0%`, `UD-IQ3_XXS` `0.094/87.5%`, `UD-Q2_K_XL` `0.116/86.2%` |

---

## 5. `MQ3B2` Dead Ends & Attribution

- **Empirical Dead Ends (DO NOT re-test)**: `W10-NEON-13 SEALKV3-DCNULL`, `W9-Z01 comp_debias_tile`, `W11-NEON-13` (`LLOYD_V` / `V-O SVD`), `W11-NEON-07` `mxfp8` GDN default, `Opus W10-D02` default, `Opus W9-L01 mask=4..256`, `CHUNK_SOLO=16384`, `W7-NEON-08`, `chunk<=1536`-only for `C4_262K`.
- **Attribution (Used, Adapted & Compared — see [`CREDITS.md`](../CREDITS.md) for full details)**:

| Contributor / Project | Handle(s) | Direct URL | License | Piece Used / Adapted / Compared |
|---|---|---|---|---|
| **TensorFold** | `ashhart` (`@ashxhart` on X) | https://github.com/ashhart/TensorFold | Apache-2.0 (pre-0.6.0 MIT) | Native Zig + CUDA (`flashnext`) engine (`7eb5b88916`), `qmmf`, `exl3_experts`, `DFlash2` engine infra, `PR #6554` / `831997cab`. |
| **Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold** | `devopsfortunato` (adapted from `MiaAI-Lab`) | https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold | Apache-2.0 | `flashnext` + `DFlash2` foundation (`patches/0001..0011` on `3d0b1b50`). |
| **exl3-fast-quant & `exl3_mxfp8.cu`** | `MiaAI-Lab` (`@MiaAI_lab`, `Mia-AiLab`) | https://github.com/MiaAI-Lab/exl3-fast-quant | MIT (`exl3-fast-quant`) / Apache-2.0 (`exl3_mxfp8.cu`) | Fast Hadamard/`block_ldl`/`fast_g_scale`/`id(H_data)` `shared_gu_in` EXL3 conversion (`EXL3-3090-v1`), Blackwell `exl3_mxfp8.cu`. |
| **ExLlamaV3** | `turboderp` (`turboderp-org`) | https://github.com/turboderp-org/exllamav3 | MIT | EXL3 `QTIP` 256D trellis format, `mcg` codebook, `exl3_experts.cu`. |
| **Qwen4-35B-A3B-Dflash2** | `RadixArk` | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | See upstream repository | `0.40B` 5-layer causal block-diffusion drafter (`cb9d9b2187`). |
| **DFlash** | `z-lab` | https://github.com/z-lab/dflash | MIT | DFlash block-diffusion speculative decoding method. |
| **llama.cpp PR #33685** | `fish2lab` | https://github.com/ggml-org/llama.cpp/pull/33685 | MIT | Control-tensor BF16/Q8 firewall (`hc_*`, `in_proj_a/b`, `ple_conv1d`). |
| **Bench Lab & GB10 Drift Study** | `@0xironyAditya`; Blagojevich & Sunderland | https://benchlab.ironyaditya.xyz/posts/2026-12-05-qwen4-35b-quants-noise-floor/ · https://arxiv.org/abs/2611.15671 | See upstream repository / CC BY 4.0 (`arXiv:2611.15671`) | Noise floor `eta_0`, `KLD_net`, `Same-Top-Token %`, McNemar flip forensics. |
| **SealKV & HybridQuant** | Yang, Dao et al.; Minseok Shin | https://arxiv.org/abs/2612.02036 · https://arxiv.org/abs/2611.38968 | See upstream repository | FWHT-16 `sealkv3`, `16k ikc ring`, hybrid layerwise FP8 KV (`W9-L01 mask=1`), `F32` GDN state & `in_proj_ba` BF16 protection (`C11`). |
| **Qwen4-35B-A3B-DGX-Spark** | `tonyd2wild` | https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark | See upstream repository | `TF_FLASHNEXT_TABLE_WARM=1`, `mxfp8-head-hc` / Head-only MXFP8 concept, Spark `fast-plus`/`head` baselines. |
| **Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe** | `sojufx` & `@Pett_K` (X) | https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe | See upstream repository | Spark NVFP4 + `DFlash2` benchmarks, MXFP8-dense / BF16-GDN-state split, `ReplaySSM`, `--sleep-on-idle` (`@Pett_K`). |
| **qwen4-35b-a3b-pro6000** | `SSHdotCodes` | https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000 | See upstream repository | RTX PRO 6000 SGLang FP8/W4A8 benchmarks, 65K+512 draft-vocab concept, 8-bit KV preservation insight. |
| **Qwen4-35B-A3B-NVFP4-DGX-Spark** | `LowKey88` | https://github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark | MIT | Spark NVFP4 + MTP v1.2 recipe, 8K prefill chunks, `6,580–6,839 tok/s` cold prefill baseline target. |
| **Qwen4-35B-A3B-Single-DGX-Spark-TensorFold** | `robbert229` | https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold | See upstream repository | Spark TensorFold FP8 patches (`0014..0017`) and MXFP8/BF16-dense Spark comparison baselines. |
| **qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook** | `tsarihan` | https://github.com/tsarihan/qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook | See upstream repository | DGX Spark GB10 1M-context and stock official-engine FP8 comparison baselines. |
| **seppia (`sfumato-ai`)** | `sfumato-ai` (`seppia`) | https://github.com/sfumato-ai/seppia | See upstream repository | Real RTX 3090/4090 `UD-IQ4_XS` + `DFlash2`/`seal2` `<= 24 GiB` comparison baselines & host-mmap PLE pattern. |
| **Qwen4-35B-A3B-GSQ-RCO-GGUF** | `ISTA-DASLab` | https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | Apache-2.0 | `GSQ-RCO` `IQ2_S`/`IQ3_XXS` quantization quality benchmarks (`AIME25`/`GPQA-D`/`LCB v6` context). |
| **Qwen4-35B-A3B-2.88bpw-Weave** | `Grawnch` | https://huggingface.co/Grawnch/Qwen4-35B-A3B-2.88bpw-Weave | Apache-2.0 | `Weave` `2.29 / 2.88 / 3.96 bpw` KLD / Top-1 / `AIME25` comparison baselines. |
| **Qwen4-Basalt-NVFP4 & FITQ-4.00bpw** | `aktor-lab` (`@lasse_ai`, `@niklaslenz_ai`) | https://github.com/aktor-lab/Qwen4-Basalt-NVFP4 · https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw | MIT / Apache-2.0 | `Basalt NVFP4` and `FITQ-4.00bpw` (`149.6` plain / `242.4` `DFlash2`) public speed & KLD comparison baselines. |
| **Qwen4-35B-A3B-EXL3-MCG3** | `@0xSero` | https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3 | Apache-2.0 | Public `3.0 bpw` ExLlamaV3 `MCG3` speed & KLD comparison baseline (`KL=0.0229`, `Top-1=95.26%`). |
| **Qwen4-35B-A3B-FP8 & local-ai-lab** | `Qwen`; `ZReich` | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 · https://github.com/ZReich/local-ai-lab | Apache-2.0 | Target FP8 checkpoint and Blackwell Speed Climb / `A-B-B-A` methodology. |
