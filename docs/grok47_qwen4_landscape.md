I'll search public sources for verified `Qwen4-35B-A3B` numbers and only keep figures that have a URL, author, date, and hardware. No invented benchmarks.The model landed on 2026-12-03. Next I’ll pull official cards, quant READMEs, and the repos that actually publish tok/s.Official cards are up, and Basalt already published Blackwell receipts. I’m pulling those receipts plus the vLLM, SGLang, Unsloth, and llama.cpp write-ups so the scorecard stays sourced.The landscape is already sourced from this session. I am re-checking the headline receipts before writing the scorecard so the targets stay tied to the pages, not the summary.The workstation and Spark Basalt receipts match the earlier extract. I am pulling the FP8 Spark recipe and the Unsloth accuracy table next, because those set the other two targets.# Qwen4-35B-A3B Public Landscape & Targets to Beat (Grok 4.7 xhigh)

Research window: 2026-12-05. The public model is about two days old (`Qwen/Qwen4-35B-A3B` card created 2026-12-03). Every number below is copied from a page that was opened. Nothing here is estimated, scaled, or converted from another model.

**Re-opened after the context reset, and quoted from that fresh read:** Basalt RTX PRO 6000 receipt, Basalt GB10 receipt, drowzeys TensorFold NVFP4 Spark README, devopsfortunato TensorFold FP8 Spark README, aakaash9 TFQ Spark README, Unsloth Qwen4 doc (through the cut noted below), ik_llama.cpp PR #3103.

**Read earlier in the same research session, not re-opened after the reset:** SGLang cookbook, vLLM hardware recipes, RadixArk NVFP4 card, HF blog, Strata cookbook, LocalMaxxing 4× Max-Q page, Basalt README quality paragraph and older README speed lines, llama.cpp PRs #33816 and #33800, ik_llama.cpp PR #3083. Those cells are marked **earlier-session**. Re-open the URL before you lock a lab gate on one of them.

Do not rank Basalt vs SGLang vs TensorFold vs llama.cpp vs ik_llama.cpp vs vLLM. The harnesses do not measure the same thing. The lab's 300 W Max-Q and 273 GB/s are lab specs. A public author is credited for 273 GB/s only where that author wrote it. No public TP=1 decode number was found for a single 300 W RTX PRO 6000 Max-Q.

## Coverage and gaps

| Surface | Result |
|---|---|
| Hugging Face cards and GitHub receipts | Opened. Primary scorecard sources are linked in the tables. |
| Unsloth doc | `https://unsloth.ai/docs/models/qwen4.md` (last updated 2026-12-04). Fetch returned 30,720 of 37,182 bytes. BFCL table is cut mid-row at `UD-Q2_K_XL`. Rows below that cut are **not in this report**. |
| Official quality chart | `https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png` is an image. It was not OCR'd. The base card still says benchmarks are being finalized: `https://huggingface.co/Qwen/Qwen4-35B-A3B`. |
| `qwen.ai` blog | `https://qwen.ai/blog?id=qwen4-35b-a3b` returned only the word "Qwen". Body **inaccessible**. |
| Reddit `r/LocalLLaMA` | `search.json` was blocked by network security. **Inaccessible.** Absence of Reddit rows means the search failed, not that no posts exist. |
| X | No X search tool in this session. The only X URL encountered is a credit link, `https://x.com/MiaAI_lab`, and that profile was **not opened**. |
| TensorFold on RTX PRO 6000 | GitHub search `Qwen4-35B TensorFold PRO 6000` returned **0** repositories. |
| EXL3 numeric KLD / PPL / tok/s | `https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3` (created 2026-12-04, ExLlamaV3 v1.7.0) publishes KLD/PPL as chart images. Numbers were **not extracted**. No public tok/s was retrieved. |
| mradermacher, AWQ | Not found in the searches that completed. That is "not found," not "nobody has one." |
| Community cards listed and **not opened** | `bartowski/Qwen4-35B-A3B-GGUF`, AtomicChat, orcarouter, OpenUncensored, `strata-engine/Qwen4-35B-A3B-Strata`, OBLITERATUS, mlx-community `oQ4e-mtp` / `oQ6e-mtp` / `oQ8e-mtp` / `Qwen4-35B-A3B-6bit`, `neroued/Qwen4-35B-A3B-NInfer`, `huawei-csl/Qwen4-35B-A3B-MACaQ-R-3bit-GGUF`, `local-inference-lab/Qwen4-35B-A3B-NVFP4`, `davetha` Radiance IQ4R-V4, `mattyatea` UD-IQ4_XS JA NoZhLeak, `mudler` APEX, `Eco-Tech/Qwen4-35B-A3B-w4a8`, `ggml-org/Qwen4-35B-A3B-GGUF-old`. The NoZhLeak name is not evidence of a measured CJK drift magnitude. |
| GitHub READMEs found and **not opened** | `drowzeys/keys-Mac-m5u-Tensorfold-Metal-MLX-Qwen4-35B-oQ4e`, `hhackbarth/TF-Qwen4-35B-NVFP4-DFlash2-RTX-Spark` (Windows on Arm RTX Spark, a different machine from DGX Spark GB10), `irr/qwen4-a35b-a3b`, `sif-king/qwen4-35b-a3b-deployment`, `UTurtle/m6-benchmark-splash-llm`, `llama.cpp` PR #33626 body. |

Official text-spec, from the card mirrored on `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF`: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP, hidden 2048, vocab 248320 padded, 10,000,000 bigrams/trigrams at layer 2, 40 layers as 10 × (3 × GDN→MoE → 1 × QSA→MoE), 256 experts, 8 routed + 1 shared, expert intermediate 512, native context 1,048,576. The HF blog (`https://huggingface.co/blog/qwen4`, 2026-12-04, earlier-session) uses different wording: about 3.8B active and about 20.5B PLE. Keep those as the blog's words. Unsloth's only explicit official-adjacent quality figures in text are **61.8 DeepSWE v1.1** and **21.2 Terminal-Bench 4.1**.

---

## 1. Master Competitive Scorecard

### 1.1 RTX PRO 6000 (`sm_120a`, 96 GB, 600 W workstation)

These rows are the **600 W workstation edition**, 188 SMs, stock clocks. They are not a 300 W Max-Q TP=1 result. No TP=1 tok/s for the 300 W Max-Q was retrieved. vLLM's FP8 recipe for this GPU publishes a serve command and **no tok/s**: `https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=rtx_pro_6000&variant=default` (FP8, TP=1, `--kv-cache-dtype nvfp4`, indexer fp8, MTP 3, `--disable-flashinfer-autotune`).

**Basalt NVFP4, engine `6278d542`, receipt dated 2026-12-05.** Authors Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

`https://github.com/Maxrio9/Qwen4-Basalt-NVFP4/blob/main/receipts/rtxpro6000-rc2-unified-stack-6278d542-20261205/RESULTS.md`

Provenance printed on the receipt: measured on `6278d542` with legacy pack `4c3f4dbf3b` plus an external RadixArk DFlash2 drafter and profile `ac2ea854`. **Not re-measured** on the pinned setup (bundled pack `85d2c8607e` + engine `d3ddafb4` + profile `2a49b086`). Decode only. Prefill is excluded. 8K int8 KV, 10,240/10,240 experts resident, 0 spills. Cold ABBA. tok/s below are **aggregate** steady decode, RC2 means.

| Mode | c | tok/s | Peak VRAM | Active / peak power | SM clock | Notes |
|---|---:|---:|---:|---|---:|---|
| Plain `--spec 0` | 1 | **349.21** | 20,372 MiB | 506 / 516 W | 2,820 MHz | 400 tok. ms/step 3.016 → 2.864. CI95 +5.35% [+5.07, +5.68] vs RC1 331.47 |
| DFlash2 `--spec 8` | 1 | **606.84** | 21,342 MiB | 511 / 529 W | 2,801 MHz | Wire +2.46% vs 592.27. Verify-window +4.64% CI [+3.16, +5.58], 5.320 → 5.084 ms/win. Clean RC2 draft length 2.920 (2,391/5,470). Baseline draft length was inflated by a `ple_prev` leak |
| DFlash2 | 4 | **1,054.96** | 21,998 MiB | 525 / 553 W | 2,658 MHz | +3.91% vs 1,015.23 |
| Plain | 8 | **1,281.74** | 21,772 MiB | 537 / 564 W | 2,632 MHz | +5.73% vs 1,212.32 |
| DFlash2 | 8 | **1,300.05** | 22,766 MiB | 535 / 558 W | 2,642 MHz | +5.10% vs 1,236.97 |
| Plain | 16 | **1,716.22** | 23,228 MiB | 547 / 566 W | 2,617 MHz | +7.11% vs 1,602.30 |
| DFlash2 | 16 | **1,733.89** | 24,422 MiB | 542 / 573 W | 2,610 MHz | +7.03% vs 1,619.99. This cell is over 24 GiB |
| Plain | 32 | **2,111.45** | 26,098 MiB | 548 / 576 W | 2,606 MHz | +9.59% vs 1,926.67 |
| DFlash2 | 32 | **2,130.23** | 27,750 MiB | 543 / 584 W | 2,610 MHz | +8.67% vs 1,960.26 |
| Plain | 64 | **2,361.02** | 31,824 MiB | 548 / 588 W | 2,595 MHz | +10.19% vs 2,142.62 |
| DFlash2 | 64 | **2,392.28** | 34,406 MiB | 543 / 594 W | 2,598 MHz | +10.06% vs 2,173.53. Narrative line in the same file also says peak 599.7 → 593.0 W. Quote the cell you use |

Exactness in that receipt: 35,872/35,872 greedy token IDs vs RC1 `4e74c440`. Slot-0 bug on the baseline was 1/128. RC2 is 128/128. Fresh vs post-probe DFlash2 is 800/800, draft accept 474/1,242 = 38.16%. At c≥8 in the parity sweep the drafter proposed 0 drafts (busy).

VRAM at or under 24 GiB on this 96 GB card, same receipt: plain c=1 (20,372 MiB), DF2 c=1 (21,342 MiB), DF2 c=4 (21,998 MiB), plain c=8 (21,772 MiB), DF2 c=8 (22,766 MiB), plain c=16 (23,228 MiB). DF2 c=16 crosses 24 GiB at 24,422 MiB. This is resident VRAM during an 8K int8 run with all 10,240 experts on GPU. It is not a measurement on a 24 GB board.

**Earlier-session, different engine, prefill.** Basalt README lines for RC1 / engine `6fea4593`, not this RC2 receipt: prefill about 22.1K tok/s at 32K and about 21.6K tok/s at 131K, int8 QSA, TTFT 1.48 s / 6.06 s. README also lists older decode aggregates (493.03 at c=1 through 2,114.45 at c=64). Treat those as a different measurement. The README tail after the GB10 paragraph was not fully read.

**SGLang NVFP4 on RTX PRO 6000. Earlier-session.** Cookbook: `https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B` (PR #55182). Marlin is the default kernel on SM12x.

| Harness | Decode | Memory | Notes |
|---|---:|---|---|
| DFlash2 ShareGPT, temp 0.6, c=1 | 320.3 tok/s | — | c=8: 1,167.8. c=32: 1,757.2 |
| 8K in / 1K out, c=1, Triton attention/GDN, NEXTN 3/1/4, 10 prompts after warmup, PLE on GPU | e2e 204.17. Median decode **400.91**. Accept 3.49 | Peak 46.89 GiB. Median TTFT 2.096 s | Authors say synthetic prompts are often repetitive |
| Same, PLE in host RAM | e2e 199.75. Median decode **381.53**. Accept 3.37 | Peak GPU 27.86 GiB. TTFT 2.094 s | |
| Paged-experts experimental, 30/256 experts resident, run **on a PRO 6000** | Median decode **101.62** | Peak GPU 11.86 GiB. Host RSS 43.53 GiB | One NEXTN step 1/1/2. BF16 QSA indexer. Triton GDN. Validation on a physical 16 GB GPU was still **pending** |

Cookbook kernel note from that same read: Marlin won single-request and DFlash2 decode. CUTLASS was better on long-prompt TTFT (about 9–10% at 8K) or high-concurrency NEXTN at c=32.

**4× RTX PRO 6000 Blackwell Max-Q, TP=4, BF16, vLLM. Earlier-session. This is not TP=1 and not 300 W single-card.**

`https://www.localmaxxing.com/en/inference-benchmarks/cmx8lerjx011emf01vuqxqwxe`

Hardware as published: 4× RTX PRO 6000 Blackwell Max-Q Workstation Edition (384 GB), Threadripper PRO 9975WX, 512 GB RAM, Ubuntu 26.04.1. Model revision `c06f0c19`, BF16, vLLM `0.1.dev26393+gf247de72b`, image `vllm/vllm-openai:qwen4`, tool `llm-inference-bench` v0.9.2. Launch: TP=4, gpu-memory-utilization 0.85, KV nvfp4, indexer fp8, MTP 3, prefix caching, `--disable-flashinfer-autotune`.

| Cell | Aggregate tok/s | Per request | TTFT | Inter-token |
|---|---:|---:|---:|---:|
| Prefill during decode warmup, 8K | 26.4K | — | 310 ms | — |
| Prefill, 16K | 25K | — | 655 ms | — |
| Decode 30 s, context 0, 16 req | 1,989.5 | 125.5 | 105 ms | 8.0 ms |
| Context 0, 32 req | 2,833.3 | 89.1 | 145 ms | 11.2 ms |
| Context 0, 64 req | 3,864.5 | 61.4 | 265 ms | 16.3 ms |
| Context 0, 128 req | **4,757.1** | 37.7 | 412 ms | 26.5 ms |
| Context 16K, 16 req | 1,992.7 | 125.6 | 121 ms | — |
| Context 16K, 32 req | discarded | — | — | Model **looped** (repeated). Cell thrown out by the publisher |
| Context 16K, 64 req | 3,729.7 | 59.7 | 233 ms | — |
| Context 16K, 128 req | 4,554.5 | 36.2 | 403 ms | — |

DuckDuckGo hits for millstoneai, vaditaslim "217 tok/s", llmspeed, gpubattle "300.1 on 5090", and whitepapers aetherix "117.9 FP8" were **Qwen3.5 / Qwen3.6 pages**. They are not Qwen4 numbers and are not in the scorecard.

`https://kernelbench.com/runs/rtxpro6000/20261203_234859_grok_qwen_qwen4-35b-a3b_02_kimi_linear_decode` is an agent writing a Triton kernel (5.81×). It is not a serving tok/s.

### 1.2 DGX Spark GB10 (`sm_121` / `sm_121a`, 121–128 GiB unified)

vLLM's GB10 recipe has **no tok/s**: `https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=dgx_spark_gb10&variant=default`. It specifies FP8 weights, `--kv-cache-dtype fp8` because **NVFP4 KV is not supported on SM121**, and `--gpu-memory-utilization 0.75`. Known issue on that page: first start can exceed the 600 s ready timeout. They tell you to set `VLLM_ENGINE_READY_TIMEOUT_S=1800`.

#### Basalt NVFP4, engine `cea5baa9` vs RC2 `6278d542`, 2026-12-05

`https://github.com/Maxrio9/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-n1-cea5baa9-df2-exact-auto-tier3-20261205/RESULTS.md`

121 GiB unified, `sm_121a`, Basalt v0.6.2, nvcc 13.0.88, GCC 13.3.0. Stock clocks, median busy SM 2,184 MHz (DF2) / 2,190 MHz (plain). **Prefill was not benchmarked. No watts in this receipt.** ABBA used an unidentified 45,361,087,898-byte pack with **no** dflash2 section, plus external RadixArk and profile `ac2ea854`. **Not re-measured** on the pinned GB10 setup (legacy `4c3f4dbf3b` + `cea5baa9` + profile `2a49b086`). Flags include `--kv int8 --ple-io mapped --max-context 8848 --expert-cache 10240`. Peak RSS about 47.9 GiB DF2 and 46.4 GiB plain. Min MemAvailable ≥ 67.8 GiB.

Per-stream tok/s are the gating metric. Means are A = RC2, B = `cea5baa9`.

| Cell | Per-stream A → B | E2E A → B |
|---|---|---|
| DF2 8K c=1 | 101.92 → **106.64** (+4.62%) | 67.31 → 69.14 |
| DF2 8K c=4 | 47.67 → 48.87 | 97.31 → 98.03 |
| DF2 8K c=8 | 30.59 → 31.24 | 109.49 → 110.32 |
| Plain 8K c=1 | 70.29 → **70.82** | +0.65% |

B-side DF2 8K c=1 per workload, as printed in the receipt note: prose **109.56**, code **106.19**, conv **108.28**, structured **102.53**. Structured DF2 8K c=1 regressed 107.97 → 102.53 (−5.04%) because draft length fell 2.67 → 2.50 while ms/win got 1.9% better. Code short c=4 was flagged −3.83% per stream (draft length 2.29 → 2.15). At c=8 the DF2 drafter drafted 0/0 (busy). Auto-DF2 at c=1 drafted 435/1,505, identical to explicit DF2. Candidate exactness vs its own spec0: 6,528/6,528. Vs RC2: 4,500/8,704 **by design** (reduction order changed). `cea5baa9` is batch-invariant. RC2 is not.

An earlier README figure for engine `40b560297b` (about 100.77 solo, 90.75 at 128K, ≤44 W) was already marked superseded and is **not** this receipt. Do not use ≤44 W as the power of `cea5baa9`.

#### TensorFold NVFP4 + DFlash2, drowzeys, measured 2026-12-05

`https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark`

One DGX Spark, driver 580.173, CUDA 13.0, context 65,536, prompt cache off, thinking on, 600 generated tokens, two passes, tok/s **after the first token**. Upstream TensorFold `c05d9ff3` plus 9 patches. v1.2 binary for the DFlash2 column. Drafts-off column is the v1.1 binary, 2026-12-04. Checkpoint is `RadixArk/Qwen4-35B-A3B-NVFP4` plus `RadixArk/Qwen4-35B-A3B-Dflash2`. Sampled = temp 1.0, top_p 0.95, top_k 20.

| Request | DFlash2 tok/s | Drafts off tok/s |
|---|---:|---:|
| Rust, greedy | **92.9–94.3** | 31.3–33.7 |
| Rust, sampled | **70.0–79.8** | 32.2–32.8 |
| 300-word essay, greedy | **68.1–70.0** | 33.7–33.8 |
| 300-word essay, sampled | **66.4–72.8** | 33.5–33.6 |

| Prefill | tok/s | TTFT |
|---|---:|---|
| Cold, 2,324 tokens | 4,432–4,530 | 0.52–0.53 s |
| Cold, 15,274 tokens | 4,531–4,533 | 3.38 s |

GPU hold after load 30.3 GiB, after the bench 32.2 GiB. MemAvailable 104 GB → 72–74 GB at load. `serve.sh` refuses under 60 GB free. `TF_FLASHNEXT_CHUNK_SOLO=16384` vs 3072: about +2% prefill at 15k and about +5 GiB (25.2 → 30.3 GiB). DFlash2 tokens/round on the Rust prompt: 2.6–3.0 sampled, 3.4–3.5 greedy. Maths-style prompts reached 5.0. Historical MTP-head mode (removed from the scripts, still in repo history): 56–75 tok/s vs 31–34 with no drafts vs 63–95 with DFlash2. Activations are BF16, so replies are not bit-comparable to SGLang. Grammar is absent from the release binary: structured output and `tool_choice: "required"` return HTTP 400. The author cites GB10 bandwidth as roughly **273 GB/s** and estimates a 3,072-row pass moves about 71 GB, of which about 0.26 s of a 0.69 s pass is expert per-slot outputs. That 273 GB/s is their estimate, not a measured bandwidth result.

Attention-input tap vs stream-mean, greedy code: **3.26 vs 2.58** tokens/round. Teacher-forced against `mlx-lm` 6-bit: top token 677/720 = **94.0%**.

#### TensorFold FP8 + DFlash2, devopsfortunato, 2026-12-05

`https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold`

Adapted from Mia's AI Lab (`https://x.com/MiaAI_lab`, profile not opened). TensorFold commit `3d0b1b50`, patches 0001–0011, binary sha256 prefix `0d0e8ed5b7f7`. One Spark, 121.6 GiB unified, `CONTEXT=1048576`, `PARALLEL=4`, KV fp8, DFlash2, 8 GiB prompt cache, 8 GiB reserve.

Footprint the engine reported: model **37.72 GiB** (disk ~56.07 GiB / 60.2 GB, FP8 PLE via `pread`), 4 streams × 13.64 GiB = 54.56 GiB, component estimate 100.28 GiB. Load 63.7 s.

These three decode tables are different scripts. They are not one number.

| Script | What it measures | Result |
|---|---|---|
| Mirrored A/B vs `baseline-pre-r1` `34526d89`, fixed 8 GiB prompt cache | Distinct concurrent aggregate, `completion_tokens / wall_s` | C=4: 45.03 → **112.06** (+148.85%). C=2: 46.08 → **71.69** |
| Same A/B, solo whole-request | `completion_tokens / wall_s` | prose 43.60 → **46.17**. code 50.28 → **52.48**. math 70.52 → **71.74**. `default_think_on` (T=0, 256 tok) 53.06 → **54.70**. seeded (seed 42, T=0.6, 256 tok) 39.14 → **40.73** |
| Same A/B, `cold_16k_decode` | `completion_tokens / (wall_s − prefill_s)` | 81.35 → **87.25** |
| `bench_streams.py` wall-clock | prose 1/2/4 streams | **46.9 / 89.6 / 166.8** total |
| `bench_streams.py` wall-clock | code 1/2/4 streams | **48.4 / 91.3 / 169.7** total |
| `concurrency_audit.py` | aggregate C=1/2/4 | **41.82 / 71.80 / 112.60**. TTFT p99 0.201 s |

Cold prefill, `bench_streams.py`: 3,963 / 7,889 / 15,763 / 31,459 / 62,852 tokens → **4,490 / 4,581 / 4,541 / 4,485 / 4,387 tok/s**. The A/B cold-16K cell (12,759 tok, 15 cached) was 4,484.6 → 4,496.1.

Needle at 60% depth, found `warm-library-4557` in all three: 200k (199,741 tok) prefill 53.61 s. 512k (511,404) 174.81 s. 900k (898,972) 409.91 s. `exact.py` PASS 6/6.

Their own benches, which they say are not official scores: tool-eval-bench v3 Hard **90/104** seed 42. sixcat-eval v0.9.0 challenge-v2 **71.7%**. chronos-bench v2.1 **63/100**. `llm_context_benchmarks` prose peak 4,283.0 pp at 8k–16k. At 256k: prose 3,489.2 pp / 43.3 tg (77.6 s). Code 256k: 3,424.2 pp / 52.9 tg. Chart `docs/benchmarks-latest.png` was **not OCR'd**.

#### TensorFold TFP5 / TFP6, aakaash9, created 2026-12-04

`https://github.com/aakaash9/qwen4-tfq-spark-recipe`

Pinned TensorFold `724fab26` plus patches. CUDA PR: `https://github.com/ashhart/TensorFold/pull/6286`. Metal PR #6287 exists. Its numbers were not fetched. No KLD. No power.

| Profile | Format | Disk | N-gram inside the file | Engine total at 1 session × 1,048,576, BF16 KV |
|---|---|---:|---|---:|
| Balanced `aakaashj/Qwen4-35B-A3B-TFQ-Balanced` | TFP5 routed **3.5 bpw** | 43.04 GB | 20.48 GB FP8 | Text 17.60 + KV/index 23.125 + recurrent 1.13 = **41.85 GiB** (49.85 with ≤8 GiB cache) |
| Ultra `aakaashj/Qwen4-35B-A3B-TFQ-Ultra` | TFP5 routed **4.5 bpw** | 47.07 GB | 20.48 GB FP8 | **45.60 GiB** (53.60 with cache) |
| Cyber-Frost Ultra | TFP6, shared experts 6-bit, base `Blackfrost-AI/Cyber-Frost-35B` | 67.36 GB | 40.96 GB BF16 | Health/chat passed. **No speed number** |

Measured on one DGX Spark, 16-row tuned vs stock: median cold prefill around 1K tokens, Balanced 53.16 → **121.90**, Ultra 52.08 → **115.56**. Median decode Balanced 19.34 → **26.26**, Ultra 18.08 → **24.73**. Separate Balanced width test, 2,875-token cold prompt: 123.1 tok/s at 16 rows → **143.8** at 64 rows. Replies matched. This is a sub-FP8 recipe. The 1M-context engine total is about 42–46 GiB, so it is **not** a ≤24 GiB operating point. Text weights alone are 17.60 GiB (Balanced). They did not publish a short-context ≤24 GiB tok/s.

#### ik_llama.cpp on GB10, PR #3103, opened 2026-12-05, joelfarthing

`https://github.com/ikawrakow/ik_llama.cpp/pull/3103`

`llama-spec-bench`, temp 0, predict 256, `-c 8192`, `-fa on`, thinking on, two runs pooled, commits `2e78551` (GB10) and `39ee8a0` (4070). Draft GGUFs from `RadixArk/Qwen4-35B-A3B-Dflash2`, repo `ji-farthing/Qwen4-35B-A3B-ik-llama-GGUF`.

**FP8 target:**

| Task | Target only | MTP n_max=1 | MTP n_max=3 | DFlash2 BF16 | DFlash2 Q8_0 | Q8 tok/round |
|---|---:|---:|---:|---:|---:|---:|
| code | 39.3 | 48.6 (+24%) | 53.6 (+37%) | 84.4 (+115%) | **92.0 (+134%)** | 6.05 |
| extract | 39.1 | 47.4 | 51.8 | 67.7 | **74.3** | 4.77 |
| story | 39.2 | 42.8 (+9%) | 39.6 | 27.0 (**−31%**) | 29.4 (**−25%**) | 1.80 |
| GSM8K first 20 | 39.0 | 47.9 | 49.1 | 82.1 | **89.8** | 5.73 |

**Plain Q4_K_M target, same box:**

| Task | Target only | MTP n_max=3 | DFlash2 Q8_0 | tok/round |
|---|---:|---:|---:|---:|
| code | 68.3 | 73.3 | **157.0 (+130%)** | 7.26 |
| extract | 68.0 | 74.8 | **122.6** | 5.64 |
| story | 68.5 | 62.9 (−8%) | 50.1 (**−27%**) | 2.18 |
| GSM8K | 68.0 | 79.9 | **124.6** | 5.62 |

Attention-input tap vs stream-mean, BF16 draft, tokens/round: code 6.05 vs 4.10, extract 4.77 vs 2.98, story 1.81 vs 1.67, GSM8K 5.71 vs 4.06. Author's prose: MTP n_max=1 beats DFlash2 on prose (+9% on GB10).

**ik_llama.cpp PR #3083, merged 2026-12-04. Earlier-session.** `https://github.com/ikawrakow/ik_llama.cpp/pull/3083`. Files in `https://huggingface.co/ji-farthing/Qwen4-35B-A3B-ik-llama-GGUF`. KLD vs a BF16 GGUF, 16×512 wiki, build `2561fe0`. The PR body was truncated after this table.

| Quant / box | KLD | Same-top | PPL | PP `-ub` 512 / 2048 | TG | MTP chat ~340 tok, T=0 |
|---|---:|---:|---:|---|---:|---|
| FP8, GB10 | **0.0309** | **92.9%** | 7.815 (BF16 PPL 7.856) | 1,762 / 2,051 | 34.0 | 36.0 no MTP / 38.9 MTP n_max=1, 66% accepted |
| IQ4_KS, GB10 | **0.0561** | **90.2%** | 7.934 | 1,893 / 2,158 | 55.0 | 58.0 / 66.7, 67% accepted |
| IQ4_KS, 4070, `-ot exps=CPU -t 8` | not reported | — | — | 601 / 742 | 40.8 | 41.9 / 47.2, 68% |

`-dple` file vs RAM on IQ4_KS: KLD 0.000001, identical temp-0 text. Unsloth UD-IQ1_S on that 4070 with experts on CPU: TG 57.1, and 63.9 with MTP (prose in the PR, separate from the table). Multi-sequence QSA is **not** supported in #3083: the cache goes wrong once it exceeds the QSA budget of 2048 if sequences interleave or start off a 4-cell boundary.

4070 + IQ4_KS + DFlash2 from PR #3103 (experts on CPU, VRAM 6.0 GB with draft / 3.5 GB without): code 41.8 target-only, MTP n_max=1 **52.1**, Q8_0 DFlash **77.0**. Story Q8_0 **26.7 (−36%)**. This is partial offload, not a 24 GB full fit.

#### Unsloth llama.cpp MTP, `UD-Q4_K_XL`, greedy, thinking off, mainline

Re-read from `https://unsloth.ai/docs/models/qwen4.md`. "RTX Spark (128 GB)" is their label.

| Device | No draft code / prose | n-max 1 code / prose | n-max 3 code / prose |
|---|---:|---:|---:|
| RTX 5090 32 GB | 174.9 / 168.6 | **224.0 (1.28×) / 205.3 (1.22×)** | 221.2 (1.27×) / 174.9 (1.04×) |
| Mac M5 Max 128 GB | 91.2 / 91.2 | 118.5 (1.30×) / 111.1 (1.22×) | 118.8 (1.30×) / 95.9 (1.05×) |
| RTX Spark 128 GB | 62.8 / 62.8 | 81.3 (1.29×) / 75.1 (1.20×) | **84.9 (1.35×)** / 65.8 (1.05×) |

They recommend draft depth 2. Acceptance about 0.89 at n-max 1, 0.68 at 2, 0.48–0.51 at 3. A100: 216–219 tok/s at depth 2 vs 195–196 at depth 1. At 8K context, 188 vs 175. HF blog, earlier-session, separately says llama.cpp MTP is +22% on M5 with Q4 and n-max 3. Cite both. Do not merge them.

MoE-cache hint in the same Unsloth doc. **The GPU is not named.** Do not attribute it to a 4090.

| VRAM | Decode with `--moe-cache-mib` | Decode without |
|---|---:|---:|
| 24 GB | **131–138** | 69–72 |
| 16 GB | 127 | 70 |
| 8 GB | 95 | 53 |

### 1.3 24 GiB, RTX 5090 32 GiB, and 16 GiB

**What Unsloth says fits.** RAM+VRAM, or unified, engram on SSD. `https://unsloth.ai/docs/models/qwen4.md`.

| Bit class | Their budget | Quant they name |
|---|---|---|
| 1-bit | 10–11 GB | — |
| 2-bit | 12–16 GB | 12 GB: `UD-IQ2_XXS` |
| 3-bit | 17–19 GB | 18 GB: `UD-IQ3_XXS`. 16 GB: `UD-Q3_K_XL` |
| 4-bit | 21–25 GB | 24 GB: **`UD-IQ4_XS`**. 32 GB and Macs: `UD-Q4_K_XL` |
| 5-bit | 26–28 GB | — |
| 6-bit | 29–31 GB | — |
| 8-bit | 41 GB | — |

"Weights with engram on disk" from their full table (re-read): `UD-IQ4_XS` is **20.5 GB** weights + **11.5 GB** IQ4_NL engram on SSD. `UD-Q4_K_XL` weights are **24.7 GB**, which is their 32 GB recommendation, not a 24 GB recommendation. No named RTX 3090 or RTX 4090 tok/s was found. The tg/pp column in that table is **one NVIDIA B200**, llama-bench `-fa on`, engram on CPU, 5 repeats. It is not a 3090 speed.

**RTX 5090 32 GB, Basalt NVFP4. Earlier-session.** Stock 450 W. Official cold community-1, bundled pack `85d2c8607e`, engine `d3ddafb4`, auto DF2, vs upstream main `9de6226b27`: prose 454.2 vs 407.6 (+11.4%), conv 531.2 vs 502.1 (+5.8%), structured 1,190.9 vs 1,035.4 (+15.0%). Struct-weighted overall **877.4 vs 791.3 (+10.9%)**. 3,840/3,840 bit-exact. Built-in MTP still beat DF2 on prose (**502.8**) and cold conv (**539.3**). Warm ABBA overall 901.5 vs 789.2. All 10,240 experts resident, up to 512K claimed on 32 GB. Wave-8 engine `6bd4e414` (`df2_max_t=40,q80p_2048=1`): calibrated **589.14** c=1 decode / 344.24 E2E, 598.07 c=4, 578.61 c=8. A "521 tok/s" sample card is code-only after a short prompt. 589.1 averages code/prose/structured after 8K. Re-open the README before treating 589 vs 877 as the same cell. They are different protocols.

**SGLang on RTX 5090, 8K/1K, NVFP4, PLE in host. Earlier-session.** e2e 248.74, accept 3.30, median TTFT 1.381 s, peak 27.72 GiB, median time per output token 2.25 ms. The median-decode cell was "—". BF16 and FP8 do not fit 32 GB in that SGLang recipe. PLE offload is about 25 GiB host RAM. MTP peaks about 28.8 GiB with radix cache disabled, `max-total-tokens 16384`, `max-running-requests 4`.

**RTX PRO 4500 32 GB, Basalt `4e74c440`. Earlier-session.** 358.30 tok/s at 8k c=1 (354.73 pooled), 523.00 at 8k c=4 aggregate, 356.69 at 32k c=1, 491.33 at 32k c=4 aggregate, ≤26.6 GiB, 512/512 parity, `df2_max_t=8`. llama.cpp PR #33816 (eapache, opened 2026-12-05, earlier-session): on an RTX PRO 4500 Blackwell, Qwen4 failed the first prompt allocating a cuBLAS workspace against a 256 MiB fit target because the MTP hidden-state buffer was omitted from the fit. Buffer is 2,052 rows × 8,192 floats = 67,239,936 bytes (64.125 MiB) at logical batch 2048 and 4 slots. With the change, it fitted a 222,976-token context and generated 8 tokens from a 160-token prompt. **No tok/s.**

**RTX 5060 Ti 16 GB, Basalt. Earlier-session.** Engine `6fea4593`, pre-bundled pack, not re-measured on the pinned pack. 8K DF2, per workload code / structured / prose: c=1 **106.91 / 152.49 / 123.56**. c=4 aggregate 153.38 / 199.93 / 190.98. c=8 aggregate 175.80 / 242.54 / 238.12. `aktor-verify` 0.1.5 with the official pack + `6278d542`: code 101.5–102.5, prose 106.1–106.3. A separate 128K MTP figure of 103.12 tok/s at ≤14.4 GiB was on engine `9e738488` with a self-converted pack, not `85d2c8607e`. First token about 1.9 s up to 8,193 prompt tokens and about 3.1 s from 8,194.

**Strata, dual small GPUs, Windows. Earlier-session.** `https://github.com/an94-code/strata-qwen4-35b-a3b-cookbook`. RTX 4080 Laptop 12 GB `sm_89` + RTX 2080 Ti 22 GB `sm_75`, 32 GB RAM. Engine `strata-q4-lite` 0.1.74. Unsloth `UD-IQ4_XS`, `--layer-split 13`, 16K prompt, `--spec 2`. Author says not to rank tiers inside ±11%. Decode is a 128-token steady floor–peak.

| Context | KV | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| 32K | fp16 | 2,450–2,510 | 164.3 (161.0–167.3) |
| 131K | int8 | 2,730–2,780 | 169.9 |
| 262K | int8 | 2,730–2,770 | 171.1 |
| 409,600 | int8 | 2,720–2,750 | 187.5 (PCIe 5.3 GiB) |
| 524,288 | bimodal | — | floor 181.1, bands 181–192 / 219–232 |
| 614,400 | — | — | 171.2 (PCIe 10.6 GiB) |
| 786,432 | — | — | 172.0. 64 tok: 155.3. 8 tok: 115.6 |
| 1,048,576 | int8 | — | **112.5** single 128-tok. 8-token set 16.7–97.7. PCIe 18.9 GiB. slots 8,955 |
| 2,097,152 | — | 1,014 | 49.5, capacity-bound, author says not usable |

1M KV, single 128-tok, split 13 except q4_0 split 12: fp16 decode 80.3 / prefill 777. int8 112.5 / 1,875. fp8 109.1 / 1,700. k8v4 145.8 / 1,936 (**quality not tested**). q4_0 161.7 / 1,692. Authors called the q4_0 1M case both "not usable" and "usable but slow". Quote both. 780K needle (facts 7319/4471/8823): int8 and q4_0 got the order right. k8v4 got the order wrong on one of two runs. **Every run invented provenance.** Working set 18.6–18.8 GiB, system free 4.1–4.5 of 32 GB. Expert slot about 1.625 MiB. A 2× V100-16GB reference from the PR author: decode 101.7 t/s, 4K prefill 2,548, 16K prefill 4,083.

### 1.4 Apple, multi-GPU, datacenter

| Source | Hardware | Figure | URL |
|---|---|---|---|
| Unsloth MLX 4-bit, mlx 0.32.5, 128 gen, text only, no MTP | MacBook Pro M5 Max 128 GB | Prompt 512: prefill **2,711**, decode **75**, peak 35.0 GB. Prompt 4,096: prefill **3,977**, decode **69**, peak 36.2 GB | `https://unsloth.ai/docs/models/qwen4.md` |
| HF blog, earlier-session | 1× H200 141 GB, BF16, MTP 2 draft tokens | vLLM ~**330** tok/s single, ~90 ms TTFT, ~**2,660** at 64 concurrent. SGLang ~**260** single, ~80 ms TTFT, ~**2,180** at 64 | `https://huggingface.co/blog/qwen4` |
| HF blog, earlier-session | SageMaker H100 80 GB FP8, GCP 2× H100 BF16 TP=2, Dell XE9680 H200 | Recipes only. **No tok/s** | same |
| Unsloth llama-bench | 1× NVIDIA B200 | `UD-IQ4_XS` pp4096 **6,148**, tg128 **172.3**. `UD-Q4_K_XL` pp4096 **7,533**, tg128 **167.3**. Full column is in section 2 | Unsloth doc |
| LocalMaxxing | 4× PRO 6000 Max-Q, TP=4, BF16 | Aggregate decode up to **4,757.1** at 128 requests. See §1.1 | LocalMaxxing URL above |
| RadixArk eval | 2× GB300, SGLang TP=2 | Quality only, §2. **No tok/s** | RadixArk card |
| ik_llama PR #3099, lenny76, opened 2026-12-04, earlier-session | 2× Xeon Gold 6262, CPU only, Q4_K_M | ~7.85 and ~7.88 decode tok/s at 8,192 total context / two 4K slots. OpenMP off→on: isolated replay median 11.0195 → 15.2502. Not a GPU number | `https://github.com/ikawrakow/ik_llama.cpp/pull/3099` |
| llama.cpp PR #33800, 0cc4m, earlier-session | Vulkan vision, Q8_0 projector, 1120×1600, 1,750 image tokens | Radeon 8060S: 2,002,800 µs → 1,105,712 µs. Radeon AI PRO R9700: 506,502 → 264,117 µs | `https://github.com/ggml-org/llama.cpp/pull/33800` |
| cancho-gpu PRs #320 #321 #326, alpibrusl, merged 2026-12-05, earlier-session | M4 Max, Metal, Ollama store `qwen4:35b-a3b-nvfp4` | Store 35.9 GB. ~26 GB on device, 11.5 GB n-gram stays in the file. Front door ~36 ms/token with a gate beside it, vs Ollama 11–16 ms/token. **Not converted to tok/s here** | cancho-gpu PRs |
| jayleaton/localrouter PR #193, draft 2026-12-05, earlier-session | Mac, separate zig engine stage `9492d86334`, not TensorFold | KL 0.02130, top-1 95.78%. Code decode 141 tok/s drafter-alone vs 128 auto. TTFT 3.1 / 8.2 / 27.5 s at 3.1K / 9.5K / 31.6K. Peak 29.4 vs 32.2 GiB. TensorFold 1.1.4 in that PR is a 27B comparison (205 tok/s code), **not Qwen4** | localrouter #193 |

`yasakani-dev/yasakani#40` is Qwen3.8-27B. Excluded.

---

## 2. Published Quantization Recipes and Accuracy

### 2.1 Official and server checkpoints

| Recipe | What is quantized | What stays wider | Size | Quality that was actually published | URL |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | BF16 base | — | Card does not give a tok/s | Benchmarks "being finalized." Chart is `score.png`, not OCR'd | `https://huggingface.co/Qwen/Qwen4-35B-A3B` |
| `Qwen/Qwen4-35B-A3B-FP8` | FP8, block 128×128, dynamic activations (devopsfortunato quotes the config) | PLE is a separate host/SSD table | SGLang approximate **including PLE**: BF16 ~106 GiB, FP8 ~56 GiB, NVFP4 ~44 GiB (cookbook, earlier-session). vLLM: GPU-resident weights **39.7 GB FP8** or **72.7 GB BF16**. Host n-gram **20.5 GB FP8** or **41 GB BF16** (recipe pages, earlier-session) | No PPL/KLD on the card | FP8 card + vLLM recipes |
| RadixArk NVFP4, ModelOpt commit `56e8d564` (v0.48.0), HF 2026-12-03 | **Experts only**, NVFP4 W4A4 group 16. 30,720 expert linears. PLE `ngram_embedding` stored **FP8-E4M3** | Attention, GDN, indexer, hyper-connections, shared experts, routers, norms, embeddings, `lm_head`, vision, and all **31 MTP tensors** stay BF16 (1,258 tensors unchanged) | 113.6 GB (33 shards) → **46.9 GB** (11 shards). Calibrated on 512 zero-padded packed samples, seq 2048, `nvidia/Nemotron-Post-Training-Dataset-v3`, local Hessian, layerwise QDQ. Produced on GB300 | **2× GB300, SGLang TP=2, text only.** GSM8K 200 ex, thinking, max_tokens 16384, temp 0: NVFP4 **98.5% (197/200)** vs BF16 **99.0% (198/200)**. AIME 2025 30×2, temp 0.6, max 32768: **both 88.33% (53/60)**. Terminal-Bench 2.1, 89 tasks, mini-swe-agent 2.4.6, pass@1, max 131072, temp 1.0, top_p 0.95, top_k 20, reasoning_effort high: NVFP4 **67.42% (60/89)**. BF16 Terminal-Bench **not reported**. NEXTN accept length 2.88 on GSM8K, 2.42 on Terminal-Bench 2.1 | `https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4` |
| Basalt pack, both `85d2c8607e` (46,176,601,478 B) and legacy `4c3f4dbf3b` | NVFP4 routed experts. Q6_K+int8 attention/GDN/shared-expert. Q8_0 embeddings/PLE/head. BF16 vision. Native MTP | As listed | External DFlash2 ~754 MiB, bit-exact with the bundled section 3,840/3,840 | **Earlier-session README:** KLD **0.0230 ± 0.0028**, top-1 **95.19%**, PPL ratio **1.0015** vs BF16. `main --spec 0` is 11/11 identical on both packs | `https://github.com/Maxrio9/Qwen4-Basalt-NVFP4` |
| turboderp EXL3 | Branches **2.17 / 2.65 / 3.17 / 3.65 / 4.17 / 5.13 bpw**, H3–H6, NG8 | Chart images only | Not extracted | KLD/PPL **not extracted**. No tok/s retrieved. QTIP / `shared_gu_in` public scores for this checkpoint were **not found** beyond the branch list | `https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3` |
| aakaashj TFQ | TFP5 3.5 and 4.5 bpw routed. TFP6 4.5 bpw with shared experts at 6-bit | FP8 or BF16 n-gram file, streamed | See §1.2 | **No KLD / PPL / same-top** | recipe README |
| Unsloth Dynamic v3.1 GGUF | Per-quant table below. MTP head precision scales with the quant | Engram is the last file and is swappable | See table | Mean KLD, top-1, and a 4-benchmark accuracy | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` |

vLLM also notes, earlier-session: MI350X/MI355X presets re-quant experts to MXFP4. `--monokernel` is **−22% per decode step at concurrency 1**. Zhenwu 810E is BF16 only. Ascend 910B presets exist with no tok/s on the rendered page. SGLang Zhenwu BF16 GSM8K 5-shot temp 0: **96.51%** on both M890 and 810E. 810E FP8 was disabled pending verification.

Native NVFP4 KV is described in the SGLang cookbook as about **3.6× smaller** than BF16 K/V plus an FP8 QSA indexer cache. On SM121, vLLM says not to use it.

### 2.2 Unsloth Dynamic v3.1 GGUF, full table as re-read

Accuracy is 300 questions × 4 samples, thinking on, GSM8K + MATH-500 + CRUXEval-O + MMLU-Pro. BF16 accuracy **95.3%**. `UD-Q4_K_XL` scored **95.0% (−0.3)**. `UD-Q5_K_S` and `UD-Q6_K` matched **95.3%**. Mean KLD is across 11 sets: Wikipedia, chat, code, math, agentic tool use, Chinese, Japanese, French, mixed web, multilingual chat, and 32K documents. pp4096 and tg128 are the **B200** llama-bench, not a 3090.

Engram files:

| File | Size | RMSE vs BF16 | Mean KLD when paired with `UD-Q4_K_XL` | Used in |
|---|---:|---:|---:|---|
| BF16 | 40.96 GB | 0 | 0.0352 | lossless reference |
| Q8_0 | 21.76 GB | 0.0053 | 0.0352 | UD-Q6 and UD-Q8 |
| Q5_1 | 15.36 GB | 0.0377 | 0.0358 | UD-Q5 |
| IQ4_NL | 11.52 GB | 0.0758 | 0.0375 | IQ1 through `UD-Q4_K_XL` |

A Q8_0 table reduced mean KLD about 6% on `UD-Q4_K_XL` vs the default. BF16 did not beat Q8_0. Dropping `UD-Q8_K_XL`'s engram to IQ4_NL raised mean KLD 33%.

MTP head size: IQ1 through `Q3_K_XL` = Q4_K **0.49 GB**. IQ4 and Q4 = Q5_K **0.59 GB**. Q5 = Q6_K **0.71 GB**. Q6_K / `Q6_K_XL` = Q8_0 **0.92 GB**. `Q8_K_XL` = BF16 **1.72 GB**.

| Quant | Engram | Download | Weights, engram on disk | Mean KLD | Top-1 | Accuracy vs BF16 95.3% | pp4096 | tg128 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ1_S | IQ4_NL 11.5 | 21.3 | 9.8 | 0.3008 | 80.10% | 89.6% (−5.8) | 6887 | 168.2 |
| UD-IQ1_M | 11.5 | 22.3 | 10.8 | 0.2458 | 81.99% | 93.4% (−1.9) | 6697 | 165.9 |
| UD-IQ2_XXS | 11.5 | 23.4 | 11.9 | 0.1935 | 84.00% | 93.6% (−1.8) | 6942 | 165.0 |
| UD-IQ2_XS | 11.5 | 24.5 | 13.0 | 0.1616 | 85.42% | 93.8% (−1.6) | 6647 | 162.4 |
| UD-IQ2_S | 11.5 | 25.5 | 14.0 | 0.1312 | 86.80% | 94.7% (−0.7) | 6431 | 157.3 |
| UD-IQ2_M | 11.5 | 26.6 | 15.1 | 0.1084 | 88.00% | 94.3% (−1.0) | 6511 | 156.9 |
| UD-Q2_K_XL | 11.5 | 27.7 | 16.2 | 0.0928 | 88.98% | 94.8% (−0.6) | 6588 | 159.0 |
| UD-IQ3_XXS | 11.5 | 28.7 | 17.2 | 0.0760 | 89.96% | 94.8% (−0.5) | 6881 | 163.1 |
| UD-IQ3_S | 11.5 | 29.8 | 18.3 | 0.0664 | 90.66% | 94.7% (−0.7) | 6561 | 168.0 |
| UD-Q3_K_XL | 11.5 | 30.9 | 19.4 | 0.0569 | 91.39% | 94.0% (−1.3) | 6606 | 170.6 |
| **UD-IQ4_XS** | 11.5 | 32.0 | **20.5** | **0.0532** | **91.83%** | **95.2% (−0.1)** | 6148 | 172.3 |
| UD-IQ4_NL | 11.5 | 33.1 | 21.6 | 0.0474 | 92.34% | 95.0% (−0.3) | 7075 | 171.8 |
| UD-Q4_K_S | 11.5 | 34.2 | 22.7 | 0.0429 | 92.72% | 94.5% (−0.8) | 6159 | 171.4 |
| UD-Q4_K_M | 11.5 | 35.2 | 23.7 | 0.0387 | 93.20% | 94.4% (−0.9) | 7450 | 169.7 |
| UD-Q4_K_XL | 11.5 | 36.2 | 24.7 | **0.0375** | **93.20%** | 95.0% (−0.3) | 7533 | 167.3 |
| UD-Q5_K_S | Q5_1 15.4 | 41.3 | 25.9 | 0.0319 | 93.78% | 95.3% (0.0) | 6503 | 168.7 |
| UD-Q5_K_M | 15.4 | 42.4 | 27.0 | 0.0292 | 94.00% | 95.2% (−0.2) | 6849 | 169.1 |
| UD-Q5_K_XL | 15.4 | 43.2 | 27.8 | 0.0278 | 94.20% | 95.0% (−0.3) | 6698 | 168.7 |
| UD-Q6_K | Q8_0 21.8 | 50.9 | 29.2 | 0.0259 | 94.35% | 95.3% (0.0) | 6816 | 167.0 |
| UD-Q6_K_XL | 21.8 | 52.2 | 30.5 | 0.0247 | 94.52% | 94.9% (−0.4) | 7119 | 167.9 |
| UD-Q8_K_XL | 21.8 | 62.3 | 40.5 | **0.0171** | **95.49%** | 94.8% (−0.5) | 7727 | 152.5 |

MoE-total sizes from the same table, for the first and the 24 GB row: UD-IQ1_S 7.6 GB, UD-IQ4_XS 17.7 GB, UD-Q4_K_XL 21.6 GB, UD-Q8_K_XL 34.6 GB. The full MoE-total column is on the page. The weights-on-disk column is the one that decides a 24 GB fit.

**MLX, same page.** Unsloth MLX 4-bit is 34.0 GB: routed experts + engram 4-bit, expert down 5-bit, other layers 8-bit, router BF16. Text only. No vision. No MTP. Mean KLD **0.0432**, 99th 0.620, top-1 **92.80%**, PPL vs BF16 **+3.94%**. Standard `mlx_lm.convert -q` 4-bit is 31.3 GB: KLD **0.3356**, top-1 **79.44%**, PPL **+21.04%**. Reference GGUF sizes in that MLX table (MTP excluded from file size): UD-IQ4_NL 32.5 GB KLD 0.0474 top-1 92.34% PPL +3.83%. UD-Q4_K_S 33.6 / 0.0429 / 92.72% / +3.56%. UD-Q4_K_M 34.6 / 0.0387 / 93.20% / +3.59%. UD-Q4_K_XL 35.6 / 0.0375 / 93.20% / +3.49%.

**BFCL v3 AST, partial.** 200 items × 2 samples, thinking on, A100 80 GB, vs `UD-Q8_K_XL`, 95% bootstrap CI. Retrieved before the cut:

| Quant | Score | vs UD-Q8_K_XL (points) | 95% CI |
|---|---:|---:|---|
| UD-IQ1_S | 0.818 | −5.2 | [−9.2, −1.8] |
| UD-IQ1_M | 0.840 | −3.0 | [−6.5, +0.2] |
| UD-IQ2_XXS | 0.860 | −1.0 | [−4.0, +2.0] |
| UD-IQ2_XS | 0.875 | +0.5 | [−2.5, +3.8] |
| UD-IQ2_S | 0.873 | +0.2 | [−2.2, +2.8] |
| UD-IQ2_M | 0.868 | −0.2 | [−3.0, +2.5] |
| UD-Q2_K_XL | 0.873 | **cut off** | **not retrieved** |

The absolute `UD-Q8_K_XL` BFCL score was below the cut. It is not invented here. Do not crown a BFCL winner from this fragment. `UD-IQ2_XS` at 0.875 is the best **complete** row that was returned, and it is a low-bit quant whose CI crosses zero.

### 2.3 Broken quants, loops, drift, tool-calling

| Report | What was actually said | Source |
|---|---|---|
| Small GGUF loops | `UD-IQ1_S`, `UD-IQ1_M`, and `UD-IQ2_XXS` can loop. Unsloth sets `min_p=0.01` and `presence_penalty=1.5` | Unsloth doc, re-read |
| Language mixing | Raising `presence_penalty` across 0–2 can cause language mixing and a small quality drop. Official card says the same | Unsloth doc and the model card |
| vLLM MTP repetition | LocalMaxxing discarded the 16K × 32 cell because the model repeated | LocalMaxxing, earlier-session |
| DFlash2 hurts open prose | Story decode fell 25–36% vs target-only on ik_llama GB10 and 4070 | PR #3103, re-read |
| Basalt `ple_prev` leak | Engine `4e74c440` slot-0 was 1/128. `6278d542` is 128/128. Baseline post-probe drafts were corrupted (478/1,187) | PRO 6000 receipt, re-read |
| Batch invariance | RC2 greedy output depends on batch composition. `cea5baa9` matches solo at c=4 and c=8 | GB10 receipt, re-read |
| Strata needle | 780K: int8 and q4_0 ordered facts correctly. k8v4 missed order on one of two runs. All runs invented provenance | Strata README, earlier-session |
| Strata trunk tensors | Refuses llama.cpp merged tensors `attn_qkv_gate`, `ssm_beta_alpha`, and `hc_*_down_inject` unless the trunk is split. `block_count` 41 = 40 trunk + MTP | Strata README, earlier-session |
| Strata flags that did not reach the allocator on that build | `--vram-reserve-mib`, `--expert-cache`. `--kv-resident` hit `cublasGemmEx` status 14. `--ple-io ram` on Windows returned error 1453. More resident experts can be slower on the slow GPU. 1M past the trained 262,144 without RoPE. YARN did not fix it. `--prompt-cache 40` was useless and cost RAM. Non-tail prompt edits are full cache misses | same |
| SGLang parsers | Qwen4 parsers are required. Qwen3 parsers are the wrong template. Contradictory `enable_thinking` vs `reasoning_effort` is rejected | SGLang cookbook, earlier-session |
| Tokenizer-compat Jinja | Can emit different token IDs than the checkpoint tokenizer | SGLang / TensorFold notes, earlier-session |
| vLLM startup flag | `--disable-flashinfer-autotune` speeds startup and hurts prefill | vLLM recipe, earlier-session |
| SM121 KV | NVFP4 KV is unsupported in the vLLM GB10 recipe. Use FP8 KV | vLLM GB10 recipe, earlier-session |
| TensorFold grammar split | drowzeys v1.2 binary: structured output HTTP 400. devopsfortunato build includes `libtfgrammar.so` and reports tool-call HTTP 200 | both READMEs, re-read |
| Looped Qwen4 on NVFP4 | Author (Jason Titus / `sliderforthewin`) reports FP8+vLLM depth 3 at 81.1% vs 75.4% over 8 suites (681 problems), LiveCodeBench v6 66.7% vs 48.3% (60), AIME 2024 93.3 vs 86.7, AIME 2025 90.0 vs 86.7, val loss 0.1545 vs 0.1621. drowzeys on **NVFP4 TensorFold**, one sampled run: LCB v6 35/60 both (58.3%), AIME 2024 25/30 vs 27/30, AIME 2025 29/30 vs 24/30, all 120: stock 89 vs depth 3 86, sign test p=0.65. Depth 3 greedy Rust 53.3–55.6 tok/s vs stock 92.9–94.3 | drowzeys README, re-read, citing `https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B` |
| CJK | `mattyatea` "NoZhLeak" card was **not opened**. No measured CJK drift number is in this report | gap |
| ik_llama chat template | PR #3098: `reasoning_effort: "off"` inside `chat_template_kwargs` returned HTTP 500 on the Qwen4 template. Tested with Unsloth Q8_0 | earlier-session |
| HF README staleness | Basalt HF README at pack `85d2c8607e` was stale: it said DFlash2 was not included, and the file has the section | earlier-session README note |
| CyberDefense Bench, HF blog | 12 held-out: base 4/12, update-50 adapter 6/12, update-100 **3/12** | earlier-session |

Protected-tensor checklist the lab asked for, only where a publisher named them:

- **RadixArk NVFP4:** protects attention, GDN, indexer, hyper-connections, shared experts, routers, norms, embeddings, `lm_head`, vision, MTP. Quantizes routed expert linears. PLE is FP8-E4M3, not NVFP4.
- **Basalt:** NVFP4 routed experts. Q6_K+int8 on attention, GDN, and shared expert. Q8_0 on embeddings, PLE, and head. BF16 vision. Native MTP.
- **Unsloth:** engram (`per_layer_token_embd`) is the offload file. MTP head bit-width steps up with the GGUF family, table above. Dynamic GGUF layer masks beyond that were **not** published as a tensor list in the portion read.
- **TFQ:** routed experts at 3.5 or 4.5 bpw. Cyber-Frost shared experts at 6-bit. N-gram file is FP8 (20.48 GB) or BF16 (40.96 GB) and is read from cache, not fully resident by the author's description.
- **EXL3:** per-layer protection of `hc_*`, `ssm_alpha/beta`, `ple_conv1d`, indexer, router was **not** extracted. Charts only.

---

## 3. Engine Tricks, PRs, and Gotchas

### llama.cpp / ik_llama.cpp

- Qwen4 support in mainline starts at `https://github.com/ggml-org/llama.cpp/pull/33626`. The PR body was **not fetched**. Unsloth's serve line is `-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` plus `--spec-type draft-mtp --spec-draft-n-max 2`. HF blog serve example uses `ggml-org/Qwen4-35B-A3B-GGUF:Q6_K` and `--spec-draft-n-max 3`.
- Engram offload is `-ot per_layer_token_embd=CPU` or `--ple <file>`. ik_llama `-dple` file vs RAM changed KLD by 0.000001 on IQ4_KS.
- MTP acceptance on Unsloth's mainline sweep is about 0.89 / 0.68 / 0.48–0.51 at n-max 1 / 2 / 3. Depth 2 is their default. Depth 3 helped code on the 5090 (1.27×) and hurt prose (1.04×). On the Spark row, n-max 3 code is 1.35× and prose is 1.05×.
- ik_llama #3103: DFlash2 must use the **attention-input** tap on Qwen4. Stream-mean is the wrong default for this drafter (code 4.10 vs 6.05 tok/round on GB10). Story still regresses with the right tap. A draft micro-batch smaller than the block used to abort or drop acceptance. The RadixArk draft is causal.
- ik_llama #3083: multi-sequence QSA is unsupported. Interleaved sequences past the 2048-token QSA budget are wrong.
- ik_llama #3099: multi-seq QSA prototype is CPU-only and not a speed result (~8 tok/s/stream on dual Xeon).
- llama.cpp #33816: budget the MTP hidden buffer or the fit lies. On PRO 4500 that buffer is 64.125 MiB at batch 2048 × 4 slots.
- llama.cpp #33800: Vulkan vision encoder speedups are in microseconds, §1.4. They are image-encode times, not text decode.
- Ollama v0.40.21 / llama.cpp b12973, MaxusAI/ollama PR #523 draft, earlier-session: CUDA `qwen4:35b-a3b-q4_K_M` ships a 0.84 GiB projector. Vision tower converted as an unmodified Qwen3-VL ViT. MLX path in that Ollama version is text-only. No tok/s in the PR body.
- GDN Chunk-WY: no public Qwen4 tok/s under that name was retrieved.

### vLLM / SGLang

- PRO 6000 vLLM recipe: FP8, TP=1, NVFP4 KV, fp8 indexer, MTP 3, Qwen4 parsers, Rust frontend, `--disable-flashinfer-autotune`. **No tok/s. No TDP on the page.**
- GB10 vLLM: FP8 KV, utilization 0.75, ready-timeout 1800 s. NVFP4 KV refused on SM121.
- Memory split to plan for: vLLM GPU weights 39.7 GB FP8 + 20.5 GB host FP8 n-gram. SGLang sizes **including** PLE are ~56 GiB FP8 and ~44 GiB NVFP4.
- SGLang on PRO 6000: Marlin for single-stream and DFlash2. CUTLASS when the win is TTFT at 8K or NEXTN at c=32. PLE-on-GPU median decode 400.91 vs PLE-in-RAM 381.53, at the cost of 46.89 vs 27.86 GiB.
- Paged experts at 11.86 GiB GPU still used 43.53 GiB host RSS, and the 16 GB-GPU validation was pending. Do not quote 101.62 tok/s as a 16 GB result.
- QSA indexer kernels: the public recipes set indexer cache to fp8. A named "sparse indexer kernel PR" with its own tok/s was not retrieved beyond those flags.
- H200 blog figures (~330 vLLM / ~260 SGLang single-stream, ~2,660 / ~2,180 at 64) are the datacenter MTP reference. They use a tilde in the earlier-session extract. Keep the tilde.

### ExLlamaV3 / EXL3

- Public artifact: `turboderp/Qwen4-35B-A3B-exl3`, 2026-12-04, v1.7.0, six branches from 2.17 to 5.13 bpw.
- KLD, PPL, VRAM, and tok/s are inside images. **No number extracted.** QTIP Qwen4 support and `shared_gu_in` were not found as measured scores in the pages opened.
- This is a real gap for the EXL3 half of the lab. The first in-house EXL3 KLD and tok/s will not be beating a published EXL3 tok/s, because none was retrieved.

### TensorFold

Public measured recipes exist for **GB10 only**.

- drowzeys: NVFP4 + DFlash2, 65K context, best greedy code **92.9–94.3** tok/s after first token, prefill **4,432–4,530** at 2.3k tokens. Drafts-off 31–34. Tap choice (attention input vs stream mean) is worth about 0.7 tok/round on greedy code. Chunk-solo 16384 buys ~2% at 15k and costs ~5 GiB. Looped adapter is optional and was not a quality win on NVFP4 here. Grammar missing.
- devopsfortunato: FP8 + DFlash2, **1,048,576** context, 4-way fp8 KV. Best cold prefill in that README is **4,581 tok/s** at 7,889 tokens, still **4,387** at 62,852 tokens. Solo whole-request prose **46.17**. Distinct C=4 aggregate **112.06** (A/B) or **112.60** (audit) or **166.8** wall-clock prose (`bench_streams`). Needles found through 898,972 tokens. Tools pass. Credit line points at Mia's AI Lab on X. That post was not opened, so no X metric is copied from it.
- aakaash9: sub-FP8 TFP5. Tuned decode **26.26** (3.5 bpw) and **24.73** (4.5 bpw). Prefill around 1K tokens **121.90 / 115.56**. Wider prefill on Balanced, 2,875 tokens: **143.8** at 64 rows. PR #6286.
- PRO 6000 TensorFold: **no public repository and no public number.**

---

## 4. Targets to Beat

Harness, TDP, and "not re-measured" status are part of the target. A higher number from a different harness is a different target, not a correction.

### 4.1 RTX PRO 6000, `sm_120`, TP=1

**300 W Max-Q, TP=1: no public decode, prefill, MTP, VRAM, or watt number was found.** The only Max-Q string with numbers is the 4× card, TP=4, BF16 vLLM aggregate (**4,757.1** tok/s at 128-way, context 0, per-request 37.7). That is a multi-GPU ceiling, not the single-card bar. One cell on that page looped and was discarded.

**600 W workstation, the fastest public TP=1-class numbers retrieved:**

| Goal | Number to beat | Conditions you must match or disclose |
|---|---|---|
| FP8 decode | **No public tok/s** | vLLM FP8 recipe exists and publishes none. First in-house FP8 number has no public FP8 twin |
| FP8 prefill | **No public tok/s** | Same |
| NVFP4 / sub-FP8 single-stream decode | **606.84 tok/s** aggregate, DFlash2 c=1 | Basalt `6278d542`, legacy pack, 8K int8, 21,342 MiB, 511/529 W, SM ~2,801 MHz, **600 W card**. Not re-measured on pinned `d3ddafb4`. Prefill excluded from the tok/s |
| Same, no drafter | **349.21 tok/s**, plain c=1 | 20,372 MiB, 506/516 W, 2,820 MHz |
| Multi-stream decode | **2,392.28 tok/s** aggregate, DF2 c=64 | 34,406 MiB, cell-table peak 594 W (narrative also says 593.0). Plain c=64 is 2,361.02 |
| Decode that still sits ≤24 GiB VRAM on this card | **1,300.05** DF2 c=8 at 22,766 MiB, or **606.84** at c=1 if you want single-stream | c=16 DF2 is 24,422 MiB and no longer ≤24 GiB |
| SGLang single-request median decode | **400.91 tok/s** | 8K/1K, NEXTN, PLE on GPU, peak 46.89 GiB. PLE-in-RAM median is 381.53 at 27.86 GiB. DFlash2 ShareGPT c=1 is 320.3. Different harness from Basalt |
| Prefill | README ~**22.1K / ~21.6K** tok/s at 32K / 131K | **Earlier-session**, RC1 / `6fea4593`, not the RC2 receipt. SGLang median TTFT at 8K was 2.096 s, which is a different metric |
| Quality / KLD | Basalt **0.0230 ± 0.0028**, top-1 **95.19%**, PPL ratio **1.0015** | Earlier-session README, vs BF16, same text on both pack revisions. RadixArk's GSM8K 98.5% vs 99.0% and AIME 88.33%=88.33% are **2× GB300 SGLang**, not a PRO 6000 KLD |
| TensorFold on this GPU | **No public number** | Search returned 0 repos |
| EXL3 on this GPU | **No public tok/s or KLD** | Chart images only |

A 300 W cap is a different problem from a card whose RC2 run already sits at 506–543 W active and peaks at 516–594 W. Beating 606.84 while drawing ~511 W does not answer the 300 W question.

### 4.2 DGX Spark GB10, `sm_121`, TP=1, 273 GB/s class

The 273 GB/s figure appears in this public set only as drowzeys' bandwidth **estimate** ("roughly 273 GB/s"). Nobody published a measured GB/s benchmark. Basalt's GB10 receipt publishes **no watts** and **no prefill**.

| Goal | Best retrieved public number | Harness |
|---|---|---|
| FP8 decode, no fancy aggregate | **54.70 tok/s** think-on T=0 whole-request, or **46.17** solo prose, or **87.25** cold-16k decode excluding prefill | TensorFold devopsfortunato, DFlash2, 1M ctx, fp8 KV. Pick the column that matches the lab's metric. Drafts-off was not the headline cell |
| FP8 multi-stream | **112.06** (A/B C=4 aggregate) and **112.60** (audit) and **166.8** (bench_streams prose wall-clock at 4 streams) | Same README. Three scripts, three numbers. Do not average them |
| FP8 prefill | **4,581 tok/s** at 7,889 tokens. **4,387** at 62,852. **4,496** on the A/B 12,759-token cell | devopsfortunato. drowzeys NVFP4 cold prefill is 4,432–4,533 at 2.3k and 15k, a different quant |
| FP8 long context | Needles **found** at 199,741 / 511,404 / 898,972 tokens | devopsfortunato. Prefill time 53.61 s / 174.81 s / 409.91 s. 256k prose decode in their context bench is 43.3 tg |
| FP8 quality | ik_llama FP8 KLD **0.0309**, same-top **92.9%**, PPL 7.815 vs BF16 7.856 | **Earlier-session** PR #3083, 16×512 wiki. TG on that build was only 34.0, MTP 38.9. This is the only public FP8 KLD retrieved |
| NVFP4 decode, Basalt, 8K | Per-stream **109.56** prose, **106.19** code, mean **106.64**. Plain **70.82** | `cea5baa9`, not re-measured on the pinned pack. No prefill. Structured c=1 is **102.53** and is a regression vs RC2's 107.97 |
| NVFP4 decode, TensorFold | Greedy Rust **92.9–94.3**. Drafts off **31.3–33.7**. Sampled Rust **70.0–79.8** | drowzeys v1.2, 65K ctx, after first token, ~30–32 GiB held |
| Highest GB10 decode figure retrieved, any quant | **157.0 tok/s** code, Q4_K_M + DFlash2 Q8_0 | ik_llama spec-bench, temp 0, predict 256, ctx 8192. Extract 122.6. GSM8K 124.6. **Story 50.1, which is slower than target-only 68.5.** Not a Basalt-comparable number |
| ik_llama FP8 + DFlash2 | Code **92.0**, GSM8K **89.8**, story **29.4 (−25%)** | PR #3103. Target-only is ~39 |
| Sub-FP8 (≤~4.5 bpw) speed | Balanced 3.5 bpw decode **26.26**, prefill ~1K **121.90**. Ultra 4.5 bpw decode **24.73**, prefill **115.56**. 64-row prefill **143.8** at 2,875 tokens | aakaash9. Engine total at 1M is **41.85 / 45.60 GiB**. **No KLD** |
| ≤24 GiB footprint on GB10 | **No measured operating point** | TFQ text weights are 17.60 GiB, but the published 1M session is ~42 GiB because BF16 KV+index is 23.125 GiB. ik IQ4_KS KLD 0.0561 / same-top 90.2% / TG 55 was a full GB10 run, not a 24 GiB cap |
| vLLM FP8 tok/s | **None published** | Recipe only. NVFP4 KV unsupported |
| TensorFold quality vs SGLang bit-exact | Not claimed | drowzeys: BF16 activations, 94.0% top-token vs MLX 6-bit (677/720). devopsfortunato `exact.py` is draft-vs-undraft, 6/6, not vs BF16 |

### 4.3 3090-class ≤24 GiB footprint

No page named an RTX 3090 or RTX 4090 and then gave a Qwen4 tok/s. The quality bar is Unsloth's table. The speed bars that actually name a small NVIDIA GPU are 5090, 5060 Ti, PRO 4500, a 4070 with experts on CPU, and an unnamed "24 GB" MoE-cache row.

**Quality vs size, weights that fit in ≤24 GB with the engram on disk** (Unsloth, B200 speeds only):

| Quant | Weights on disk | Engram on SSD | Mean KLD | Top-1 | Accuracy vs 95.3% | Why it matters |
|---|---:|---:|---:|---:|---:|---|
| **UD-IQ4_XS** | **20.5 GB** | 11.5 GB IQ4_NL | **0.0532** | 91.83% | **95.2% (−0.1)** | Their stated 24 GB pick. Best accuracy among quants whose weight file is ≤20.5 GB |
| UD-IQ4_NL | 21.6 GB | 11.5 | **0.0474** | **92.34%** | 95.0% (−0.3) | Better KLD and top-1 than IQ4_XS, still under 24 GB of weights |
| UD-Q4_K_S | 22.7 GB | 11.5 | 0.0429 | 92.72% | 94.5% (−0.8) | Better KLD, worse task accuracy than IQ4_XS |
| UD-Q3_K_XL | 19.4 GB | 11.5 | 0.0569 | 91.39% | 94.0% (−1.3) | Their 16 GB-class recommendation |
| UD-Q4_K_XL | 24.7 GB | 11.5 | 0.0375 | 93.20% | 95.0% (−0.3) | Their **32 GB** pick. 24.7 GB of weights does not satisfy a hard ≤24 GB weight cap |

Best public KLD among weight files ≤24 GB in that table is **UD-Q4_K_S at 0.0429**, with top-1 92.72%, at a task-score cost (94.5% vs 95.2% for IQ4_XS). Best task score at ≤20.5 GB weights is **UD-IQ4_XS, −0.1 point**. Best same-top under that cap, in the rows above, is **UD-Q4_K_S at 92.72%**. `UD-Q4_K_M` is 23.7 GB weights, KLD 0.0387, top-1 93.20%, accuracy 94.4%. It fits a 24 GB **weight** budget and is the best KLD and top-1 at or under 23.7 GB. It is a worse task score than IQ4_XS. BFCL cannot be settled until the truncated rows are re-read.

**Speed targets that are actually on small cards:**

| Card | Best retrieved | Caveat |
|---|---|---|
| Unnamed 24 GB, Unsloth MoE cache | **131–138 tok/s** vs 69–72 without the cache | GPU not named. Quant not named in that hint |
| RTX 5090, llama.cpp `UD-Q4_K_XL` | 174.9 / 168.6 no-draft code/prose. MTP n-max 1 code **224.0** | 32 GB, not 24 GB. Greedy, thinking off |
| RTX 5090, Basalt NVFP4 | Cold overall **877.4**. Wave-8 calibrated c=1 **589.14**. MTP beat DF2 on prose at **502.8** | 32 GB, 450 W, earlier-session, protocols differ. Up to 512K claimed with all experts resident |
| RTX 5060 Ti 16 GB, Basalt | c=1 code/structured/prose **106.91 / 152.49 / 123.56** on `6fea4593`, not the pinned pack. Pinned-pack verify: code ~102, prose ~106 | 16 GB class. Closer to "does it fit" than a 3090 |
| RTX 4070, experts on CPU | IQ4_KS TG 40.8, MTP 47.2. With DFlash2 Q8 code **77.0**. VRAM 3.5 GB without draft, 6.0 GB with | Not a full 24 GB resident model |
| B200 llama-bench tg128 | `UD-IQ4_XS` **172.3** | Datacenter. Useful only as "the quant is not decode-bound on B200 relative to Q8 (152.5)" |

Strata's ~164–187 tok/s decode from 32K through 410K is a **12 GB + 22 GB** Windows split of `UD-IQ4_XS`, with a 1M int8 floor of **112.5**. It is the longest-context small-GPU decode that was retrieved. The needle invented provenance on every KV dtype they tried, so a speed win there is not a retrieval win.

### What this lab can treat as empty podium spots

1. **300 W Max-Q, TP=1, any quant, any engine.** Empty.
2. **FP8 tok/s on a single RTX PRO 6000, TP=1.** Empty. The vLLM command is public. The measurement is not.
3. **TensorFold on `sm_120`.** Empty. GB10 TensorFold is crowded and harness-split.
4. **EXL3 bpw vs KLD vs tok/s, any GPU.** Empty in text. The HF repo exists. The charts were not read as numbers.
5. **A named RTX 3090/4090 tok/s with a named quant.** Empty.
6. **A ≤24 GiB GB10 speed and KLD pair.** Empty. TFQ has speed and a 42 GiB 1M footprint and no KLD. ik_llama has a GB10 IQ4_KS KLD (0.0561) without a 24 GiB cap.
7. **Reddit and X.** Not searched successfully. A post from the last 48 hours can already be ahead of this table.
8. **Official `score.png`.** Not read. Unsloth's 61.8 / 21.2 are the only official-adjacent quality figures copied as text. They are not a KLD.

The numbers worth crushing first, if the lab stays on its own engines and only borrows a public bar as a target: **606.84 tok/s** Basalt DF2 c=1 and **349.21** plain on the 600 W PRO 6000 (8K, ~21 GiB, ~510 W, not re-measured on the pinned pack), **2,392 tok/s** at c=64 on that same card, GB10 Basalt **109.56** prose per-stream and TensorFold NVFP4 **92.9–94.3** / FP8 prefill **~4.5K tok/s**, ik_llama GB10 Q4_K_M code **157.0** with the story regression disclosed, FP8 KLD **0.0309**, Basalt KLD **0.0230**, and Unsloth **UD-IQ4_XS KLD 0.0532 / 95.2%** at 20.5 GB weights plus an 11.5 GB SSD engram. Anything faster that is not in this document was not on a page this session could open.