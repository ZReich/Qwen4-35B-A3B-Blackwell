# Quantization Drift Lab Note
Qwen4-35B-A3B · Bench Lab 2026-12-05 · arXiv:2611.15671 · 35 first-principles anti-drift inventions for TensorFold / EXL3-QTIP on `sm_120` + `sm_121`

**Access honesty (do not skip).** Direct fetch of `https://x.com/0xironyAditya/status/2129154563379085795` returned **404 / "Post Not Found"** from x.com, fxtwitter, and r.jina.ai. Tweet ID appears deleted, private, or never resolved as a standalone status. Canonical content recovered from: (a) the 5 Dec 2026 Bench Lab write-up that the tweet advertised, (b) `@plotarmordev` quote-post `https://x.com/plotarmordev/status/2129217980902867017` (2026-12-05 14:15 UTC), which embeds the original tweet text. Full X reply tree was **not** retrievable (login wall + original 404). Partial replies recovered via search/jina. Everything below that claims a tweet, paper, PR, or HF discussion is cited to a URL I actually opened.

---

## 0. Architecture that the rest of this note is fighting

Qwen4-35B-A3B is **not** a 35B dense model. Parameter accounting from Unsloth, Raschka, `config.json` dumps, and ninfer-ext:

| Block | Count | Notes |
|---|---|---|
| Text decoder | 40 layers, `hidden=2048`, vocab `248,320` | 10 repeats of `3× GDN + 1× QSA` |
| MoE | 256 routed + 1 shared, top-8, `d_ff=512` | ~32.2B routed; ~3B active/token |
| Gated DeltaNet | 30 layers | 16 K/Q heads × 128, 32 V heads × 128; O(1) state |
| Qwen Sparse Attention | 10 layers (`i % 4 == 3`) | 16Q / 2KV, head 256; indexer 512 blocks / 2048 tokens |
| Hyper-Connections | `hc_count=4`, low-rank mixer ~256–320 | 4 residual streams; **no `output_norm`** |
| PLE / Engram | layer 2 (1-indexed), `ngram_size=3`, 8 heads/ngram | ~10M hashed rows × 2048 ≈ **20.5B params / 41 GB BF16** |
| MTP | 1 extra layer | ~0.5–1.7 GB depending on quant |
| Vision | separate projector | Unsloth F16 mmproj |

GDN recurrence (Yang, Kautz, Hatamizadeh, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)):

\[
S_t = S_{t-1}\bigl(\alpha_t(I - \beta_t k_t k_t^\top)\bigr) + \beta_t v_t k_t^\top
\]

Error in \(\alpha_t\) or \(\beta_t\) **compounds** across the three GDN layers that sit before each QSA anchor. That is the physical reason 2-bit "same score" can still be a different intelligence.

QTIP (Tseng et al., [arXiv:2406.11235](https://arxiv.org/abs/2406.11235), NeurIPS 2024): 256-D bitshift trellis + Hadamard incoherence + BlockLDLQ. EXL3 in TensorFold is this family. Objective of this note: drive **net KLD above hardware noise floor \(0.023\)** toward 0, and **per-answer McNemar churn** toward 0, at 2–4 bpw.

Hardware envelopes (from lab skill + Unsloth Spark numbers):

| Chip | Memory | BW | Decode envelope for Qwen4 4-bit |
|---|---|---|---|
| RTX PRO 6000 Max-Q `sm_120` | 96 GiB GDDR7 | ~1.79 TB/s peak, ~1.52 TB/s sustained, 300 W | 150–170 tok/s llama.cpp on g7e (untuned); EXL3 should sit higher |
| DGX Spark GB10 `sm_121` | 128 GiB LPDDR5X unified | **273 GB/s** | Unsloth: 62.8 tok/s no-draft, 81.3 tok/s MTP n-max 1 (code) |

Decode on Spark is **bandwidth-starved**. Any anti-drift path that adds bytes/token hurts `sm_121` 6.5× more than `sm_120`.

---

# Part 1 — X thread + Bench Lab, reconstructed from primary pages

## 1.1 Original tweet (recovered from quote-post, original URL 404)

`@0xironyAditya` / Bench Lab, quoted in [plotarmordev/status/2129217980902867017](https://x.com/plotarmordev/status/2129217980902867017):

> wait WHAT. qwen4-35b at 2-bit scores the same as the full 113 GB model
>
> tested every quant unsloth ships against bf16:
>
> → every quant scored 151–156 on my 162 checks. bf16: 155, 2-bit: 155
> → 2-bit is 4.1x smaller (27.7 GB) with the same score
> → kl divergence makes even q8 look lossy (0.029)
> → but the same q4 file vs itself, only batch size changed, drifts 0.023
> → so most of the "quant loss" is the model's own rounding noise. real loss starts around 4-bit
>
> which one fits your gpu (all layers on the card, short context):
>
> → 16 gb: UD-Q2_K_XL (15.9 GiB)
> → 20–24 gb: UD-IQ3_XXS (16.9) or UD-IQ4_XS (19.8), room left for context
> → 24 gb: UD-Q4_K_XL (23.7), tight but runs on my 3090
> → 32 gb: UD-Q5 / Q6_K_XL (26.4 / 28.5)
> → 48 gb: Q8_0 (35.8)
>
> the n-gram table (11.5–41 GB) never touches the gpu, it sits in ram or even streams from your ssd

Canonical write-up: [How sensitive is Qwen4-35B to quantization? Less than KL divergence says](https://benchlab.ironyaditya.xyz/posts/2026-12-05-qwen4-35b-quants-noise-floor/) (5 Dec 2026).

## 1.2 Methodology (exact, from the post)

**Engines / files.** llama.cpp `df636cd87` (master, 5 Dec 2026), CUDA 13.5, **built for `sm_120`**. Files: `unsloth/Qwen4-35B-A3B-GGUF` BF16 / Q8_0 / UD-Q6_K_XL / UD-Q5_K_XL / UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS / UD-Q2_K_XL. Flags: `-ngl 99 --n-cpu-moe 0 --load-mode none --jinja`. KV f16. Thinking on, template default **high**. Temp **0.6**, top-p **0.95**.

**Drift (KLD).** `llama-perplexity --kl-divergence-base` on BF16, then `--kl-divergence` per quant. WikiText-2 test, `-c 512 --chunks 100 -b 2048`. One **AWS g7e.2xlarge, RTX PRO 6000 96 GB**. Drift passes: 2,048 tokens/pass, logits kept for every token. Speeds in those passes: BF16 731 tok/s, Q8/Q4 1,750, Q2 2,410.

**Noise floor (the actual 0.023).** Same **UD-Q4_K_XL file vs itself** on an **RTX 3090**, only arithmetic order changed:

| Same file vs itself | KLD | Same top token |
|---|---|---|
| Identical settings | 0.000 | 100% |
| Micro-batch 128 instead of 512 | 0.025 | 93.9% |
| Micro-batch 2048 | 0.023 | 93.7% |
| Flash attention off | 0.021 | 94.2% |
| **3-run average = noise floor** | **0.023** | **93.9%** |
| *Q8_0 vs BF16 (for comparison)* | *0.029* | *93.2%* |

llama.cpp is **deterministic** at identical settings. Drift is **reduction-order / batch-shape**, not RNG. "Above the noise floor" column = raw KLD − 0.023.

**Assumption called out by the author:** floor measured on 3090, quants on PRO 6000. He treats it as portable; SGLang official-weights check on the 6000 points the same way.

**Official-weights cross-engine.** Alibaba BF16 safetensors in SGLang (`--qsa-indexer-dtype bfloat16`, bf16 KV and SSM state). llama.cpp BF16 agrees on **92.0%** of top tokens; llama.cpp Q8_0 on **91.7%**. Q8 is as close to the official model as llama.cpp's own BF16. Disagreements are near-ties: median top-two margin **0.19 nats** vs **1.50 nats** overall; **20.6%** of positions have top-two margin < 0.5 nats.

**162 checks.** Same set used across Bench Lab posts. Each prompt × 3 seeds (1–3). Code run against hidden tests; other answers have one exact value.

- **Easy 90:** 12 coding (merge intervals, roman, palindrome, top-k, duration parse, first index, spiral, RPN, anagrams, next perm, islands, shortest path) + 12 logic/arithmetic + 6 planted facts in ~85k and ~128k docs at 10/50/90%.
- **Harder 72:** 12 algorithms (regex, expr calc, min window, inversions in 200k, topo, skyline, hist rectangle, sudoku, roman, 2-D rain, text justify, atom count) + 12 counting/number-theory.

Easy set is near-saturated. Author: **gaps of 1–5 checks are inside run-to-run spread** at temp 0.6. **One pass per version.**

**Pagodas.** omp, thinking high, no time limit, each model opens its own screenshots (Unsloth F16 vision). **One build per version.** Author treats this as a coin flip, not a ranking.

**N-gram handling.** Table **never sits on GPU**. llama.cpp reads it lazily from drive. Host RAM 4–12 GiB. With free RAM ≥ table size it stays in page cache; otherwise SSD. Q8_0 with 41 GB n-gram kept at BF16 drifts **0.028**, same as plain Q8_0 → **not the n-gram table**. Stock Q8_0 already keeps sparse-attention indexer and router at full precision → **not those either**. Unsloth conversion vs official: engine-sized, same as a batch-size change.

**What it cost.** ~9 h of g7e.2xlarge at $3.36/h ≈ $30, ~$12 of that pagodas.

## 1.3 Full results table (from the post)

| Version | File (main + n-gram) | GPU, all on card | KLD vs BF16 | Above floor | Same top token | 162 checks |
|---|---|---|---|---|---|---|
| BF16 | 112.8 GB (71.8+41.0) | 65.9 GiB | reference | — | — | **155** |
| Q8_0 | 60.0 GB (38.2+21.8) | 35.8 GiB | 0.029 | **+0.006** | 93.2% | **156** |
| UD-Q6_K_XL | 52.3 GB (30.5+21.8) | 28.5 GiB | 0.031 | +0.008 | 92.8% | not run |
| UD-Q5_K_XL | 43.2 GB (27.8+15.4) | 26.4 GiB | 0.035 | +0.012 | 92.5% | not run |
| UD-Q4_K_XL | 36.2 GB (24.7+11.5) | 23.7 GiB | 0.046 | **+0.023** | 91.4% | **155** |
| UD-IQ4_XS | 32.0 GB (20.5+11.5) | 19.8 GiB | 0.067 | +0.044 | 90.0% | **151** |
| UD-IQ3_XXS | 28.7 GB (17.2+11.5) | 16.9 GiB | 0.094 | +0.071 | 87.5% | **154** |
| UD-Q2_K_XL | 27.7 GB (16.2+11.5) | 15.9 GiB | 0.116 | **+0.093** | 86.2% | **155** |

Pagoda look (author's own eyes, **not** a ranking): BF16 grandest; Q2 complete; Q8 tidy; **Q4 a stack of identical roofs with gaps**. Same Q4 file on Strata at home that morning built the most detailed pagoda of the day. One-build variance > precision variance.

Strata 0.2.26 on same UD-Q4_K_XL: 154/162 on 3090 vs llama.cpp 155.

**Author's own caveats (quote them, they are load-bearing):**
- One pass of the checks. 1–5 is noise.
- One pagoda per version.
- Unsloth files only. Plain `llama-quantize` Q4_K_M / Q2_K drift more (PR #33685).
- Q6/Q5 measured for drift and memory only.
- Speed incidental; rented 6000 not tuned.

## 1.4 Unsloth's own matrix (different metric, different conclusion)

[unsloth.ai/docs/models/qwen4](https://unsloth.ai/docs/models/qwen4): 300 questions × 4 samples, thinking on, GSM8K / MATH-500 / CRUXEval-O / MMLU-Pro. Mean KLD over **11 eval sets**. Engram on SSD, resident weights separate.

Selected rows (Unsloth, not Bench Lab):

| Quant | Resident w/ engram on disk | Mean KLD | Top-1 | Accuracy vs BF16 95.3% |
|---|---|---|---|---|
| UD-IQ1_S | 9.8 GB | 0.3008 | 80.10% | 89.6% (−5.8) |
| UD-IQ2_XS | 13.0 GB | 0.1616 | 85.42% | 93.8% (−1.6) |
| UD-Q2_K_XL | 16.2 GB | **0.0928** | 88.98% | 94.8% (−0.6) |
| UD-IQ3_XXS | 17.2 GB | 0.0760 | 89.96% | 94.8% (−0.5) |
| UD-IQ4_XS | 20.5 GB | 0.0532 | 91.83% | **95.2% (−0.1)** |
| UD-Q4_K_XL | 24.7 GB | **0.0375** | 93.20% | 95.0% (−0.3) |
| UD-Q8_K_XL | 40.5 GB | 0.0171 | 95.49% | 94.8% (−0.5) |

**KLD disagreement is real, not a bug.** Bench Lab Q4 KLD **0.046** vs Unsloth **0.0375**; Bench Lab Q2 **0.116** vs Unsloth **0.0928**. Different eval sets, different chunking, Bench Lab subtracts a 0.023 floor Unsloth does not. Unsloth accuracy is **aggregate** (exactly the trap Part 2 is about). Unsloth also reports BFCL v3 tool-calling where **UD-IQ2_XS 87.5% beats UD-Q8_K_XL 87.0%** — another flat-score, churn-hidden pattern.

Engram precision (Unsloth, KLD of UD-Q4_K_XL with swapped tables):

| Table | Size | Rel RMSE vs BF16 | Mean KLD w/ UD-Q4_K_XL |
|---|---|---|---|
| BF16 | 40.96 GB | 0 | 0.0352 |
| Q8_0 | 21.76 GB | 0.0053 | 0.0352 |
| Q5_1 | 15.36 GB | 0.0377 | 0.0358 |
| IQ4_NL (bundled in UD-IQ1..Q4) | 11.52 GB | 0.0758 | 0.0375 |

Q8_0 table vs IQ4_NL: **~6% KLD drop**. BF16 vs Q8_0: **no further gain**. Dropping UD-Q8_K_XL's table to IQ4_NL **raised mean KLD 33%**.

Small-quant loops: Unsloth found UD-IQ1_S / IQ1_M / IQ2_XXS loop; they auto-set `min_p=0.01`, `presence_penalty=1.5`.

## 1.5 llama.cpp PR #33685 — the control-tensor smoking gun

[ggml-org/llama.cpp#33685](https://github.com/ggml-org/llama.cpp/pull/33685) (fish2lab, 4 Dec 2026). Protect `ssm_beta`, `ssm_alpha`, `ple_conv1d` (unquantized, ~7.9 MB) and floor `hc_*` to **Q8_0**. WikiText-2 KLD on RTX PRO 6000 96 GB, Unsloth BF16 + imatrix, `-c 512 --chunks 40`:

| Quant | Variant | Size | Mean KLD | Same Top-1 |
|---|---|---|---|---|
| Q4_K_M | master | 33.59 GiB | **0.1025** | 87.64% |
| Q4_K_M | hc_ Q8_0 + ctrl BF16 | +164 MiB | **0.0944** | 88.03% |
| Q4_K_M | all those BF16 | +481 MiB | 0.0926 | 88.21% |
| Q2_K | master | 23.26 GiB | **0.9454** | **64.17%** |
| Q2_K | hc_ Q8_0 + ctrl BF16 | +246 MiB | **0.4581 (−51.5%)** | **74.32%** |
| Q2_K | all those BF16 | +564 MiB | 0.4572 | 74.46% |

This is why Unsloth UD-Q2_K_XL (KLD 0.093–0.116) crushes plain Q2_K (KLD 0.945). UD already keeps most control tensors at 8-bit+. **Hyper-connection mixers + GDN \(\beta/\alpha\) + PLE conv1d are the 2-bit cliff**, not the expert GEMMs.

Keeping `hc_*` at BF16 cost **−2.7% to −3.9% tg128** on A100 (685 MB extra read/token). Q8_0 floor of `hc_*` **improved** tg128 vs master (+0.3–2.1%) because quality recovery beat the extra bytes. `--pure` and `--tensor-type` still override.

ngxson (collaborator) asked for complete llama-bench / llama-perplexity; fish2lab posted the table above. PR not merged as of the page I fetched.

## 1.6 `@plotarmordev` (netrunner) quote-post and recovered replies

[plotarmordev/status/2129217980902867017](https://x.com/plotarmordev/status/2129217980902867017), 2026-12-05 14:15 UTC:

> FYI a November arXiv study on GB10 hardware, the same chip as DGX Spark, compared a 4-bit build against full precision answer by answer. The 4-bit build changed overall accuracy by only 6 questions, but 436 individual answers became worse.

This is **exactly** arXiv:2611.15671 (Part 2). He is quoting ironyaditya's 2-bit-same-score claim and injecting the flip-rate counter-argument.

Recovered replies (jina on that URL; original tweet 404 so this is **not** a complete thread):

- "ooh very interesting, will check other gpu as well then"
- A reply about **Selenite-Clear** now live for Qwen4-35B-A3B: "100% bit-exact lossless BF16 and faster than dense cuBLAS BF16 on every matrix class on NVIDIA Blackwell (up to 2.53x on fused MoE, 1.28x on lm_head). Our unified open source GLC codec is compatible with CUDA, Metal, HIP, and Vulkan." I did **not** independently verify Selenite-Clear numbers; treat as a claim in the thread.

I did **not** find Unsloth, llama.cpp, ik_llama.cpp, ExLlama, or vLLM **official accounts** posting in this specific thread. Related technical discussion lives in:

- [HF Qwen/Qwen4-35B-A3B#45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45) — 6–9% of BF16 generated tokens not rank-1 on re-score, **same on H100 and GB10**. GB10 greedy non-reproducibility: `persistent_topk` in QSA indexer on `sm_121`; replacing with `torch.topk` → 0/50 flips. Language mixing (EN/CJK in JA/DE/HU/PT/KO/RU/FR) is **model-level**, BF16 = FP8 = GGUF.
- [HF unsloth GGUF#10](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/10) — Daniel Han (Unsloth) re-ran German prompts on **BF16, Q8_0, UD-Q6, UD-Q4**; BF16 makes the same fact errors and typos. Q8_0 engram vs IQ4_NL does **not** fix mixing (Halbstein007: Chinese hits 1 → 3 → 7/45 when swapping to Q8_0 table). Russian: Latin-token mass 0.60% at Q4+BF16 engram vs 0.54% at IQ2_XXS — leak is in the model, 2-bit makes it a bit worse (12 vs 16 EN words / 1000 RU).
- [HF unsloth GGUF#16](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/16) — 100 real coding jobs, one run, temp 1.0: IQ1_M 60, **Q2_K_XL 71**, Q4_K_XL 59, Q8_K_XL 64. McNemar vs Q8 all p > 0.05. Q2 vs Q8: 21 exclusive wins / 14 exclusive losses. **This is the 436-worse pattern at n=100.**
- Bartowski GGUF card: Q8_0 Mean KLD 0.0287 / 93.2% top-1; Q4_K_M 0.0586 / 90.4%; Q2_K 0.2840 / 79.3% — **plain** quants, not UD. Computed-layout KLD vs standard-layout: Q4_K_M 0.0586 vs 0.0884.
- Atomic Chat self-quants: Q8_0 KLD 0.02451 / 94.36% top-1; AD-IQ2_XS 0.320 / 79.83%. Their UD-Q4_K_XL 0.04194 vs their AD-Q4-Quality 0.04030.

**ik_llama.cpp / ExLlama / vLLM in this thread:** no official replies retrieved. ik_llama.cpp has a full `build_qwen4exp.cpp` with PLE conv state carried across ubatches (casts `ple_conv1d` to F32 before the depthwise taps). vLLM has `Qwen4ExpPLELayer` + `ple_conv` / `ple_gate` ops. Neither posted in the recovered X fragment.

## 1.7 How to read Bench Lab vs the GB10 paper (the actual tension)

Ironyaditya measured **generative checks** at temp 0.6, n=162×3 seeds, one pass, and concluded 2-bit ≈ BF16. That experiment **cannot see** the 436-worse phenomenon: n is too small, scoring is pass/fail with a wide error budget, and sampling noise (a few checks) is the same order as the quant delta.

Plotarmordev's point is correct **and** does not falsify Bench Lab: on a **decision head** with 31k items, 4-bit is net-flat and item-hostile. On a **162-check coding/logic set** with thinking, Unsloth-protected 2-bit is net-flat and the pagoda is a coin flip. Both can be true. The lab implication: **stop shipping on net accuracy; ship on McNemar + KLD-above-floor + router Jaccard + GDN-state KL.**

---

# Part 2 — November GB10 paper and the silent-degradation literature

## 2.1 The exact paper plotarmordev cited

**Title:** *The Noise Floor of a Quantization Comparison: Engine, restart, batch and kernel drift, measured against 8-bit and 4-bit effects in two decision models*

**Authors:** Aleks Blagojevich, Trevor Sunderland (Level5). Contact `hello@level5.pro`.

**arXiv:** [2611.15671](https://arxiv.org/abs/2611.15671) v1, **11 Nov 2026**, cs.LG, CC BY 4.0. HTML: https://arxiv.org/html/2611.15671v1

**Hardware:** one NVIDIA **DGX Spark, GB10, 128 GB unified**, NGC vLLM 26.09 container, CUDA 13.4 forward-compat.

**Models:** Cloudflare **Clef-flash (9B)** and **Clef (27B)** decision models. Qwen3.5 hybrid: full attention every 4th layer, GDN in between (24/32 GDN layers on 9B, 48/64 on 27B). Joint schema head over a fixed option set. **Not Qwen4-35B.** Same GDN 3:1 motif.

**Formats / engines:**

| id | Format | Engine |
|---|---|---|
| ref | BF16 | transformers 5.16.1, PyTorch GDN fallback |
| bf16-srv | BF16 | vLLM 0.29.0+5013de39 |
| fp8 | FP8 W8A8 (llm-compressor) | vLLM |
| nvfp4 | NVFP4 W4A4 (llm-compressor) | vLLM |
| gguf-bf16 / q8_0 / q4_k_m | GGUF | llama.cpp b11671 (ba3c05f7, PR #29831) |

Every quantized build keeps **schema head, vision tower, norms, Gated DeltaNet gate projections in BF16**. llama.cpp quality runs: **single sequence**. vLLM: `max-num-seqs 16`. Prefix cache **off**.

**Tasks:** 12 public tasks, **31,275 questions**: BANKING77, CLINC150, ANLI R1–R3, ContractNLI, MMLU (5k), ARC-Challenge, BoolQ, RAGTruth, When2Call, SST-5. Decomposition unit: first 200 of each task = **2,400 records**. Full-set is all 31,275.

**Primary metric:** top-1 **flip rate**, plus mean TVD, max |Δp|, bit-identical share. 2,000 paired bootstrap, seed 20261015.

### Decomposition on 2,400 decisions (Table 4.1, copied)

Non-quantization sources move **0–0.92%**. Quantization inside one engine:

| Source | Clef-flash 9B | Clef 27B |
|---|---|---|
| llama.cpp restart BF16 | 0 / 100% bit-id | 0 / 100% |
| vLLM restart BF16 | 0 | 4 (0.17%) |
| vLLM restart FP8 | 5 (0.21%) | 0 |
| vLLM restart NVFP4 | **20 (0.83%)** | **22 (0.92%)** |
| engine BF16, transformers→llama.cpp | 6 (0.25%) | 16 (0.67%) |
| engine BF16, transformers→vLLM | 8 (0.33%) | 13 (0.54%) |
| batch 1→8 | 8 (0.33%) | 15 (0.62%) |
| GDN kernel fallback→fla | **10 (0.42%)** | **14 (0.58%)** |
| Q8_0 vs gguf-bf16 | 21 (0.88%) | 25 (1.04%) |
| FP8 vs bf16-srv | 51 (2.12%) | 39 (1.62%) |
| **Q4_K_M vs gguf-bf16** | **139 (5.79%)** | **84 (3.50%)** |
| **NVFP4 vs bf16-srv** | **139 (5.79%)** | **136 (5.67%)** |

**Pre-registered N1–N5** (written 2026-10-17, before looking at quant results):

- N1 "FP8 inside BF16 restart noise" — **failed**. FP8 +2.12 pp vs 0 restart flips.
- N2 "4-bit exceeds every non-quant source" — **held**, Bonferroni k=16.
- N3 "engine ≥ 8-bit" — **failed**. Engine is smaller.
- N4 GDN kernel selection nonzero and inside restart range — held.
- N5 llama.cpp BF16 bit-identical across restarts — held, 2400/2400 both models.

### The 6-vs-436 number (exploratory full-set)

From abstract + §1 + §4.4 start:

> Over the full 31,275 public questions, Clef's Q4_K_M build moves accuracy by a net six questions (−0.02 points [−0.20, +0.16]) while **436 of its decisions get worse** (exploratory).

On the 9B, Q4_K_M's **net 114 questions hid 527 that got worse**. NVFP4 costs Clef-flash **0.95 points** and Clef **0.65**. Full-set Clef Q4_K_M flip rate **3.20%** = 96.8% agreement, matching TurinTech's 96.9% on 2,000 typed decisions on a GB10.

Third-instance probe (Clef, 2026-11-03): NVFP4 restart floor is **4 or 22 flips depending which two instances you compare**. Two-state kernel-autotune story **fails** (third instance differs from both). Quantization effect against ref stays within **two flips** across three instances (FP8 33/33/33, NVFP4 137/139/137). Restarts shuffle **which near-ties flip**; the count is stable.

**Flips do not add.** Clef-flash FP8 vs ref = 47, vs bf16-srv = 51. Engine + quant cancel on some records, compound on others. Cross-engine quant comparisons are invalid.

HTML truncated in the fetch at the start of Table 4.4 (Clef-flash accuracy/Δmacro-F1). Worse/better/wrong-to-wrong split for every build is in that table; I did not recover the remaining numeric rows beyond the 436 / 527 figures stated in the abstract and intro. **Do not invent the rest of Table 4.4.**

## 2.2 Mechanics: why aggregate accuracy is flat while hundreds of answers die

This is **not** "the model is robust." It is **symmetric (or near-symmetric) flip cancellation** plus **margin shrinkage**.

**1. McNemar cancellation (Dutta et al. 2024, [arXiv:2407.09141](https://arxiv.org/abs/2407.09141) *Accuracy is Not All You Need*).** Let \(n_{10}\) = correct→wrong, \(n_{01}\) = wrong→correct. Net accuracy change = \((n_{01}-n_{10})/N\). Flip rate = \((n_{01}+n_{10}+n_{ww})/N\). For Clef Q4_K_M: net = 6, worse = 436 ⇒ roughly 430 compensating wins + some wrong-to-wrong. The score is a **signed residual of two large Poisson processes**. Bench Lab's 155 vs 155 is the same structure at n=162.

**2. Linear margin shrinkage (Wu, Dhiman, Koshiyama 2026, [arXiv:2608.06564](https://arxiv.org/abs/2608.06564)).** For a binary decision with pre-quant margin \(m\) and post-quant \(m'\):

\[
m' \approx c\, m + b
\]

Median \(c\): **0.86 at 4-bit, 0.33 at 3-bit, 0.00 at 2-bit**. Offset \(b\) is shared per decision type (tool-call vs safety vs MCQ). Quantization is **not additive Gaussian noise on logits**. It **contracts** the decision, then a type-specific bias picks the side. Predicted flip rates from \((c,b,\sigma)\) hit held-out cells to **median 1.0–1.7 pp**. Additive-noise models lose 378/378 damaged cells.

Consequence: items with \(|m| \lesssim |b|/(1-c)\) flip. Bench Lab's 20.6% of positions with top-two margin < 0.5 nats **are exactly this set**. Q8 sits on the noise floor because those near-ties already flip from batch shape.

**3. GDN kernel / state path (this paper + Shin 2026 [arXiv:2611.38968](https://arxiv.org/abs/2611.38968)).** transformers 5.16.1 picks GDN implementation by **whether `fla` imported**: hub kernel → fla 0.5.2 → PyTorch fallback, **silent**. Switching fallback→fla flipped 10–14 decisions at BF16. Shin: on Qwen3.5 GDN hybrids, **4-bit KV costs ≤0.03 nats; 4-bit recurrent state costs ~1 nat**. Mamba-2 hybrid's 4-bit state costs nothing — the **delta rule** is the amplifier. GSM8K 0.600 → 0.345 at 8-bit state unless error feedback is used. First layer is the sensitivity peak, not the decay half-life.

For Qwen4: 30 GDN layers, state in F32 in the official config (`mamba_ssm_dtype: float32`). Quantizing \(\alpha,\beta\) (the `ssm_alpha` / `ssm_beta` tensors PR #33685 protects) perturbs the Householder update. A relative error \(\delta\alpha\) at layer \(\ell\) scales the entire memory:

\[
S_t^{(\ell)} = S_0 \prod_{i=1}^{t} (\alpha_i+\delta\alpha_i)(I-\beta_i k_i k_i^\top) + \cdots
\]

Three GDN layers between QSA anchors ⇒ product of three noisy contractions before a softmax attention "reset." That is the 2-bit cliff in PR #33685 (KLD 0.945 → 0.458 when those tensors are rescued).

**4. MoE router boundary crossing.** Router logits are a 256-way softmax, top-8. A 4-bit expert GEMM that only perturbs the residual by \(\varepsilon\) can still flip the **next** layer's router if the 8th vs 9th expert margin is \(O(\varepsilon)\). Cascade: one router flip → different expert pair → different residual → different GDN \(\beta\) → different state → different QSA indexer top-k → different attention pattern → different answer. Aggregate PPL barely moves because most tokens are not on a margin. **Per-answer** coding/agent traces live on those margins.

**5. Hyper-connection mixer (`hc_*`).** Four residual streams, low-rank gated read/write, **no output_norm**. A Q2_K of the mixer reweights the four streams globally. That is a **basis change of the entire residual geometry**, not a local MSE. PR #33685: protecting it is worth 0.48 KLD at 2-bit.

**6. Calibration mismatch / outlier clipping.** NVFP4 on GB10 uses llm-compressor with task-train splits. Still 5.67% flips. Format-dependent vLLM restart floor (0/5/20 on 9B, 4/0/22 on 27B) says **autotune + FP4 GEMM selection** injects another near-tie lottery. vllm#62820: FlashInfer FP4 GEMM autotune changes temp-0 tokens of a 27B NVFP4 model.

**7. Error-budget masking (Jang et al. 2026, [arXiv:2607.27275](https://arxiv.org/abs/2607.27275)).** On τ²-bench agents, 4-bit is net-flat after multiple-comparison correction, but tool-name hallucination volume **×2.5** (+17.6 points/task). The 10-error budget absorbs it. Shrink budget to 2 errors → 17-point score gap appears **only** in the cell where quant added volume. Bench Lab's 162 checks have a similar wide budget (pass/fail, thinking on, temp 0.6).

**8. Engine arithmetic order.** Bench Lab: llama.cpp BF16 vs SGLang official = 8% top-token disagreement, same size as Q8 vs BF16. Lu & Ni 2026 ([arXiv:2611.12634](https://arxiv.org/abs/2611.12634)): vLLM reduction-order floor **0.17–0.22 nats/sequence**. Ronan 2026 ([arXiv:2612.01085](https://arxiv.org/abs/2612.01085)): on GB300 / RTX PRO 6000 / GB10 / RTX 5080, **request order** at greedy vLLM flips 3.66–4.55% of graded answers; warm restart same order is 0–0.013% on three of four GPUs (2.73% on 5080 from preemption). Batch-invariant kernels made PRO 6000, GB10, 5080 **byte-identical**; GB300 still compile-cache dependent.

## 2.3 Diagnostics that actually catch silent loss

| Diagnostic | What it sees | Floor to subtract | Qwen4-35B application |
|---|---|---|---|
| **Per-item McNemar / flip table** \(n_{10}, n_{01}, n_{ww}\) | Cancellation | Same-file resample at matched batch | 162-check is too small; need ≥2k items or 100-job coding with 5 seeds |
| **KLD − engine noise floor** | Distributional drift | 0.023 (Bench Lab, llama.cpp batch/FA) or 0.17–0.22 nats/seq (Lu-Ni vLLM) | Report **excess KLD**, not raw |
| **Top-k router Jaccard** | Expert-selection cascade | BF16 vs BF16 across batch | Per layer, top-8 set overlap; flag layers with J < 0.95 |
| **GDN state KL / Frobenius** \(\|S_t^q - S_t^{\text{fp}}\|_F / \|S_t^{\text{fp}}\|_F\) | Recurrent compounding | F32 state vs F32 state across kernels (fla vs torch) | After each block of 3 GDN, before QSA |
| **Indexer top-k overlap** | QSA pattern drift | persistent_topk vs torch.topk on sm_121 | 512-block sets |
| **Top-two margin histogram** | Near-tie mass | — | 20.6% < 0.5 nats is the flip fuel |
| **Long-horizon CoT divergence** | Reasoning-chain fork | Same seed, greedy | Token of first disagreement; CoT-BLEU / process traces |
| **Coding/reasoning tail fail rate** | Hard-item sensitivity | Truncation `finish_reason==length` must be separated (Ronan: 14/15 "fails" were length) | Inversions-in-200k, 2-D rain, atom count |
| **TVD of option head** (decision models) | Softmax shift without top-1 flip | restart TVD 0.001–0.007 | Not native on Qwen4 LM head; use top-20 logprob TVD |
| **Language-mix rate** | Tokenizer/engram pathology | BF16 baseline (already 4–10% DE/JA) | Do **not** attribute to quant unless excess over BF16 |
| **Bit-identical share** | Engine floor vs quant | llama.cpp 100% at matched settings; vLLM NVFP4 77–87% | If bit-id share collapses, you are measuring the engine |

**What does *not* catch it:** net accuracy, PPL, Unsloth's 95.0 vs 95.3, Bench Lab 155 vs 155, BFCL v3 at n=200.

---

# Part 3 — 35 first-principles inventions to kill 2–4-bit drift

Notation used everywhere:

- \(W_\ell\) layer-\(\ell\) weight, \(\widehat W_\ell\) quantized, \(\Delta W = W-\widehat W\)
- Hessian proxy \(H = \mathbb{E}[xx^\top]\) (GPTQ/LDLQ)
- Router scores \(r \in \mathbb{R}^{256}\), top-8 set \(\mathcal{E}(x)\)
- GDN state \(S_t \in \mathbb{R}^{h_v \times h_k}\)
- HC streams \(R \in \mathbb{R}^{T \times 4H}\)
- PLE table \(E \in \mathbb{R}^{N_{\text{ng}} \times H}\), \(N_{\text{ng}}\sim 10^7\)
- Hardware floor \(\eta_0 = 0.023\) nats (llama.cpp batch/FA on this model)
- QTIP 256-D trellis: BlockLDLQ tiles \(T_x \times T_y\), bitshift state \(L=16\)

Kill criterion for every idea: **excess KLD \(\mathrm{KL}(p_{\text{fp}}\|p_q)-\eta_0\)** and **McNemar \(n_{10}\)** on a pinned 512-item hard slice (harder 72 × 3 seeds + 100 coding jobs × 2 + 50 tool-call traces). If it does not move those, it is dead even if PPL looks pretty.

VRAM/tok/s numbers are **physics estimates** from bytes/token and the two bandwidths, not measured. Flag them as such.

---

## A. MoE router-flip and expert-selection cascades

### A1. Exact-router island + Hessian-weighted experts

**Mechanism.** Freeze router \(W_r\), shared-expert, and the pre-router RMS/HC-read in **BF16/FP8**. Quantize only routed `gate/up/down` with QTIP. LDLQ Hessian for expert \(e\) becomes router-aware:

\[
H^{(e)} = \mathbb{E}\big[xx^\top \cdot \mathbf{1}[e \in \mathcal{E}(x)] \cdot \sigma_e(x)^2\big]
\]

where \(\sigma_e\) is the softmax (or sigmoid-shared) gate. Rare experts get **more bits** via a Lagrangian bit-allocation \(\min \sum_e 2^{-2b_e}\|H^{(e)}\|_F\) s.t. \(\sum_e b_e \le B\).

**Why churn drops.** Router-set Jaccard is the cascade fuse. Keeping \(W_r\) exact keeps \(\mathcal{E}(x)\) identical until expert noise itself moves the next layer. Bench Lab already notes stock Q8 keeps the router full-prec; this extends that to 2-bit experts with a proper \(H^{(e)}\) instead of a uniform imatrix.

**Cost.** Router+shared+norms ≈ 0.3–0.5 GB extra vs uniform 2-bit. `sm_120`: <1% tok/s (decode is expert-bandwidth bound). `sm_121`: ~2% (273 GB/s, extra 0.5 GB is 1.8 ms if accidentally re-read; keep them in L2/pinned).

**1-day test.** EXL3 quant two ways: (i) Unsloth-like UD, (ii) router/shared/HC-read forced 16-bit + expert \(H^{(e)}\). Measure per-layer top-8 Jaccard vs BF16 on 4k tokens of coding+math. Kill if Jaccard@L40 does not rise ≥0.02 or excess KLD does not fall ≥0.01.

### A2. Multi-expert margin boosting (soft-top-k temperature during quant)

**Mechanism.** At calibration, replace hard top-8 with

\[
\pi_e = \mathrm{softmax}(r_e / \tau),\quad \tau\in[0.3,1]
\]

and train trellis codes against \(\sum_e \pi_e \|E_e x - \widehat E_e x\|^2\). At inference keep hard top-8. This is a **quantization-time** analog of label smoothing for the router: experts near the 8/9 cut get calibrated.

**Why churn drops.** The 8th vs 9th expert is where 4-bit flips live (Wu's \(c m + b\)). Calibrating both sides of the cut makes \(\Delta W\) orthogonal to the decision tangent.

**Cost.** Quant-time only. Zero infer VRAM/tok/s.

**1-day test.** Sweep \(\tau\in\{0.3,0.5,1.0,2.0\}\) on 256 calib sequences. Report Jaccard of \(\mathcal{E}_8\) vs BF16 and McNemar on When2Call-style tool choice if you have a schema head; else first-token tool-call vs prose on 200 Hermes traces.

### A3. Router-logit Jacobian trellis (output-sensitive QTIP)

**Mechanism.** Standard QTIP minimizes \(\mathrm{tr}(\Delta W H \Delta W^\top)\) with \(H=\mathbb{E}[xx^\top]\). Replace with the **Gauss-Newton of next-layer router KL**:

\[
J = \frac{\partial r_{\ell+1}}{\partial y_\ell},\quad
H_{\text{rout}} = \mathbb{E}\big[J^\top (\mathrm{diag}(\pi)-\pi\pi^\top) J\big]
\]

Run BlockLDLQ against \(H_{\text{rout}} + \lambda H_{\text{mse}}\).

**Why churn drops.** Directly penalizes expert-set TVD, the quantity that becomes a different answer 3 layers later.

**Cost.** Quant-time: one extra backward through router (tiny). Infer: 0.

**1-day test.** On 8 layers (one GDN triplet + QSA), compare excess KLD and router TVD vs vanilla QTIP 2.5 bpw.

### A4. Frozen 8th-expert shadow (anti-cascade latch)

**Mechanism.** Store, per layer, a 256-bit bloom or 8×uint8 of BF16's top-8 on a 4k-token calib sketch. At infer, if quantized top-8 Hamming distance ≥ 2 from the sketch's nearest neighbor **and** entropy of \(r\) > \(h_*\), **re-run that layer's router in FP8** (weights for router already FP8 in A1) and optionally pull the missing expert.

**Why churn drops.** Runtime fuse on the exact failure mode (set-edit distance ≥2).

**Cost.** Sketch ~40×32 KB = 1.3 MB. FP8 router already resident. Worst-case extra expert fetch: 1/256 of expert bank × trigger rate. If trigger 2% of tokens: `sm_120` −0.5% tok/s, `sm_121` −2%.

**1-day test.** Log Hamming(\(\mathcal{E}_q,\mathcal{E}_{\text{fp}}\)) on 10k tokens. If P(d≥2) < 0.5%, kill (no fuel). If ≥2%, enable latch and remeasure McNemar.

### A5. Shared-input `suh` + expert-out residual coupling (TensorFold EXL3 rule, elevated)

**Mechanism.** Lab already mandates **one `suh` per layer across all experts' gate/up** (`shared_gu_in`) or TensorFold skips `EXL3_PROMPT_MXFP8`. Extend: couple **down_proj** residual across experts that co-fire:

\[
\min_{\{Q_e\}} \mathbb{E}\Big\|\sum_{e\in\mathcal{E}} \sigma_e (W_e^{\text{down}} - Q_e) u_e\Big\|^2
\]

i.e. quantize the **mixture output**, not each expert independently. Trellis search on the sum.

**Why churn drops.** Independent expert MSE can align in the residual (all eight err in the same HC direction). Coupled objective kills that.

**Cost.** Quant-time harder (8-way). Infer 0 if `shared_gu_in` already on. **Do not** break `shared_gu_in` — that is a 1.6–2× prefill regression on `sm_120a`.

**1-day test.** A-B EXL3 with/without mixture-output LDLQ on 2 layers. Check residual cosine vs BF16 and excess KLD.

---

## B. End-to-end logit / KL / reasoning-chain-aware quantization

### B6. Output-KLD Hessian (beyond layer-local MSE)

**Mechanism.** Let \(z\) be final logits. Layer-\(\ell\) Gauss-Newton:

\[
H_\ell^{\text{KLD}} = \mathbb{E}\Big[ \Big(\frac{\partial z}{\partial W_\ell}\Big)^\top \big(\mathrm{diag}(p)-pp^\top\big) \frac{\partial z}{\partial W_\ell} \Big]
\]

Intractable at 35B. **Kronecker-factored** sketch: \(H_\ell \approx A_\ell \otimes B_\ell\) from 64 LoRA-scale probes (forward-mode JVP on 8 random output directions × 8 calib batches). Use \(A_\ell\otimes B_\ell\) as the QTIP Hessian.

**Why churn drops.** Layer-local MSE does not know a 2-bit error in GDN-out of layer 11 forks a CoT at token 400. Output-KLD Hessian does.

**Cost.** Quant-time: ~8 extra forwards. Infer 0.

**1-day test.** Compare WikiText KLD **and** first-disagreement token index on 32 GSM8K traces vs imatrix QTIP.

### B7. CoT-sensitive token weighting

**Mechanism.** Calib set = teacher-forced BF16 CoTs. Weight token \(t\) by

\[
w_t = 1 + \lambda \cdot \mathbf{1}[\text{fork}] \cdot \frac{1}{m_t+\varepsilon}
\]

where fork = top-two margin \(m_t < 0.5\) nats (Bench Lab's 20.6%) **or** token is in a tool-call / code-ident span. LDLQ uses \(\mathbb{E}[w_t xx^\top]\).

**Why churn drops.** Puts the bits on the 20.6% near-ties that become different answers, not on "the"/"of".

**Cost.** Quant-time. Infer 0.

**1-day test.** Build two imatrices: uniform WikiText vs w_t-weighted CoT. Same bpw EXL3. McNemar on harder-72.

### B8. Hard-question active calibration

**Mechanism.** Iterate: quantize → generate 200 hard items → keep the 40 with largest \(\mathrm{KL}(p_{\text{fp}}\|p_q)\) or a flip → add teacher-forced BF16 traces to calib → requant those layers. 3 rounds.

**Why churn drops.** Standard calib is FineWeb; Qwen4's failures are long-horizon code and multilingual near-ties. Active set matches the actual flip measure.

**Cost.** 3× quant of last 8 layers. Infer 0.

**1-day test.** Round 0 vs round 3 excess KLD and \(n_{10}\) on a **held-out** 40-item slice (do not reuse the active set — that would be cheating).

### B9. Jacobian-weighted trellis (QTIP path cost)

**Mechanism.** QTIP Viterbi minimizes \(\sum_i (w_i - \hat w_i)^2\). Replace path cost with

\[
\sum_i d_i (w_i-\hat w_i)^2,\quad d = \mathrm{diag}(L)^\circ 2
\]

from the LDL of \(H_\ell^{\text{KLD}}\) (B6) — this is CURVETQ's insight ([arXiv:2610.09212](https://arxiv.org/abs/2610.09212)) applied to **output** Hessian, not layer Hessian.

**Why churn drops.** Puts trellis branches on coordinates that actually move logits.

**Cost.** Quant-time. Infer 0 (same trellis decode).

**1-day test.** 2-bit EXL3, LDL-diag weights vs Euclidean. Excess KLD + router Jaccard.

### B10. Speculative KL gate during quant (draft-aware)

**Mechanism.** Qwen4 ships MTP. Quantize MTP head **after** the trunk, minimizing \(\mathrm{KL}(p_{\text{fp}}^{\text{draft}} \| p_q^{\text{draft}})\) **and** verify-accept rate vs BF16 trunk. If 2-bit trunk drops accept from 0.68 to 0.45 at n-max 2, up-precision the last GDN-out and lm_head until accept ≥ 0.62.

**Why churn drops.** MTP accept is a **free** probe of distributional fidelity at the exact tokens that matter for tok/s. A drift that kills accept is the same drift that kills answers.

**Cost.** Infer: MTP already there. Quant: extra lm_head/Q5.

**1-day test.** Unsloth already has accept 0.89/0.68/0.48 at n-max 1/2/3. Replicate on EXL3 2.5 bpw; if accept < 0.60 at n-max 2, the quant is not "same intelligence."

---

## C. Hybrid GDN / QSA boundary protection

### C11. F32 state, quantized maps (Shin-constraint)

**Mechanism.** Keep GDN recurrent state, conv state, `ssm_alpha/beta`, `dt`, `A` in **FP32**. Quantize only `in_proj`, `out_proj`. Shin 2026: 4-bit **state** ≈ 1 nat; 4-bit KV ≈ 0.03 nats. PR #33685 already proved `ssm_alpha/beta` are the 2-bit cliff.

**Why churn drops.** Stops \(\prod_t (\alpha+\delta\alpha)\) from walking the memory off the manifold before the QSA anchor.

**Cost.** State is tiny: ~60 MiB/sequence BF16-equivalent; F32 doubles to ~120 MiB. **Not** in the 16 GB weight budget. `sm_120` tok/s: ~0. `sm_121`: 120 MiB extra at 273 GB/s is 0.4 ms if streamed; it stays in unified memory, decode-neutral.

**1-day test.** EXL3 2-bit maps, F32 state vs F16 state vs Q8 state. Measure \(\|S_{t}^{\,q}-S_t^{\text{fp}}\|_F\) at t=512, 4k, 32k and excess KLD. Kill F16 if 32k state rel-error > 5× F32.

### C12. QSA-anchor reset (every `i%4==3`)

**Mechanism.** Before each QSA layer, **re-orthonormalize / clip** GDN state:

\[
S \leftarrow S \cdot \frac{\tau}{\max(\tau, \|S\|_F)}
\]

with \(\tau\) = BF16 median \(\|S\|_F\) per layer from calib. Optionally project onto the top-\(k\) SVD of calib states (k=32).

**Why churn drops.** Three GDN layers of 2-bit noise can explode or vanish the state; QSA then attends to garbage. A cheap F-norm clip is a Lyapunov reset.

**Cost.** One reduction per QSA layer (10×). `sm_120` <0.3% tok/s. `sm_121` <0.5%.

**1-day test.** 32k needle + excess KLD. If clip never fires (norm already in range), kill.

### C13. Dual-kernel GDN vote on high-entropy tokens

**Mechanism.** Paper 2611.15671: fla vs PyTorch fallback flips 10–14 decisions at BF16. At infer, if token entropy > \(h_*\) **or** router margin < \(\gamma\), run GDN block with **second kernel** (e.g. F32 accumulate) and blend:

\[
y = (1-\lambda) y_{\text{fast}} + \lambda y_{\text{acc}},\quad \lambda=\sigma(a(h-h_*))
\]

**Why churn drops.** Kernel-order noise is a proven 0.4–0.6% decision floor. Blend only where Wu's margin is thin.

**Cost.** Trigger 5% of tokens × 2× GDN compute. Decode is BW-bound so compute is free on `sm_120`; on `sm_121` GDN is still BW-bound (state + maps). Estimate −1–3% tok/s.

**1-day test.** Reproduce 2611.15671 kernel flip on Qwen4 GDN (fla vs torch) at BF16; if <5 flips/2k, skip. If ≥10, enable blend and remeasure.

### C14. Error-feedback across the 3-GDN chain (in-layer compensation)

**Mechanism.** Let \(\tilde y_\ell = \widehat W_\ell x\). Carry residual \(\rho_\ell = (W_\ell x - \tilde y_\ell)\) (low-rank, rank 8) into layer \(\ell+1\)'s GDN as a bias on \(v_t\):

\[
v_t \leftarrow v_t + U_{\ell+1} \rho_\ell
\]

\(U\) fit at quant-time by least squares on calib. This is **learned AdaRound across layers**, not within a GEMM.

**Why churn drops.** 2-bit error that would have accumulated in \(S_t\) is absorbed as a value write, which the delta rule can overwrite next token (`β≈1`).

**Cost.** Rank-8: \(8\times(H + h_v)\) per GDN layer ≈ 4 MB total. Decode +0.2%.

**1-day test.** Fit U on 256 seqs, freeze, measure 32k state error and harder-72 McNemar.

### C15. Indexer-exact QSA (protect the 512-block pick)

**Mechanism.** QSA quality is the indexer. HF#45: `persistent_topk` on `sm_121` made greedy **non-reproducible** (11–12/50). Keep indexer weights **FP8/BF16**, run top-k in F32, **disable persistent_topk on sm_121**. Optionally store indexer KV at FP8 (vLLM already has `--attention-config.indexer_kv_dtype fp8`).

**Why churn drops.** If the 512-block set differs, the whole QSA layer is a different function. This is the attention analog of router Jaccard.

**Cost.** Indexer is small (MQA 4Q+1K, dim 128). Bytes: tens of MB. tok/s: 0 on `sm_120`; on `sm_121` replacing persistent_topk with torch.topk may **cost a few % prefill**, worth it for bit-stability.

**1-day test.** 50 greedy items, two runs, sm_121: persistent_topk vs torch.topk. Must hit 0/50 (k3dani's result). Then 2-bit trunk + exact indexer vs 2-bit indexer: indexer Jaccard and McNemar.

---

## D. N-gram / PLE ultra-compression without semantic drift

### D16. Frequency-tiered PLE (already almost Unsloth; make it principled)

**Mechanism.** Hash-table rows are Zipf. Allocate bits:

\[
b(i) = b_{\min} + (b_{\max}-b_{\min})\frac{\log(1+f_i)}{\log(1+f_{\max})}
\]

with \(b_{\max}=8\) for top 1%, \(b_{\min}=3\) for tail. Product-quantize tail rows as \(e_i \approx C_1[a_i] + C_2[b_i]\) (two 16-entry codebooks × 128-D halves).

**Why churn drops.** Unsloth: IQ4_NL vs Q8_0 is +0.0023 KLD on Q4 trunk; BF16 vs Q8_0 is **zero**. So **tail rows are not the German/CJK leak** (that's the model). Remaining PLE drift is rare n-grams in code/idents. Tiering keeps those at 8-bit.

**Cost.** Average ~4.2 bpw on 20.5B params → ~11 GB (same as IQ4_NL) but with 8-bit head. SSD mmap unchanged. GPU: 0 (stays host).

**1-day test.** Swap `--ple` among IQ4_NL / Q8_0 / tiered. Measure (a) excess KLD, (b) German mix rate (must **not** claim a win if only (b) moves — BF16 already mixes), (c) code-ident exact-match on 20 tasks.

### D17. SVD+residual PLE

**Mechanism.** \(E = UV^\top + R\), \(U\in\mathbb{R}^{N\times r}\), \(V\in\mathbb{R}^{H\times r}\), \(r=64\). Store \(U,V\) in FP16 (64×(10M+2048)×2 B ≈ 1.28 GB) and QTIP-2-bit the residual \(R\) only on rows with \(\|R_i\| > \theta\).

**Why churn drops.** Global semantic subspace (the 64-D) stays exact; hash collision noise lives in \(R\) and can be 2-bit.

**Cost.** +1.28 GB host. Lookup: 1 GEMV r=64 + residual fetch. `sm_121` host BW is the same 273 GB/s shared; GEMV is noise vs the 11 GB table walk.

**1-day test.** Fit SVD on the BF16 table (one-time, ~30 min). Compare KLD vs IQ4_NL at equal host bytes.

### D18. Delta-coded PLE along n-gram lattice

**Mechanism.** Bigram row \(e_{ab}\) and trigram \(e_{abc}\) are not independent. Store

\[
e_{abc} = e_{ab} + \delta_{abc}
\]

and QTIP-quantize \(\delta\) (smaller dynamic range). Decode: 1 add.

**Why churn drops.** Lower \(\sigma\) on \(\delta\) at same bits (QTIP Gaussian MSE 0.069 at 2-bit 256-D vs scalar 0.118).

**Cost.** Decode +1 add/row. Host bytes −20–40% if \(\delta\) is 2-bit.

**1-day test.** Histogram \(\|\delta\|/\|\ e_{abc}\|\) on 1M rows. If median > 0.5, kill (not compressible). If < 0.2, build the codec.

### D19. Host-mmap prefetch with token-hash lookahead (TensorFold)

**Mechanism.** PLE hash is a function of last 2–3 token ids — **known before the layer runs**. Prefetch rows for the next 8 drafted MTP tokens into a 2 MB L2-resident cache. On `sm_120` use `cuda::memcpy_async`; on `sm_121` the table is already unified — just touch.

**Why churn drops.** Does not change math. Prevents SSD-induced **nondeterminism** (page-cache misses changing timing → vLLM-class autotune). Bench Lab's lazy read is correct for quality only if the bytes are bit-identical; prefetch makes that true under load.

**Cost.** 2 MB. tok/s: **gain** on SSD-backed 3090-class; on Spark unified, ~0.

**1-day test.** `perf stat` cache-misses on PLE lookups, 64k context, with/without prefetch. Quality must be bit-identical (llama.cpp already is).

### D20. PLE-gated residual (don't add a bad row)

**Mechanism.** PLE output is added to HC streams. If a 2-bit row is an outlier vs the FP8 running mean of recent PLE outputs (\(\|e-\bar e\| > \kappa \sigma\)), **skip the add** (or scale by \(\sigma/\|e-\bar e\|\)).

**Why churn drops.** A single corrupted rare-ngram row can rotate an HC stream (4-wide residual, no output_norm). Gating is a one-line Lyapunov.

**Cost.** Cheap. Risk: skipping a **real** rare n-gram (code ident). Tune \(\kappa\) so skip rate < 0.1%.

**1-day test.** Count skips on WikiText vs on source code. If code skip rate > 5× WikiText, \(\kappa\) is wrong.

---

## E. Tiny high-precision error-correction pathways

### E21. LoRA/SVD residual on 2–3 bit QTIP (SVDQ-style)

**Mechanism.** \(\widehat W = Q_{\text{2bit}} + U V^\top\), \(U\in\mathbb{R}^{m\times r}\), \(r=16\), \(U,V\) FP16. Fit by residual least squares after QTIP, **or** jointly (KLI-Quant / SVDQ). Keep r=16 only on: `out_proj` of GDN, QSA `o_proj`, `down_proj` of shared expert, `lm_head` (if not already 6-bit).

**Why churn drops.** Rank-16 captures the **outlier subspace** 2-bit cannot. lm_head outliers are exactly the multilingual mix / near-tie tokens.

**Cost.** Per protected matrix: 16×(in+out)×2 B. For the set above ≈ 80–150 MB. `sm_120` −1% tok/s (extra bytes). `sm_121` −4%.

**1-day test.** 2-bit EXL3 vs 2-bit+r16 on those tensors. Excess KLD and German-mix **excess over BF16** (not raw mix).

### E22. Activation-conditioned sparse outlier lanes

**Mechanism.** For each layer, store a sparse FP16 dictionary of \(k=32\) columns with largest calib \(|W_{:j}| \cdot \mathrm{std}(x_j)\). At infer:

\[
y = Q(W)x + W_{\mathcal{O}} x_{\mathcal{O}}
\]

**Why churn drops.** Classic SmoothQuant/AWQ insight; at 2-bit the outlier channel **is** the GDN \(\beta\) path. Combining with C11 (exact \(\beta\)) may make this redundant — test that.

**Cost.** 32×H×2 B × 40 ≈ 5 MB if only one matrix/layer; more if QKV. tok/s <1%.

**1-day test.** Ablate vs C11. If C11 already owns the gain, delete this.

### E23. Cross-layer error absorption (ℓ+1 eats ℓ)

**Mechanism.** After quantizing layer \(\ell\), record residual stream \(\rho_\ell(x)\) on calib. When LDLQ-ing \(\ell+1\), use

\[
\min \|W_{\ell+1}(x+\rho_\ell) - Q_{\ell+1}(x+\rho_\ell)\|_{H}
\]

i.e. **quantize \(\ell+1\) on the already-corrupted activations**. This is BRECQ/OmniQuant's block reconstruction, applied to GDN triplets as the block.

**Why churn drops.** Makes each QSA-anchored block a **closed reconstruction**, so GDN compounding is optimized, not assumed independent.

**Cost.** Quant-time. Infer 0.

**1-day test.** Block-reconstruct each 4-layer group (3 GDN + 1 QSA + MoE). Compare to layer-wise QTIP at 2.5 bpw.

### E24. HC-mixer as the compensation bus

**Mechanism.** Do **not** quantize `hc_*` below Q8 (PR #33685). Go further: **re-fit** the low-rank HC mixer after all other tensors are quantized, so the 4-stream read/write **cancels** residual bias:

\[
\min_{U,V} \mathbb{E}\| R_{\text{fp}} - \mathrm{HC}_{U,V}(R_q) \|^2
\]

**Why churn drops.** HC is the only place the architecture **already** mixes four streams. Using it as a 4-channel Wiener filter is free geometry.

**Cost.** Mixer is 687 MB BF16; stay at Q8 (PR's +164 MiB). Re-fit is quant-time.

**1-day test.** After a 2-bit trunk, refit HC 1 epoch on 128 seqs. Excess KLD. Must beat "just freeze HC at Q8."

### E25. lm_head FP8 + vocab-damped CJK (surgical)

**Mechanism.** Keep `lm_head` at FP8 (or Q6). Add a **decode-time** penalty \(\lambda\) on CJK/Latin ids when the last 8 tokens are in a Latin-script language (detected by unicode majority). This is **not** quantization; it is a prior. Only ship if BF16 itself mixes (it does).

**Why churn drops.** Does not reduce KLD to BF16 — **increases** it — but reduces **user-visible** mix. Flag as a product prior, not a quant win.

**Cost.** ~0. Negligible.

**1-day test.** Must report KLD **up** and mix rate **down**. If mix rate doesn't beat BF16+same penalty, kill.

---

## F. Inference-time anti-drift in TensorFold

### F26. Dual-precision speculative reject (BF16-draft / 2-bit-verify inverted)

**Mechanism.** Usual spec: small draft, big verify. Invert for quality: **2-bit generates**, **FP8/Q8 verifier checks top-1 on high-entropy tokens**. If disagree and verifier margin > 0.5 nats, take verifier token.

**Why churn drops.** Directly attacks Wu's flip set. Cheap because only ~20% of tokens have \(m<0.5\).

**Cost.** Extra FP8 lm_head+last-layer on 20% tokens. Need those tensors resident: +2–4 GB. `sm_120`: fits with Q2 trunk (15.9+4). `sm_121`: fits easily. tok/s: −10–20% if naive; with MTP already verifying, fold into the verify stream.

**1-day test.** Q2 generate, Q8 verify on tokens with entropy>1.5. Report (a) token override rate, (b) McNemar vs Q2-only and vs Q8-only. Success: \(n_{10}\) vs BF16 drops ≥30% vs Q2-only, tok/s ≥ 0.85× Q2.

### F27. Confidence-triggered precision escalation

**Mechanism.** Maintain a running fork-score \(f_t = \mathrm{sgm}(\kappa(0.5-m_t))\). If \(\sum_{t\in\text{window}} f_t > F_*\), **recompute last GDN triplet + MoE in Q8** for this token only, then resume 2-bit.

**Why churn drops.** Escalates only at CoT forks (the 436-worse events), not on easy tokens.

**Cost.** If 3% of tokens escalate and a triplet is ~8% of the net, +0.24% compute; BW: those Q8 maps must sit in RAM. On `sm_121` unified, mmap Q8 copies of 10 GDN/MoE layers ≈ 3 GB host, decode −3–6% when hot.

**1-day test.** Log \(f_t\) on BF16 vs Q2. If Q2's \(f_t\) bursts correlate with first-disagreement tokens, enable. Else kill.

### F28. Logit-space drift recalibration (temperature + bias)

**Mechanism.** Fit affine \(z_q' = a \odot z_q + b\) on calib to minimize \(\mathrm{KL}(p_{\text{fp}}\| \mathrm{softmax}(z_q'))\). \(a,b\in\mathbb{R}^{V}\) is too big; use **clustered** \(a_c, b_c\) on 4k SentencePiece clusters, or a rank-4 correction in hidden space before lm_head: \(h' = h + P(Q^\top h)\).

**Why churn drops.** Absorbs global overconfidence (2-bit often sharpens). Does not fix router cascades.

**Cost.** Rank-4: 4×2048×2×2 B ≈ 32 KB. tok/s 0.

**1-day test.** Fit on 8k tokens, eval excess KLD on held-out 8k. If drop < 0.005, kill.

### F29. Batch-invariant decode path (Ronan + Thinking Machines)

**Mechanism.** Force TensorFold decode to **batch-invariant kernels** (fixed reduction trees, no persistent_topk, no compile-cache autotune). llama.cpp already bit-identical (2611.15671 N5). vLLM/TensorFold on GB10 currently are not (Ronan: GB10 **is** byte-identical under batch-invariant; PRO 6000 too; GB300 is not).

**Why churn drops.** Removes the 0.8–0.9% NVFP4 restart floor from the quality number so you can **see** real 2-bit drift.

**Cost.** Ronan: batch-invariant made PRO 6000 / GB10 / 5080 byte-identical. tok/s: usually −5–15% vs autotuned; **pay it on eval**, maybe not on serve.

**1-day test.** `tools/exact.py` 6/6 on Qwen4 greedy, two process starts, sm_121. If not 6/6, you are measuring the engine.

### F30. Router-Jaccard runtime watchdog

**Mechanism.** Every N tokens, compute cheap BF16-router-on-current-x (router is tiny) vs the quantized path's \(\mathcal{E}\). If Jaccard < 0.75 for 3 consecutive layers, **trip** F27 escalation for the rest of the sequence.

**Why churn drops.** Detects cascade onset **before** the answer token.

**Cost.** BF16 router already in A1. +0.5% tok/s.

**1-day test.** Correlate watchdog trips with eventual McNemar flips on 200 jobs. If precision of trip→flip < 30%, kill (too many false alarms).

---

## G. Moonshots (information geometry, dynamics, Blackwell co-design)

### G31. Wasserstein-on-the-trellis (don't KL the weights)

**Mechanism.** QTIP Euclidean on Hadamard-rotated weights is MSE in an incoherent basis. Replace the leaf metric with a **sliced-Wasserstein** along the Hessian top eigenvectors:

\[
c(w,\hat w) = \sum_{k=1}^{K} \lambda_k \big(u_k^\top (w-\hat w)\big)^2
\]

\(K=8\) from \(H_\ell\). This is a 8-D Gaussian Wasserstein, computable in the Viterbi cost.

**Why churn drops.** Moves distortion onto the subspace that is **functionally** Euclidean for the layer map.

**Cost.** Quant-time ×1.2. Infer 0.

**1-day test.** 1 layer ablation, residual MSE vs output KL. If output KL doesn't beat Euclidean, kill.

### G32. GDN as a contractive dynamical system — spectral radius regularizer

**Mechanism.** The GDN map \(S\mapsto S(\alpha(I-\beta kk^\top))\) has Lipschitz \(\approx \alpha\). 2-bit \(\alpha\) can push spectral radius >1 on some tokens (state blow-up) or ≪1 (amnesia). At quant-time, add penalty

\[
\mathbb{E}\big[(\hat\alpha - \alpha)^2 \cdot \mathbf{1}[\alpha>0.9]\big]
\]

i.e. **protect the keep-gate more than the forget-gate**. Optionally decode \(\hat\alpha = \sigma(s \cdot \mathrm{dequant}(q) + b)\) with \(s,b\) fit so \(\mathbb{E}[\hat\alpha]=\mathbb{E}[\alpha]\).

**Why churn drops.** Long-horizon CoT is exactly "don't forget the binding." Shin's GSM8K collapse at 8-bit state is this.

**Cost.** 0 infer if we already keep \(\alpha\) F32 (C11). If we must quantize \(\alpha\), the affine recalib is 8 bytes/layer.

**1-day test.** Histogram \(\alpha\) vs \(\hat\alpha\) at 2-bit. If KS distance > 0.1 on \(\alpha>0.9\), apply affine, remeasure 32k needle.

### G33. Information bottleneck bit allocation (layerwise \(I(y;x)\) budget)

**Mechanism.** Estimate per-layer mutual information \(I(y_\ell; x_\ell)\) via MINE or a 2-layer critic on calib. Allocate bits \(b_\ell \propto I(y_\ell;x_\ell) \cdot \mathrm{sens}(\ell)\) with \(\mathrm{sens}\) = output-KLD Hessian trace. Constraint \(\sum b_\ell = B\).

**Why churn drops.** 2-bit uniform wastes bits on layers with low \(I\) (some MoE downs) and starves GDN-out / QSA / router.

**Cost.** Quant-time. Infer 0 (still a mixed EXL3 file).

**1-day test.** Compare uniform 3 bpw vs IB-allocated 3 bpw. Must report per-layer bpw table + excess KLD.

### G34. sm_120 / sm_121 dual-code QTIP (hardware-legal trellis)

**Mechanism.** QTIP's `1mad` / `3inst` / `quantlut_sym` codes have different instruction mixes. `sm_120` (discrete, 188 SMs, GDDR7) wants **LUT-heavy** decode hiding behind BW. `sm_121` (unified, 273 GB/s, fewer SMs) wants **compute-free LUT** even more, but TMA/L2 hints differ (GB10 unified-memory Triton bugs are documented). Emit **two trellis decoders** from the same codes: `decode_sm120` using `cp.async` + tensor-core dequant, `decode_sm121` using unified LD + 1MAD, **bit-identical reconstruction**.

CHALICE ([arXiv:2612.04850](https://arxiv.org/abs/2612.04850)) already optimizes NVFP4 codes+scales under a frozen quadratic; steal that verifier for QTIP tiles.

**Why churn drops.** Not a quality method until the two chips **disagree**. Ronan: default kernels already disagree across Blackwell parts. Bit-identical decode across sm_120/121 is the **lab invariant** for Qwen4.

**Cost.** Engineering. tok/s: the point is to **not** lose the 2.53× fused-MoE type wins.

**1-day test.** `tools/exact.py` 6/6 **cross-chip**: tokens from server1 sm_120 vs spark-1 sm_121, same EXL3 file, greedy. If fail, dump first differing layer.

### G35. Measure-preserving HC (Stiefel mixer)

**Mechanism.** Reparameterize HC read mixer as \(Q = \exp(\mathrm{skew}(A))\) (orthogonal 4×4 per channel group) so the 4-stream mix is **volume-preserving**. Quantize \(A\) (unconstrained) instead of \(Q\). Rounding \(A\) cannot collapse a stream to 0.

**Why churn drops.** Q2_K of an unconstrained mixer can zero a residual branch (the "stacked identical roofs" pagoda is a plausible HC-collapse artifact — **hypothesis, not measured**). Orthogonal mixers have no kernel.

**Cost.** 4×4 exp per group: trivial. Mixer storage same.

**1-day test.** Check BF16 HC mixer singular values. If already ≈1, the geometry is already orthogonal and this is wasted. If \(\sigma_{\min}/\sigma_{\max} < 0.3\), implement.

### G36. Path-integral / influence-function bit insurance

**Mechanism.** For each calib sequence, compute influence of layer-\(\ell\) residual on **final answer token** via a single reverse-mode through the CoT (stop-gradient all but the answer span). Bits follow

\[
b_\ell \propto \mathbb{E}\big[\|\nabla_{y_\ell} \log p(a_{\text{ans}})\|^2\big]
\]

This is TracIn/influence for PTQ.

**Why churn drops.** Puts precision on layers that actually move the answer, not the thinking filler.

**Cost.** Quant-time, one backward per CoT.

**1-day test.** 64 CoTs, rank layers by influence. If GDN-out and router dominate (predicted), allocate +1 bit there, −1 bit on early expert downs. McNemar.

### G37. NVFP4×QTIP hybrid on native Blackwell tensor cores

**Mechanism.** Maps that **hit tensor cores** (expert GEMMs, QSA QKV) as **NVFP4** (hardware, 4-bit, `sm_120`/`sm_121` native). Control / GDN-gates / HC / indexer / PLE-conv as **QTIP-8 or BF16**. Do **not** NVFP4 the GDN state (Shin). Kozyrev & Maiboroda 2026 found GDN **gates least sensitive** on Qwen3.8-27B NVFP4 — **opposite** of PR #33685's `ssm_alpha/beta` finding on Qwen4. Resolve that contradiction empirically before copying their "quantize the gates" recipe.

**Why churn drops.** Uses the chip's 4-bit MMA where the architecture is MSE-robust (fat expert GEMMs), keeps dynamical parameters in high prec.

**Cost.** NVFP4 experts: big tok/s win on `sm_120` (tensor cores). On `sm_121` NVFP4 is native too but BW still 273 GB/s — **~2× bytes vs 2-bit QTIP**, so Spark may **lose** tok/s vs EXL3-2.5. Pick per chip.

**1-day test.** Three builds: EXL3-2.5 all; NVFP4 experts + exact controls; uniform NVFP4. Excess KLD, Jaccard, tok/s on both chips. Kill uniform NVFP4 if \(n_{10}\) > exact-control build by ≥2×.

### G38. SelfQuant loop with flip-rate as the accept predicate

**Mechanism.** SelfQuant ([arXiv:2611.40586](https://arxiv.org/abs/2611.40586)) already lets the BF16 model write mixed-precision configs scored by KL on its own traces. **Change the accept predicate** from KL to

\[
\mathcal{L} = \underbrace{\mathrm{KL}-\eta_0}_{\text{excess}} + \mu \cdot \frac{n_{10}}{N} + \nu \cdot (1-\bar J_{\text{router}})
\]

Reject any generation that does not beat the incumbent on \(\mathcal{L}\).

**Why churn drops.** Optimizes the actual shipping metric.

**Cost.** 8 sessions × eval. Human/agent day, not a kernel.

**1-day test.** One generation, 8 candidates, score \(\mathcal{L}\) on 256 traces + 100 McNemar items. If no candidate beats UD-Q4_K_XL on \(\mathcal{L}\), the search space is too weak (need A1+C11 as the seed, not uniform 4-bit).

---

# Synthesis — what to actually run on TensorFold this week

**Facts that survived contact with sources:**

1. Unsloth-protected **2-bit can match 162-check net score** (Bench Lab 155=155) and Unsloth 300-Q accuracy within 0.6 pp. That is **net**.
2. The same class of 4-bit, on a **decision head**, on **GB10**, is net −6 questions and **436 worse** (2611.15671). Coding n=100 already shows 21 vs 14 exclusive flips (HF#16).
3. Hardware/engine floor on this model is **0.023 KLD / 6% top-token** from batch/FA, and **8% top-token** llama.cpp vs SGLang. Q8 is inside that. **Real quant starts at 4-bit excess +0.023.**
4. The 2-bit **cliff** for **unprotected** GGUF is `hc_*` + `ssm_alpha/beta` + `ple_conv1d` (KLD 0.945→0.458).
5. PLE table IQ4_NL vs Q8 is a 6% KLD tax; BF16 table is wasted. Language mix is **the checkpoint**, not the table.
6. GDN **state** is the long-horizon bomb (Shin: 1 nat at 4-bit state). QSA indexer `persistent_topk` is the sm_121 greedy bomb.
7. Spark (273 GB/s) and PRO 6000 (~1.5 TB/s) want **different** 4-bit formats: NVFP4 can win on `sm_120` tensor cores and lose on `sm_121` vs 2.5-bit QTIP.

**Do-not-ship rule for this lab.** A Qwen4 quant is not a candidate until:

- excess KLD = \(\mathrm{KL}-\eta_0\) with \(\eta_0\) re-measured **on the same engine+chip** (do not reuse 0.023 from 3090 llama.cpp when serving EXL3 on Spark)
- McNemar table on ≥500 paired items, greedy **and** thinking-high
- per-layer router Jaccard, GDN-state rel-error at 512 and 32k, indexer overlap
- `tools/exact.py` 6/6 across two process starts (F29)
- sm_120 vs sm_121 token SHA on a 2k greedy slice (G34)

**Highest expected-value 1-day stack (Ponytail: smallest that could actually move \(n_{10}\)):**

1. C11 + PR#33685 controls (F32 GDN state/α/β, Q8 HC, exact indexer, exact router) on a 2.5 bpw EXL3 trunk  
2. B7 CoT-weighted Hessian  
3. E23 block-reconstruct each 3-GDN+QSA group  
4. F29 batch-invariant eval  
5. Measure \(\mathcal{L}\) from G38  

If that stack does not beat UD-Q4_K_XL on excess KLD **and** \(n_{10}\), the remaining juice is not in the expert GEMMs.

---

## Source list (opened)

| Source | URL | Status |
|---|---|---|
| Bench Lab post | https://benchlab.ironyaditya.xyz/posts/2026-12-05-qwen4-35b-quants-noise-floor/ | full |
| Bench Lab index | https://benchlab.ironyaditya.xyz | full |
| Original X post | https://x.com/0xironyAditya/status/2129154563379085795 | **404** |
| plotarmordev quote | https://x.com/plotarmordev/status/2129217980902867017 | text + partial replies |
| arXiv 2611.15671 | https://arxiv.org/abs/2611.15671 · html v1 | full through §4.4 start; Table 4.4 body truncated |
| llama.cpp PR 33685 | https://github.com/ggml-org/llama.cpp/pull/33685 | full |
| Unsloth Qwen4 docs | https://unsloth.ai/docs/models/qwen4 | full (BFCL table truncated mid-row) |
| HF Qwen disc. 45 | https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45 | full |
| HF Unsloth disc. 10 | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/10 | full |
| HF Unsloth disc. 16 | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/16 | full |
| Dutta et al. 2024 | arXiv:2407.09141 | via 2611.15671 + search |
| Wu et al. 2026 | arXiv:2608.06564 | via html/search |
| Shin 2026 | arXiv:2611.38968 | abstract |
| Lu & Ni 2026 | arXiv:2611.12634 | via 2611.15671 |
| Ronan 2026 | arXiv:2612.01085 | via search |
| Jang et al. 2026 | arXiv:2607.27275 | abstract/html |
| QTIP | arXiv:2406.11235 | abs + snippets |
| Gated DeltaNet | arXiv:2412.06464 | abs + eqn (8) |
| CURVETQ | arXiv:2610.09212 | abs |
| CHALICE | arXiv:2612.04850 | abs |
| SelfQuant | arXiv:2611.40586 | abs |
| Thai summary of 2611.15671 | https://data-espresso.com/dgx-spark-quantization-decision-flips/ | corroborates 436 / 6 |

**Not independently opened (do not treat as verified):** remaining rows of 2611.15671 Table 4.4; full X reply graph; Unsloth BFCL remainder after the truncated `UD-Q2_K_XL` row; Selenite-Clear speed claims; ik_llama.cpp / ExLlama official posts in that X thread (none found).
