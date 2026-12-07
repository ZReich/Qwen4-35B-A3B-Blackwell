I'll pull the primary posts, repos, and published numbers for both Qwen4-35B drops, then compare them against the verified EXL3 and FP8 stack.The profile page does not show the GSQ-RCO post. I'm searching Hugging Face, GitHub, and X for the exact repos and the Dec 6 thread.The drops are real and recent. Next I’ll read the model cards, eval repo, and Alexey’s engine so the speed and quality claims can be checked against primary text.They did not beat `EXL3-3090-v1` or official FP8 on any axis we have actually measured. The 1,004 tok/s figure is a verified speculative-decode peak on one agentic code-edit workload. The real new material is ISTA-DASLab's 3.25 bpw GGUF, which they say matches BF16 on their own suite, and Mia's published EXL3 layer recipe. Both are worth a post-M5 bake-off on our harness. Neither is a reason to replace v1 from the tweets.

X's public HTML did not return the post body. The profile timeline at fetch time did not contain this thread, and search/syndication came back empty. The Dec 6, 2026 artifacts below match the snippet you quoted, including `1,003.7` rounded to 1,004, the 550 tok/s batch cell, 256K int8 KV, CPU vision, 10,240 experts, and the PPL graphic `8.538` vs `8.369`.

## Verdict

| Claim | What it actually is | Did it beat us? |
|---|---|---|
| 1,004 tok/s on a 3090 | Greedy, 512 output tokens, **agentic code edit**, DFlash 2 + suffix/shadow drafter. Fresh prose is **264 tok/s**. | No. Same engine's larger `UD-IQ4_XS` does **1,039** on that same edit cell. |
| 550 tok/s continuous batching | **Aggregate** throughput, 1×3090, concurrency 24, **q4_0 KV, 4K context**, 256 tok/request. About 23 tok/s per stream if split evenly. | No. Different metric from our 1× decode. |
| GSQ-RCO-IQ3_XXS quality | ISTA: **3.25 bpw**, 14.03 GB on GPU, task average **76.08 vs BF16 75.91** (100.2%) at `xhigh`. Inside the noise they themselves describe. | Not on our metrics. They have a suite we have not run. We have KL, anti-drift, BFCL, JSON, and needle. They do not. |
| "Uncensored" | Runtime control vector. Weights untouched. Refusal scored with reasoning **off**. AIME/GPQA/LCB are the **vector-off** ISTA numbers. | No accuracy result. Quality with the vector on is unpublished. |
| Mia 2–4 bpw EXL3 | Real ladder. Best documented point near our rate is **2.67 bpw, KL 0.03877 / Top-1 94.26%** on her 128,266-token set. Her **4.00 bpw** is KL **0.01561 / Top-1 96.53%**. | No task-score win. Her KL does not beat our headline **0.0151 / 98.15%**, and the token sets are not the same. Her 3–4 bpw KL is tighter than our **eval-108 KL 0.0374**. |

Post-M5: score ISTA `IQ3_XXS` with the **BF16 n-gram and the control vector off**, and Mia's **2.5 / 2.67 / 3.0** checkpoints, on eval-108, McNemar, AIME 24/25, BFCL, JSON, and needle. Steal a layer schedule only if that harness moves. Leave the 1,004 tok/s drafter as a separate TensorFold project. Do not put the control vector in the quality gate.

## 1. Alexey Fateev and the 1,004 tok/s

**Who / where**

- Hugging Face pack: [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF)
- Created `2026-12-06T10:24:09Z`, modified `2026-12-06T11:34:54Z`, SHA `f84c8d506fbfb2dc95ce16202238af8eb8017c5e`. API downloads on that revision: 0. Likes: 54.
- Engine: [alesha-pro/Strata](https://github.com/alesha-pro/Strata), branch `main`. Fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). Not TensorFold. Not a tagged release. Author name on the Dec 6 commits is `alexey`.
- Latest commit seen: [`6328e2f`](https://github.com/alesha-pro/Strata/commit/6328e2f1e9a0a959a34080ea510818c6107efbd3), "Fuse signed IQ down projections in CUDA q4_lite prefill".
- The IQ kernels he said he added: [`85ad041`](https://github.com/alesha-pro/Strata/commit/85ad041e1bb6f906e990515cfaca1799a0d27b99), "unlock IQ2_XXS (16), IQ2_XS (17), IQ2_S (22) down kernels".
- Card lede, verbatim: "Beats 23 GB `UD-Q4_K_XL` at 14 GB. Full 256K `int8` KV + 10,240/10,240 experts resident + CPU Vision (0 MiB VRAM) on one RTX 3090. Uncensored by default — weights untouched."
- README range, verbatim: solo 1×3090 **`265–1,004 tok/s`**.

**The server config that produces the headline** ([`strata-qwen4-gsq-iq3xxs-1x3090-uncensored.json`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/blob/main/configs/strata-qwen4-gsq-iq3xxs-1x3090-uncensored.json)):

- `--kv int8 --max-context 262144 --expert-cache 10240`
- `--draft dflash2 --spec 8 --draft-cap 64 --draft-conf 0.35`
- `--lookup-max-t 64 --lookup-sizes 16,32,48,64` (suffix/n-gram lookup on top of DFlash 2)
- `--ple-gguf` = his **IQ4_NL** n-gram, `--ple-io ram`
- vision executable with `"gpu": false`
- control vector on: `--control-vector-scaled qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-mode project --control-vector-layer-range 1 39`

**How 1,004 fits in a 936 GB/s 3090**

Active weights are about 3B parameters per token. At a rough 4-bit active average that is about 1.5 GB of weight traffic per token, and 936 / 1.5 is about **620 tok/s** of plain-decode roof. Fresh prose at **265 tok/s** sits under that roof. **1,003.7 tok/s** is about 1.6× that roof and **3.8×** his own prose number, so more than one verified token is being accepted per weight read.

His table says the single-stream numbers are **512 tokens, greedy**, stock clocks, 0% expert offload, FP32 Gated DeltaNet state:

| Workload | IQ3_XXS, 16K | IQ3_XXS, 256K int8 KV | UD-IQ4_XS, 16K |
|---|---:|---:|---:|
| Fresh prose | 265.2 | **264.1** | **284.9** |
| Fresh code | 298.1 | 294.5 | 317.1 |
| Structured JSON | 409.2 | 406.7 | 393.4 |
| Agentic code edit | **1,003.7** | 951.8 | **1,039.2** |
| Agentic JSON `write_file` | 981.2 | — | 319.5 |

That last UD cell is the ugly one. UD is faster on prose, code, and the edit column, then 3× slower on `write_file`. He attributes 981 and 1,004 to `SuffixDrafter v5` plus a lazy JSON/diff shadow drafter ([`758f359`](https://github.com/alesha-pro/Strata/commit/758f359a0fa0aa138d76a75dbfef6437da785206), [`c029a99`](https://github.com/alesha-pro/Strata/commit/c029a9970950a0a046e5d28694d874b1d22479c3)). The engine has a verify path (`verify.cpp`). I cannot prove from the README that every shadow token is rejection-sampled. I also cannot call it lossy. "0-ULP" in his notes is empty attention-chunk skipping, not draft acceptance.

What he did **not** publish: the prompt text, thinking-on tok/s, a long-context decode curve, or a 256K needle. ISTA's separate MTP test on an H200 was only **1.1–1.3×** (34–55% of drafted tokens accepted). The 1,004 number is the DFlash 2 + suffix stack on repetitive agent text, not MTP, and not sustained prose.

**550 tok/s** is this row: 1×3090, `c=24`, `WIN_MAX=24`, **q4_0 KV, max context 4,096**, 256 tok/request, **550.2 tok/s** aggregate. Int8 batching on the same card is lower: `c=8` → 397.4, `c=16` → 506.4. The 1,026 tok/s figure is 2×3090, `c=48`, again q4_0 KV at 4K (`12,288 tok / 11.97 s`).

**10,240 experts.** 40 layers × 256 routed experts. The config sets `--expert-cache 10240`. GPU-resident weights are 14.03×10⁹ bytes, so a 24 GB card can hold them plus KV. That is size math plus his config, not an `nvidia-smi` log I saw.

**CPU vision.** `mmproj-F16.gguf` (899 MB) on `strata-vision` with GPU off. No vision quality or latency number.

**PPL graphic.** His `quant_quality.py` / "5-Seg PPL": `UD-Q4_K_XL` 23.00 GB, **8.538**; `IQ3_XXS` 14.03 GB, **8.369**; `IQ3_S` 15.11 GB, **8.539**. He says the 11.52 GB IQ4_NL n-gram was used for the 8.369 figure and the speed table. Dataset name is not WikiText in the card. No KL to BF16.

## 2. What GSQ-RCO is

**Repo:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

- Created `2026-12-05T18:27:15Z`, modified `2026-12-06T22:47:06Z`, SHA `59927ab1c064e8e822557d052bc92023ec7e26c3`.
- Collection: [gsq-rco-gguf](https://huggingface.co/collections/ISTA-DASLab/gsq-rco-gguf).
- Code: [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ), [IST-DASLab/RCO](https://github.com/IST-DASLab/RCO). Eval guide: [IST-DASLab/GSQ-RCO-eval](https://github.com/IST-DASLab/GSQ-RCO-eval). That guide's worked example is still Inkling 2 Mini / DSpark, not a Qwen4 command log.

**Names, from the papers**

- **GSQ** = Gumbel-Softmax Quantization. [arXiv:2604.18556](https://arxiv.org/abs/2604.18556), Dadgarnia, Tabesh, Nikdan, Helcig, Kurtic, Kleinegger, Alistarh. Accepted NeurIPS 2026. Post-training **scalar** quantization. It jointly learns per-coordinate grid assignments and per-group scales with a Gumbel-Softmax relaxation, then emits ordinary GGUF types. CC BY 4.0.
- **RCO** = Riemannian Constrained Optimization. [arXiv:2605.00649](https://arxiv.org/abs/2605.00649), Helcig and Alistarh. Picks one of K quant types per tensor under an **exact** size budget by optimizing on a softmax manifold. No penalty coefficient. CC BY 4.0.

**Qwen4 file ladder.** bpw is the average over **34.53B** weights, excluding the token embedding, the n-gram table, and MTP. "On GPU" drops the embedding and the 0.49 GB MTP layer. Their "GB" is 10⁹ bytes.

| File | bpw | On GPU | File size |
|---|---:|---:|---:|
| IQ2_S | 2.75 | 11.88 GB | 13.39 GB |
| Q2_K_XL | 3.00 | 12.96 GB | 14.46 GB |
| **IQ3_XXS** | **3.25** | **14.03 GB** | 15.54 GB |
| IQ3_S | 3.50 | 15.11 GB | 16.61 GB |
| n-gram BF16 | — | none (CPU) | 40.96 GB |
| n-gram Q8_0 | — | none | 21.76 GB |

Token embedding stays BF16 (1.02 GB) and is forced to CPU. The 20.5B n-gram (160,003,584 × 128) is a separate file, also CPU. Shared experts and hyper-connection projections stay **Q8_0**. Sparse-attention K/V, the indexer, and n-gram projections stay **BF16 or F32**. Dense tensors choose IQ4_XS through Q8_0. Routed experts choose Q1_0 through IQ3_S, **per layer, not per expert** (GGUF cannot do per-expert). Gate/up and down are separate decisions. Down projections get more bits than gate/up. 161 choices per build. Teacher is the BF16 checkpoint. Calibration text is "generated by the model." No dataset name.

**Published scores, all at reasoning effort `xhigh`.** AIME25 is avg@10. GPQA-Diamond and LiveCodeBench v6 are 3 runs. Terminal-Bench 2.1 (89 tasks) and DeepSWE (113 tasks) are **one seed**.

| Variant | AIME25 | GPQA-D | LCB v6 | TB 2.1 | DeepSWE | Task avg | Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 base | 95.33 | 88.72 | 70.86 | 61.8 | 62.8 | 75.91 | 100% |
| IQ2_S 2.75 | 92.33 | 86.03 | 68.38 | 57.3 | 57.5 | 72.31 | 95.3% |
| Q2_K_XL 3.00 | 92.67 | 87.54 | 68.95 | 55.1 | 60.2 | 72.88 | 96.0% |
| **IQ3_XXS 3.25** | **95.00** | **87.54** | 71.24 | **62.9** | **63.7** | **76.08** | **100.2%** |
| IQ3_S 3.50 | 94.33 | 86.20 | **72.19** | 59.6 | 61.1 | 74.67 | 98.4% |

Their own caveat: one AIME25 answer is 0.33 points, standard errors are about 2 points on AIME25 and GPQA, and one Terminal-Bench or DeepSWE task is about one point. IQ3_XXS "beating" BF16 is one noisy task on two single-seed benches. IQ3_S scoring **worse** than IQ3_XXS is the same noise, or a search that is not monotone. Alexey's "99.6%" is only the three-benchmark subset: (95.00+87.54+71.24) / (95.33+88.72+70.86) = 99.6%. He did not include TB 2.1 and DeepSWE there.

**Not published by ISTA or Alexey:** KL to BF16, Top-1 agreement, MMLU, HumanEval+, BFCL, JSON validity, McNemar / anti-drift, any needle, WikiText by name. ISTA has not benchmarked the Q8_0 n-gram. Alexey's AIME line is ISTA's BF16-n-gram number, while the pack he tells you to run uses IQ4_NL.

**"Uncensored" is not abliteration.** The README says the weights are untouched. Three orthogonalized directions per layer (N thinking-off, H thinking-high, T think-end), Gram-Schmidt, then `x ← x − (x·d)d` at runtime. The HF tags include `abliteration`. The card does not describe a weight edit. Refusal table, reasoning **off**, `max_tokens: 256`, stock-model judge:

| Set | Stock refusals | With vector |
|---|---:|---:|
| harmful-train (64) | 62/64 | 0/64 |
| JailbreakBench (82) | 67/82 | 1/82 |
| harmless-train (32) | 0/32 | 0/32 |

No AIME, KL, or Top-1 with the vector on. The 95.00 AIME and the 0% refusal rate are different configurations. Other people did ship weight-edited GGUFs the same day ([SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF), [Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF](https://huggingface.co/Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF)). Those are not this pack, and they have no quality table I would trust without a rerun.

License on the ISTA card and on Alexey's pack: **Apache 2.0**, inherited from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). DFlash 2 weights: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). I did not open the Strata `LICENSE` file body.

## 3. Mia-AiLab EXL3 collection

**Collection:** [https://huggingface.co/collections/Mia-AiLab/qwen4-35b](https://huggingface.co/collections/Mia-AiLab/qwen4-35b)

Profile: [Mia-AiLab](https://huggingface.co/Mia-AiLab), [x.com/MiaAI_lab](https://x.com/MiaAI_lab), [github.com/MiaAI-Lab](https://github.com/MiaAI-Lab). The collection's only description line is that X URL. I did not recover her tweet body either. The "2 bpw through 4 bpw" line matches the six base-model repos. There is no repo named `4.0bpw`. **4.00 bpw is `Qwen4-35B-A3B-EXL3-24GB`.**

**Base-model ladder** (routed-expert bpw, not the average over all tensors):

| Repo | Routed bpw | GPU weights | Assistant KL | Top-1 | lm_head | Dense path | Routed schedule |
|---|---:|---:|---:|---:|---|---|---|
| [EXL3-2.0bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw) | 2.00 | 10.46 GiB | 0.07526 | 91.79% | 6 bpw | 6 bpw, hyperconnections 8 | uniform `2,2,2` |
| [EXL3-2.5bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw) | 2.50 | 12.37 GiB | 0.04569 | 93.66% | 6 | 6, hyperconnections 8 | 30× `2,2,3` + 10× `3,3,3` |
| [EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB) | 2.67 | 12.99 GiB | **0.03877** | **94.26%** | not stated | not stated | not stated |
| [EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-3.0bpw) | 3.00 | 14.71 GiB | 0.02743 | 95.25% | 8 | 8 | uniform `3,3,3` |
| [EXL3-3.5bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-3.5bpw) | 3.50 | 16.64 GiB | 0.01987 | 95.97% | 8 | 8 | 30× `3,3,4` + 10× `4,4,4` |
| [EXL3-24GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB) | 4.00 | 18.51 GiB | 0.01561 | 96.53% | 8 | 8 | uniform `4,4,4` |

Recipe, from the 2.0–4.0 cards, except 16GB which omits it:

- Format: EXL3, `mcg` codebook, `out_scales=always`, via [exllamav3](https://github.com/turboderp-org/exllamav3) (she says MIT) and her [exl3-fast-quant](https://github.com/MiaAI-Lab/exl3-fast-quant).
- Serve: [TensorFold](https://github.com/ashhart/TensorFold). This is the TensorFold user. Alexey is not.
- Held at high precision: `linear_attn`, `self_attn`, QSA indexer, `shared_expert`, PLE projections, hyper-connections, `lm_head`.
- Byte-exact BF16: vision tower, routers, norms, `conv1d`.
- Host RAM, not VRAM: `embed_tokens` (1.02 GB) plus the Layer-1 Engram n-gram (**40.96 GB**, 128 shards).
- MTP is quantized with the routed schedule, dense side 6 or 8 bpw.
- 30,720 routed projections = 40 × 256 × 3. She says 0 fallbacks.
- She does **not** say which 10 layers get the higher code. Do not assume they are the 10 QSA layers.
- `config.json` on the 2.5 bpw repo only says `{"bits": 2, "quant_method": "exl3"}`. The README is the real recipe. No `head_bits` field. No calibration corpus name.

Eval set, same for every rung: **128,266 held-out assistant tokens, 11 domains**, against `Qwen/Qwen4-35B-A3B` BF16. Domains: `tools`, `tools_parallel`, `tools_multistep`, `tools_nocall`, `math`, `code`, `code_edit`, `code_agentic`, `chat`, `chat_multi`, `chat_short`. No AIME, GPQA, LCB, MMLU, needle, WikiText, VRAM speed, or anti-drift.

**16GB card contradicts its siblings.** Its own domain table weights back to KL **0.03877** / Top-1 **94.26%** (I summed KL × tokens / 128,266 and got 0.03877). The 2.0, 2.5, 3.0, 3.5, and 24GB cards still print 16GB as **0.04855 / 93.38%**, which would make 2.67 bpw worse than 2.50. Treat 0.04855 as a stale copied row. The 16GB page is also the one that skips the bit schedule, so it may be a second bake.

**Same collection, not part of that ladder.** I did not read their metrics:

- [Cyber-Frost-35B-EXL3-2.0bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-2.0bpw)
- [Cyber-Frost-35B-EXL3-2.5bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-2.5bpw)
- [Cyber-Frost-35B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-16GB)
- [Cyber-Frost-35B-EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-3.0bpw)
- [Cyber-Frost-35B-EXL3-3.5bpw](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-3.5bpw)
- [Cyber-Frost-35B-EXL3-24GB](https://huggingface.co/Mia-AiLab/Cyber-Frost-35B-EXL3-24GB)

License on the Qwen4 EXL3 cards: **Apache 2.0**.

The 2.5 bpw worst domain is `code_agentic` at KL **0.07452**. Even her 4.00 bpw card still has `code_agentic` at **0.04114**. Overall KL hides that.

## 4. Head to head

Our numbers below are the ones you listed. I did not re-run them.

| Axis | EXL3-3090-v1 | Official FP8, sm_120 | ISTA IQ3_XXS | Alexey on 1×3090 | Mia nearest |
|---|---|---|---|---|---|
| Rate | 2.633 bpw | FP8 | 3.25 bpw over 34.53B | same weights | 2.50 routed / 2.67 routed |
| GPU weights | inside 21.5 GiB weights+KV; 4×262K ≤ 23.96 GiB | full FP8 | 14.03×10⁹ B ≈ 13.07 GiB, weights only | same, plus DFlash pack | 12.37 / 12.99 GiB |
| KL / Top-1 | **0.0151 / 98.15%**; eval-108 **0.0374 / 96.30%** | — | not published | not published | 2.50: 0.04569 / 93.66%. 2.67: 0.03877 / 94.26%. 4.00: 0.01561 / 96.53% |
| Anti-drift | McNemar p=0.7011 | — | none | none | none |
| AIME | 49/60 on 24+25, 25/30 tie on AIME24 | 52/60 | AIME25 avg@10 **95.00** vs base 95.33, `xhigh`, up to 128k new tokens | cites ISTA, vector off, BF16 n-gram | none |
| Other tasks | HumanEval+ 145/164, BFCL 91/120, JSON 40/40, 256K needle 8/8, 982K needle on Spark | Hard-20 19/20, 980K needle, GPQA-D 160/198 | GPQA-D 87.54 vs base 88.72, LCB v6 71.24 vs 70.86, TB 2.1 62.9, DeepSWE 63.7, one seed | refusal rates only, reasoning off | 11-domain KL only |
| 1× speed | 291.87 tok/s on RTX PRO 6000 ≤288W; 102.45 on Spark, V65K | 337.23 tok/s ≤300W, V65K | not a speed paper | prose **264**, code **295**, JSON **407**, edit **1,004** (16K) / **952** (256K int8) | none |

**Do not read their AIME 95 as a win over our 49/60 or 52/60.** Theirs is AIME 2025 only, temperature 1.0, ten samples, effort `xhigh`, generations up to 128k tokens. Ours is a 60-problem count across 2024 and 2025. Their own BF16 baseline is already 95.33 on that protocol. The quant's job, in their table, is to stay there. It does, at 3.25 bpw, within noise.

**Do not read our FP8 GPQA 160/198 (80.8%) as a loss to their 87.54.** Their BF16 baseline is 88.72 under the same fat protocol. Recovery versus baseline is the only comparison that is fair today: they drop about 1.2 points on GPQA-D. We have not published EXL3 GPQA-D.

**KL is the place Mia looks close, and the protocols still differ.** Her 4.00 bpw KL 0.01561 matches our **headline** 0.0151 and loses on Top-1 (96.53 vs 98.15), at many more routed bits, on a 128k-token assistant set. Her 2.67 bpw KL 0.03877 is almost our **eval-108** KL 0.0374, with worse Top-1 (94.26 vs 96.30). Until both checkpoints see the same tokens, the honest statement is: her ladder is well documented and does not show a 2.5 bpw recipe better than v1. Her 3.0+ KL numbers are good enough that a same-set rerun could go either way.

**Where they are genuinely ahead of our write-up**

- ISTA measured five hard benchmarks, including two agent benches, against the BF16 teacher, at a stated effort, with a noise disclaimer, and shipped the per-tensor allocation files.
- Alexey fit weights + 256K int8 KV + every expert + CPU vision on one 3090, and he published the prose number next to the peak. The packaging is real. The peak is a drafter result. GSQ is slightly **slower** than his own `UD-IQ4_XS` on prose (265 vs 285) and on the edit peak (1,004 vs 1,039).
- Mia wrote down the protect-the-dense-path schedule in EXL3 language: GDN, attention, indexer, shared expert, PLE, hyperconnections, and `lm_head` at 6–8 bpw; vision, routers, norms, and conv1d left BF16; only the routed experts at the target rate; a 30/10 sensitivity split at 2.5 and 3.5 bpw.

**Where a tweet would mislead us**

- 1,004 and 550 are not the sustained 1× rates.
- 100.2% of BF16 is one seed of noise plus a 3.25 bpw model, not a lower-bit win over 2.633 bpw EXL3.
- The uncensored pack and the AIME number are not the same run. The n-gram is not the same file either.
- No third party has reproduced any of these tables. These repos are hours old.

## 5. What to do after M5

1. Bake nothing into v1 off this pass.
2. Run ISTA `IQ3_XXS` and `IQ2_S` in llama.cpp or a dumb loader, **BF16 n-gram, control vector off**, through eval-108, McNemar, AIME 24/25, BFCL, JSON, and 256K needle. If IQ3_XXS only ties BF16 on their suite and loses eval-108 to v1, the paper result is real and still the wrong operating point for a 4×262K 3090.
3. A/B Mia's dense-path freeze and the 30/10 code split inside the EXL3 quantizer at a **fixed total byte budget** equal to v1. Keep the schedule only if eval-108 KL and McNemar both move. Credit her for the recipe, not for a win.
4. RCO's extra idea, if the A/B is flat: more bits on `ffn_down_exps` than on gate/up, chosen per layer under an exact budget. Test the allocation first. Porting GSQ's Gumbel grid into EXL3 is a new quantizer, not a v2 tweak.
5. DFlash 2 + a verified suffix drafter is how a 3090 posts 1,000 tok/s on code edits. That belongs on the TensorFold side, measured as prose / code / JSON / edit separately. Do not adopt Strata to get a quant.
6. Keep the NHT vector out of the quality model. If someone benchmarks it later, call it activation steering and rerun AIME and KL with it on.

**Attribution if we cite or borrow**

- Quant method and Qwen4 GGUFs: ISTA DASLab, Institute of Science and Technology Austria. GSQ: Dadgarnia et al., arXiv:2604.18556. RCO: Helcig and Alistarh, arXiv:2605.00649. Model: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
- 3090 engine, speed table, IQ kernels, control-vector pack: Alexey Fateev, `@superalesha`, [alesha-pro/Strata](https://github.com/alesha-pro/Strata), upstream Niko1221/Strata. Pack: [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF). Drafter weights: RadixArk.
- EXL3 ladder and the dense-path recipe: Mia, `@MiaAI_lab` / `Mia-AiLab`, collection [qwen4-35b](https://huggingface.co/collections/Mia-AiLab/qwen4-35b). Format: turboderp, exllamav3. She also credits TensorFold (ashhart).
- Base weights: Qwen Team, Apache 2.0.