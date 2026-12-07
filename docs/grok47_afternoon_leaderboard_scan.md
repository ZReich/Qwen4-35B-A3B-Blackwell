I'll scan public sources for Qwen4-35B-A3B recipes and 1× single-stream numbers through this afternoon, then rank them against the verified standings you listed.The public index is moving fast this afternoon. I'm pulling the repos and quant cards that actually publish 1× decode numbers, starting with DGX Spark NVFP4 and the Blackwell/4090 engines.Spark NVFP4 is already publishing 213 tok/s single-stream, and the public Blackwell README is behind the 22:25 lab table. Next I’ll pull TensorFold, Basalt, EXL3, and the afternoon commits so the ranking stays apples-to-apples.The 600W PRO 6000 and Spark NVFP4 cards are the real threats to a #1 claim. I’m checking Basalt, ik_llama, Unsloth, and the afternoon Mac/3090 blurbs so those rows stay sourced.The lab sheet is still ahead of the public README, and it is not the public 1× speed crown on either Blackwell board. The one material new line since 14:00 UTC is sojufx’s 6 December Spark remeasure: NVFP4 + DFlash2 prose **91 tok/s** and code **226 tok/s** at concurrency 1.

The public repo at https://github.com/ZReich/Qwen4-35B-A3B-Blackwell still shows the older certified table (PRO 6000 **300.14–300.47**, Spark **65.85**). The 22:25 UTC sheet (PRO 6000 **328.69–329.80**, Spark **68.33–69.05**) is not on that README. Rankings below use the 22:25 sheet as “ours” and label it lab-side.

Harness warning, applied in every table: a 4-prompt mean and a HumanEval line with ~6 accepted tokens per verify are not a 1024-token C1. Code rows are marked code. Aggregate multi-stream numbers are never placed in the 1× column.

## 1. What’s new since 14:00 UTC

**New speed number.** https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe was updated this afternoon. `--sleep-on-idle` is now the default, credited to Pett_K on X, and dated 6 December 2026. A full sparkDash run on the `fast` profile (RadixArk NVFP4 experts, dense layers MXFP8, DFlash2, ReplaySSM, 262K, one GB10) landed at:

| | 1× | 2× | 4× |
|---|---:|---:|---:|
| Code, sleep on | **226** | 378 | 598 |
| Prose, sleep on | **91** | 146 | 238 |
| Code, sleep off (same note) | 211 | 376 | 571 |
| Prose, sleep off | 96 | 137 | 220 |

The 5 December table on the same page is still **213.4** code / **89.8** prose at 1×. Treat 226 / 91 as the newer single run, not a replacement of the 3-run median (212.6–214.2 code, 86.3–100.1 prose).

**Touched today, no new 1× crown.** Hugging Face search sorted by recent update showed a wave of abliterated and uncensored GGUF mirrors in the last hour (`master-is-six`, `miaomiao1233`, `gbuzhf`, `tomngdev`, `WhiskyAKM` NVFP4-GGUF, `urakozz` DFlash2 W4A16 AutoRound, `esatapedico` NVFP4-MTP-GGUF, `wallawalla47` Infernix NVFP4). Grawnch’s Weave cards were touched about 40 minutes before this scan. The AIME table on https://huggingface.co/Grawnch/Qwen4-35B-A3B-2.88bpw-Weave has no run date, so it is not claimed as an afternoon result. `ildargiv/Qwen4-35B-A3B-Basalt-v100-sm70` was touched; the guessed GitHub README 404’d. No Basalt Spark 1× update turned up.

Repo blurbs pushed in the last hour, numbers taken from the README or the blurb only:

- https://github.com/node011/qwen4-mac — M4 Max 36 GB, oMLX + Splash, oQ4e + DFlash2, **~104 tok/s**, 262K, 18 GB RAM budget.
- https://github.com/blonestar/Qwen4-35B-A3B-Single-RTX-3090 — real 3090, llama.cpp b12969, UD-IQ4_XS MTP-2, **~190 tok/s** at 64K (22.5 GB), **~100** at 256K, **8 tok/s** at a 980K needle.
- https://github.com/Luke458/qwen4-35b-exl3-rdna4 — EXL3 16 GB on RX 9070 XT, **~80 tok/s** (blurb only).
- https://github.com/G0ldd1/ruby-gfx906 — **161 tok/s** on one MI50 (blurb only).
- tsarihan’s two Spark playbooks show “updated ~1 hour ago”; the measurements inside are dated 4–5 December.

**Still blocked.** TensorRT-LLM `1.4.0rc5` fails on `qwen4_moe`. Draft PR https://github.com/NVIDIA/TensorRT-LLM/pull/23389 (opened 2026-12-04) targets GB300 and RTX PRO 6000 and is not in that release. sojufx cites TensorFold https://github.com/ashhart/TensorFold/issues/6281 for missing stock CUDA shapes; the Spark TensorFold numbers below are patched community builds (robbert229 patches 0014–0017, keys/drowzeys, tonyd2wild `mxfp8-head-hc.diff`), not stock TensorFold.

**Not found this pass.** No new 1× from ik_llama.cpp, ExLlamaV3, ISTA-DASLab, Red Stapler, devopsfortunato, or aktor-lab. GitHub code search required a login. Unsloth’s GGUF card (https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) has Dynamic v3.1 sizes and no tok/s; the collection was updated 3 days ago. r/LocalLLaMA search was blocked. X itself was not readable; the Pett_K credit is secondhand inside the sojufx README.

Official quality reference, not a speed row: https://huggingface.co/Qwen/Qwen4-35B-A3B lists GPQA-Diamond **86.9**, Terminal-Bench 4.1 **21.2**, Long-Horizon Terminal Bench 2 **13**.

## 2. Leaderboards (1× first)

### Table A — `sm_120` discrete Blackwell

| Rank in its lane | Who | **1×** | Power | Precision | Draft | Context proven | Quality |
|---|---|---:|---|---|---|---|---|
| **#1 measured ≤300 W official FP8** | Ours, lab 22:25, `M-FP2-B5` `1c96900d2d`, flashnext + DFlash2 | **328.69–329.80** (1024-tok), **291.12–292.05** (256-tok), S1 **250.38** | **≤300.00 W** Max-Q, measured | Official FP8 | DFlash2 | **980K needle PASS**, 71.1 GiB, 250.2 W avg | Hard-20 **19/20**, 0 flips, memcheck 0 |
| Same lane, public README (stale) | https://github.com/ZReich/Qwen4-35B-A3B-Blackwell | **300.14–300.47** (1024), 282–285 (256) | ≤300 W | Official FP8 | DFlash2 | 980K needle | Hard-20 19/20 |
| Workstation FP8 headline | https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000 SGLang, 5 Dec | **T=0 non-think 417.8 med / 440.7 mean** (4 prompts). T=1.0 non-think **363.4 / 392.1**. Think T=0 **300.8 / 356.2** | Workstation Edition. **Watts not printed** (600 W SKU, not a Max-Q cap) | Official FP8, untouched | DFlash2, 8.42–8.57 ms/step | Needle **132.7K** only. Prefill **30.6–30.8k** | KLD **0** vs own FP8, top-1 100% |
| Workstation W4A8 | Same repo, SGLang Wave 4A | **T=0 603.3 med / 591.5 mean**. T=1.0 **502.6 / 537.1** | Same, watts not printed | NVFP4 W4A8 | DFlash2, ~6.0 ms/step | 132.7K needle, prefill **33.2k**. c=8 aggregate **1,454** (not 1×) | KLD **0.0488**, top-1 **93.46%** |
| Workstation single-stream engine | Same repo, `qwengine` on `ProCreations` W4A8 | **T=0 non-think 722.8 med / 761.0 mean**. Code-edit **1,014.8**. `coding-turn1` greedy **912.6** | Same | W4A8, ~0.034 KLD claimed | DFlash2, 4.165 ms/step | Needle **191.5K**, prefill **17.0–17.6k**, 49.1 GiB at 512K FP8 KV | Not lossless |

Secondary, our lab only: C2 **489.87**, C3 **557.23**, C8 **862.0**, prefill **13,102–13,486** (16K–32K) and **11,801** at 131K, agentic **625.5–635.3 / 723.8 JSON**.

**Where we rank.** Inside “official FP8, wattmeter ≤300 W, ~1M needle, Hard-20,” we are **#1, and alone**. Nobody else published a ≤300 W board reading.

We are **not #1 on raw published tok/s**. The workstation FP8 4-prompt mean is 441 vs our 329 C1, and qwengine’s 4-prompt mean is 761. Those are different tests: their mean is four sampled prompts, and code acceptance is high enough to print 900–1,100 tok/s on a single coding turn. Their own think-mode T=0 median on official FP8 is **300.8**, which sits on top of our 1024-token band. Until both sides run the same 1024-token C1 at a stated watt cap, the 441 and 761 figures are headlines, not a measured gap on our bench.

The gap that is real on the same chip family is **prefill: 13.5k vs 30.8k** on official FP8, and their longest FP8 needle is **132.7K vs our 980K**. Their README never prints watts, so none of those rows enter the ≤300 W lane.

### Table B — `sm_121` DGX Spark GB10

| Lane | Who | **1×** | Next to it | Draft | Context | Quality |
|---|---|---:|---|---|---|---|
| Fastest published prose 1× | sojufx `fast`, 6 Dec sparkDash | **prose 91** (5 Dec median **89.8**) | code **226** (5 Dec **213.4**). 4× code **598** | DFlash2 | **262K**, not 1M. Cold TTFT 1.90 s / 8K, 7.28 s / 32K | 313/488 vs 311/488 on their small graded set. Not Hard-20 |
| Fastest suite-mean | https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark `fast-plus` | ab_bench **78.22** | suite mean **125.5** (code 171.8, prose **83.7**, JSON 185.5). 4-user **166.4** | DFlash2 | 262K. 128K needle 3/3 | One-shot arithmetic **206/400** (stock ~237/400) |
| Head-only MXFP8 | tonyd2wild `head` | suite mean **99.5–101.2** | arithmetic **240/400** (tied with stock), top-1 **0.9923** | DFlash2 | 128K not in that row | Best near-lossless boost they published |
| Lossless NVFP4 | tonyd2wild lossless | ab_bench **59.73** | suite mean **96.7** (prose **58.9**, code 128) | DFlash2 | 262K, byte-identical to plain | Greedy matches plain |
| Official FP8, MXFP8 dense, not bit-exact | https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold and https://github.com/tsarihan/qwen4-35b-a3b-fp8-dgx-spark-gb10-playbook | **79.2** prose / **76.5** code (same prompt). Unique prompts **79–84** | 5-stream aggregate **307** prose (same prompt to every stream). Prefill **~3.9k**, **1.9k** averaged over 1.04M | MTP, not DFlash2 | 5/5 NIAH to 245K. 1M is **2/2** in **545 s** | GSM8K 292/300 vs 294/300 bf16 dense. Not our SHA bar |
| NVFP4 vLLM | https://github.com/LowKey88/Qwen4-35B-A3B-NVFP4-DGX-Spark v1.2 | **prose 68.5–71.3**, **code 83.5** | 4× **174**, 16× **397**. Prefill **6,580–6,839** | MTP 2→1 | 262K, **3.01M** KV pool | Model-card cite: LCB v6 78.5 vs BF16 77.2, GPQA-D 86.0 vs 86.9. Not remeasured in the recipe |
| **Our lab, bit-exact official FP8** | `M-FP2-B5` `510e67aec` | **68.33–69.05** climb_bench | Agentic **143.1 / 164.1 JSON**. Prefill **4,426–4,523** (16K–32K), **3,617** at 256K. C4 **197.2–199.0** is 4×1M, not a short-prompt C4 | DFlash2 | **5/5 needles to 982K** | Hard-20 **19/20**, BF16 SHA **6/6+6/6** |
| Stock official images, same Spark | tsarihan official-engines playbook | llama.cpp Q8 MTP1 **58.1**. vLLM FP8 MTP1 **47.5**. SGLang FP8 MTP1 **47.6** | vLLM knee is **786 tok/s at 128 streams** (throughput, not 1×). llama.cpp 1M needle **1,660 s**. SGLang **OOM at 1M** | MTP1 | vLLM 1M cold **370 s** (2,822 tok/s) | NIAH 5/5 to 245K |
| bf16-dense TensorFold FP8 | robbert229, MXFP8 off | **59.4** prose / **61.1** code | Prefill slightly higher than MXFP8 (~4.0–4.1k) | MTP | 200K needle found | Closer to checkpoint bits |

**Where we rank today.** On bit-exact official FP8, the 68–69 climb is **#1**. The next clean FP8 numbers are llama.cpp Q8 at 58 and robbert229’s bf16-dense MTP path at 59–61. The public README’s 65.85 still leads that lane.

On any-quant 1× we are **not #1**. Prose order is sojufx **91**, tonyd2wild suite prose **83.7**, tonyd2wild ab_bench **78.2**, LowKey88 **69–71**, then us **68–69**. Code-prompt order is sojufx **226**, then tonyd2wild code **172**, then everyone else. Our C4 **197** is four full 1M contexts. sojufx’s 578–598 at “4” is four short code generations at 262K. Those are different jobs.

**`M4C` bar, exact.** Spark EXL3 at 2.633 bpw leaves the bit-exact FP8 lane, so it has to win the any-quant lane:

- **1× prose crown: >91 tok/s** (sojufx 6 Dec). **>100** is daylight over that and over tonyd2wild `head`.
- **1× suite-mean crown: >126 tok/s** (tonyd2wild `fast-plus` 125.5). The planned 100–130 band takes prose #1 and only takes the suite mean at the top of the band.
- **Code sparkDash crown: >226 tok/s.** 100–130 does not take it.
- **Prefill crown: >6,840 tok/s** at 16K–32K to pass LowKey88. Our FP8 4,523 loses that today, and it still beats robbert229’s ~3,963 and the 3,963 Basalt Spark figure in the lab sheet. M4C needs a published PF16k or the prefill loss stands.
- **Context crown we already hold among 5-needle passes:** 5/5 to 982K. tsarihan’s 1M pass is 2/2. sojufx has not published 1M. A single 982K needle on the EXL3 checkpoint is the price of keeping that crown after leaving FP8.

### Table C — `≤24 GiB` quant

Our EXL3 speed was measured on the **sm_120 ≤300 W** board inside a 24 GiB budget, not on a 3090. Real-3090 rows are a slower memory bus.

| Pack | **1×** | Fit | KL / Top-1 | AIME / other | Needle |
|---|---:|---|---|---|---|
| **Ours, EXL3-3090-v1, 2.633 bpw**, flashnext + DFlash2, sm_120 ≤300 W | **286.4–290.9** (C4×262K profile), **300.8–310.4** (MQ3B1, peak **324.0**). Plain **136.2**. Reasoning 191–217 | **4×262K = 23.840 GiB**. Model 15.98 GiB. 291.5–296.9 W | **KL 0.0151–0.0188**, **Top-1 98.15%**, Hard-20 **18/20** | AIME25, GPQA-D, LCB v6 **not published** | **255K PASS**. Plain == DFlash2 |
| seppia UD-IQ4_XS, real RTX 3090 300 W, https://github.com/sfumato-ai/seppia | Plain **159.8**. DFlash2 code **598.3** (6.19/verify). HTTP all-short+code **336–345**, code **575–585** | 19.3–22.4 GiB with seal2, 1M claimed | Seal table is on Inkling, not this Qwen4 quant | No AIME | 1M **2/2** on a 4090 seal2 run; 3090 holds 1M in 22.4 GiB |
| seppia, real RTX 4090 | Plain code **232**. DFlash2 code **798–854**. HTTP code seal2 **884.8** | 23.0 GiB at 1M + DFlash2 | Same caveat | No AIME | 2/2 at ~1,009,499 tokens |
| llama.cpp, real 3090, blonestar | **~190** (IQ4_XS, MTP-2, 64K, code ~199). **~100** short at 256K. **8** at 980K full | 22.5 / 23.7 / 21.7 GB | No KL | No AIME. Author says the tests are basic | 60K, 240K, and 980K, three planted codes |
| ninfer Heretic V2, real 4090, https://github.com/spk-c/ninfer-all-rtx4090 | IQ3_S DFlash2 K6 **162.9** vs MTP **145.5**; **289** at 247K input. IQ4_XS long-request **276**. Mixed weighted **363** is not 1× | 24 GB + host expert cache | No KL in the section reviewed | No AIME | 985,854 prompt tokens at a 1,048,576 position cap |
| Grawnch WV-v6.5 **2.88 bpw** | **No 1×.** AIME run is **B=30** on a PRO 6000, effective **523 tok/s** | Weights **14.04 GiB**, 16 GB class | KLD **0.103**, Top-1 **88.5–88.7%** | **AIME25 28/30** (`xhigh`) | Not a 262K fit claim |
| Grawnch **3.96 bpw** Ultra | B=30 effective **486** | 18.49 GiB | KLD **0.0507**, Top-1 **91.95%** | **AIME25 29/30** | — |
| Grawnch **2.29 bpw** | B=30 effective **587** | 11.70 GiB | KLD **0.173**, Top-1 **~85%** | **AIME25 26/30** | — |
| Unsloth UD-Q3_K_XL, in Grawnch’s own table | No speed | 18.87 GiB | KLD **0.051**, Top-1 **91.5%** | — | — |
| RadixArk NVFP4, same table | Not a 24 GB pack (25.32 GiB there) | — | KLD **0.078**, Top-1 **90.2%** | LCB v6 **78.5**, GPQA-D **86.0** (LowKey88 citing the card) | — |

**Where EXL3-3090-v1 ranks.** On sub-3 bpw fidelity it is the best number published in this scan: KL **0.015** and Top-1 **98%** versus Weave 2.88 bpw at KLD **0.10** and Top-1 **89%**. The protocols differ (our eval-108 versus their 49,120-token 4-domain KLD), so this is “much tighter on the published figure,” not a paired A/B.

On speed it does **not** own the real 3090. seppia’s plain ~160 and DFlash2-code ~598, and blonestar’s ~190, are the 3090 1× numbers. Our 286–310 is an sm_120 ≤300 W result that happens to fit in 24 GiB. MQ3C should publish one real 3090 or 4090 C1, or the 24 GiB lane stays split.

The public quality hole is AIME. Weave 2.88 bpw has **28/30** AIME 2025 and we have Hard-20 **18/20** and no AIME25, GPQA-D, or LCB v6 on this checkpoint.

## 3. Verdict

**#1 publicly, if the lane is stated narrowly.**

- Discrete Blackwell, official FP8, measured **≤300.00 W**, DFlash2, **~1M needle**, Hard-20 19/20. Lab 1× **328.69–329.80**. No other ≤300 W wattmeter row exists.
- DGX Spark, **bit-exact official FP8** 1×. Lab **68.33–69.05**, ahead of llama.cpp 58 and bf16-dense TensorFold 59–61. Also the only **5/5 needle to ~982K** on one Spark in this scan, with prefill **4,426–4,523** that still beats the patched TensorFold FP8 recipes (~3.9k) and loses to LowKey88 NVFP4 (**6.8k**).
- Sub-3 bpw checkpoint fidelity on the numbers that were published: KL **0.015**, Top-1 **98.15%**, plus a real **4×262K = 23.84 GiB** fit.

**Not #1.**

- sm_120 raw tok/s. Workstation qwengine and SGLang print higher 4-prompt means at an unstated watt cap. Prefill **13.5k vs 30.8k** is the concrete software gap.
- Spark any-quant 1×. sojufx prose **91** / code **226** and tonyd2wild `fast-plus` ab_bench **78** / suite mean **125** are ahead of 68–69. Our FP8 win is the exactness constraint, not the speed crown.
- Real 3090 1×. seppia and llama.cpp hold that board. Our EXL3 tok/s are sm_120.

**What `M4C` + `MQ3C` + `M5` still have to clear.**

- `M4C` Spark EXL3: **1× >91** to take prose, **>126** to take the suite mean, **>226** to take sparkDash code, **prefill >6,840**, and one **982K-class needle** so the context crown survives the quant. The planned 100–130 band takes prose only.
- `MQ3C`: one real 3090/4090 C1, plus AIME25 / GPQA-D / LCB v6. Weave already has the AIME headline at worse KL.
- `M5` on the 300 W PRO 6000: a same-protocol answer to the workstation prefill gap (30.8k), not a chase of their 761 code-prompt mean. Keep the watt cap printed. The public README still needs the 22:25 numbers or the world will keep citing 300.5 and 65.85.

**Worth stealing.**

- sojufx, today: MXFP8 the dense projections and **leave the router, GDN gates, and recurrent state in BF16**. That is why their small eval tied and tonyd2wild’s full MXFP8 arithmetic did not. Also ReplaySSM (+12% code / +16% prose at 4 users), `--mamba-track-interval 1024`, cache checkpoint level 3 (48K agent turn, 11.5 s to **0.12 s**), and `--sleep-on-idle` (no decode loss on their 6 Dec sparkDash).
- LowKey88: draft depth **2 at 1–4 streams, 1 above that**, and **8K prefill chunks** (+17–24% prefill, no decode loss). That is the direct lever on the 6.8k prefill we do not hold. NVFP4 draft-head quant is the same idea as our head FP8, without the exact BF16 rerank.
- tonyd2wild: `TF_FLASHNEXT_TABLE_WARM=1` was **+6.3%** and lossless. Head-only MXFP8 kept arithmetic. We already do the stricter version (FP8 head + exact top-64 rerank). Table warm still applies if Spark PLE is coming from the page cache.
- SSHdotCodes, for M5 prefill only: L2-pinned ~65K draft vocab plus a 512-token supplement (they claim **0** KLD impact, ~110 µs/step) and the SM120 FP8 QSA paged prefill that sits under the 30.8k number. Do not adopt 4-bit KV; they call out 8-bit KV on purpose.
- seppia, for a real small card: host-mmap PLE at 0 GiB VRAM, and the GPU expert LRU that still does **281 tok/s** DFlash2 code inside 12 GiB on a 3090. Their 854 tok/s is a 6.2-accept HumanEval line. It is not a C1 target.

Reddit was blocked and X was not fetched directly, so a post that never landed in a README could still be missing. Every tok/s figure above is from the linked README or model card, not from a re-bench.