I'll pull live GitHub, Hugging Face, and public X sources for TensorFold, Qwen4-35B-A3B, and DSpine, and I'll only report numbers that those pages actually return.GitHub and Hugging Face are live. Next I’ll pull TensorFold commits and PRs, the named tweet IDs, and the DSpine model cards.The named Mia posts are real, and the tok/s figures sit in images. I’m pulling those images, tighter TensorFold PR titles, and the DSpine/Qwen4 cards next.# Live TensorFold + Qwen4 Scan: @ashxhart, @MiaAI_lab, and @0xSero (DSpine) — Grok 4.7 xhigh

Public-web scan on **2026-12-05**. GitHub activity on `ashhart/TensorFold` was read through **20:53Z**. The newest `@MiaAI_lab` post in the public slice is **19:07:12Z**. X search and full timelines are login-walled. Screenshot and video frames were not OCR'd, so any tok/s that exist only inside those images are unreported.

**Decision up front:** a custom DSpine drafter for `Qwen4-35B-A3B` can fit the lab's `2× RTX PRO 6000` (`sm_120`, 96 GiB each). A published **+10–13%** win over DFlash2 on **both** `sm_120` and `sm_121` does not exist. The quoted `4.776 → 5.347` result is held-out **acceptance tau** for **GLM-5.3 (753B)** on [`0xSero/GLM-5.3-DSpine2`](https://huggingface.co/0xSero/GLM-5.3-DSpine2). Hugging Face search for `Qwen4-35B-A3B-DSpine` returned an empty list. No TensorFold PR that serves DSpine on Qwen4 was identified.

## Access limits (read these before the numbers)

| Surface | What came back |
|---|---|
| `x.com` HTML timelines and `from:0xSero DSpine since:2026-12-01` | Login wall. `r.jina.ai` on that search ended on the X login page. |
| Specific status IDs via fxtwitter JSON | Worked, except `2129235911162613860` (HTTP 404, `tweet: null`). |
| `r.jina.ai` profile slices | A few public posts. "Show more" is truncated. This is not a Dec 1–5 archive. |
| `nitter.poast.org` | DNS failure. |
| Tweet images / the 18:39Z video | Downloaded or described by the page. No OCR. jina's image captions contain no tok/s. |
| GitHub search | Title queries and the first merged-PR page. Merged search `total_count` was **55**; later pages were not read. The `dflash` title page was cut at 33 hits. |
| `0xSero/dspine-training-skill` `README.md`, `SKILL.md`, `reference.md` | File listing only. Bodies not fetched. |
| `arxiv.org/abs/2609.36173`, `github.com/tencent/dspine`, GB300 receipt README, Jetson recipe README, `aakaash9` receipt files | Not fetched. |

## 1. `@ashxhart` and `ashhart/TensorFold`

Repo at scan time: [github.com/ashhart/TensorFold](https://github.com/ashhart/TensorFold). Created 2026-06-19. `pushed_at` **2026-12-05T20:53:26Z**. 2619 stars, 563 forks, 700 open issues. Zig, Apache-2.0, default branch `main`, homepage `https://tensorfold.dev`. Atom feed `updated` **2026-12-05T19:17:25Z**. Tip commit `038b7a6a96ec5ed8de0964ee78aeec52b1c858b0`, "changelog: each line once under Unreleased", author ashhart. The newest atom entries are changelog, XPU, server, and Metal spill. They do not include a Qwen4 speed-record commit.

### Posts visible on the public Dec 5 slice

Absolute times for these four were not re-fetched. Ages are relative to the profile fetch (~5h, ~6h, ~10h on 2026-12-05). Dec 1–4 posts were not retrieved.

| Status | Visible text | Numbers in the text |
|---|---|---|
| [`2129241949958008876`](https://x.com/ashxhart/status/2129241949958008876) | "EXLR8 🚀🚀". Quotes [@mmastrac `2129241628061892950`](https://x.com/mmastrac/status/2129241628061892950) and [@CK2084 `2129240252762177934`](https://x.com/CK2084/status/2129240252762177934). Mastracci text points at `huggingface.co/kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4` and says EXLR8 on a @jayleaton quant "destroys top TFQ quants" in Pro/Ultra and Unsloth. | No tok/s in the visible text. Quote image not OCR'd. |
| [`2129217426344857741`](https://x.com/ashxhart/status/2129217426344857741) | "This is why I want a DGX Station." Quotes [@SJRonanMD `2129216722649694639`](https://x.com/SJRonanMD/status/2129216722649694639) (2026-12-05T14:10:00Z). | The quoted station card is other models. Listed under "Quoted station card" below. |
| [`2129157722755219740`](https://x.com/ashxhart/status/2129157722755219740) | "That's awesome! My current M5U number where 1100 prefill and 26 decode." Reply in the Ergo / 4× Spark thread. | **1100 prefill / 26 decode**, his M5 Ultra figure, in an Ergo thread. The visible text does not label it Qwen4-35B. |
| [`2129156807201280335`](https://x.com/ashxhart/status/2129156807201280335) | "Just remember, if you want lossy shortcuts, choose other engines. It you want byte exact, choose TensorFold." | No numbers. Source spells "It". |

Pinned [`2119515327138508940`](https://x.com/ashxhart/status/2119515327138508940) is 2025-11-08 and outside the window (Omarchy recipes for Qwen3.8-27B, Flash Next, Nemotron 3.5 Bolt).

**Quoted station card** ([`2129216722649694639`](https://x.com/SJRonanMD/status/2129216722649694639)), hardware DGX Station GB300 Blackwell Ultra `sm_103` (250.7 GiB HBM3e) plus RTX PRO 6000 `sm_120` (95.6 GiB GDDR7). These are the numbers behind ashhart's "DGX Station" post. They are **Qwen3.8 / Nemotron / GLM-5.3-Flash**, so they stay out of the Qwen4-35B table. Receipt directory cited as `TensorFold/docs/receipts/gb300-v1.3.10-stage4-6/README.md` on `ronanlabs/gb300-stage6-4gpu` (`t.co/BDBRJ2qRJE`). That README body was not opened.

| Model on that card | C1 tok/s | Higher concurrency |
|---|---|---|
| Nemotron-3.5-Lightning-30B NVFP4 | 618.5 (TTFT 20.6 ms) | 2,282.4 at C16 |
| Qwen3.8-Flash-Next FP4 | 280.8 (TTFT 33.5 ms) | 1,547.6 at C16 |
| Nemotron-3.5-Super-VL-120B NVFP4 | 321.4 | 1,055.7 at C16. Same card on RTX PRO 6000: 240.4 / 772.1 (about 1.34–1.40×) |
| Qwen3.8-27B + DFlash2 NVFP4 | 343.7 (4.49× over its base) | 941.0 at C16 |
| GLM-5.3-Flash + DFlash2 NVFP4 / EXL3 | 159.0 / 156.9 | 466.8 / 445.1 at C8 |
| Both GPUs at once: GB300 GLM C8 + PRO 6000 Nemotron-120B C8 | | 920.5 combined |

Bonus on that card: Qwen3.8-27B and Nemotron-3.5-120B 100% SHA-256 bit-exact across `sm_103` and `sm_120`.

The Ergo post he was replying to, [@MiaAI_lab `2129154071072501765`](https://x.com/MiaAI_lab/status/2129154071072501765), says Ergo on 4× DGX Sparks is about **30 tok/s** and **1500 tok/s** prefill, with a goal of at least **40 tok/s** prose and **2000+** prefill. That fxtwitter timestamp was not re-fetched. It is Ergo, so it stays out of the Qwen4 table.

### Open PRs with Qwen4 receipts (not merged)

Fetched about 21:00Z.

**[#6544](https://github.com/ashhart/TensorFold/pull/6544)** by ajensenwaud. Opened 2026-12-05T20:28:12Z. Stacked on #6422, refs #6281, credits `francip/kortexa-ai` TensorFold#1. DGX Spark `sm_121`, Zig 0.17.0, CUDA 13.3, checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3`, `--parallel 4`, up to 2 drafted tokens per round. Same tokens 32/32 greedy and sampled. **One stream 68.9 tok/s with the drafter, 31.1 tok/s without.** Host tests 12587 pass. GPU runs used `53434cd2f`; head differs by two register records. Temporary `-Dflashnext-qwen4-moe`. Kernels compile the same on `sm_120` and `sm_121` for the batched pass. BF16 expert kernels unchanged on sm_80/86/89/120/121.

**[#6394](https://github.com/ashhart/TensorFold/pull/6394)** by trozzelle. Open, not draft. FlashNext Metal text for `mlx-community/Qwen4-35B-A3B-8bit` rev `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91`, 55.77 GiB, `has_mtp false`. Head `747cb7ef7` rebased onto `038b7a6a9`. `main` refuses the 35B pre-load. No `--mtp-drafts` (refused). Metal only.

| Machine | Setting | Code tok/s | Chat tok/s |
|---|---|---|---|
| M5 Ultra 256 GB | T=0, 1 stream / 4 streams | 155.9 / 369.3 | 158.2 / 343.9 |
| M5 Ultra 256 GB | T=0.8 seed 42, 1 / 4 | 135.6 / 331.5 | 132.1 / 325.5 |
| M5 Max 128 GB | T=0, 1 / 4 | 105.8 / 215.3 | 96.1 / 187.7 |

`bench_openai` T=0: M5 Ultra fibonacci-raw 157.87 and gpu-chat-no-think 157.88 (ITL p50 ~6.33 ms). M5 Max fib 109.06, chat 107.83. M5 Ultra cold prefill 2048/8192/32768: **7750 / 9170 / 8944 tok/s**. One KL audit: TensorFold prefill-vs-decode KL **0.000888** vs MLX **0.141625**.

**[#6409](https://github.com/ashhart/TensorFold/pull/6409)** by ashhart. Open. Labels `kind:perf`, `synthena:needs-device`. Updated 2026-12-05T20:53:27Z. Qwen4 MTP head on by default, exact (verified by the target). `--mtp-drafts N` default 4, max 15, 0 off. Host suites **144/144**. **No device tok/s yet.** Still to run: drafted against plain on the published TFQ Ultra pack.

**[#6530](https://github.com/ashhart/TensorFold/pull/6530)** by aakaash9. Draft, open. Updated 2026-12-05T20:39:50Z. Qwen4 EXL3 text on Metal. Head `b48132f9`. Refs #6410. CUDA counterpart is #6414. Checkpoint `aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw` snapshot `b1c8344a05564718abe9651296f5f94c9dcec5fe`. M5 Max 128 GB, Zig 0.17.0, 1,048,576 window, BF16 KV, drafts off. **Fidelity gate failed:** max abs logit diff **6.84375** against a 0.5 limit on the original fixture, with 4/4 greedy and 25/25 teacher-forced top tokens. Alternate 16-token chunk: 3/4 and 24/25, max **5.5234375**. Needle retrieved from an 8588-token prompt in **167.88 s**. No speed claim.

**[#6414](https://github.com/ashhart/TensorFold/pull/6414)** by aakaash9. Draft, open. CUDA EXL3 text. One DGX Spark GB10 SM121, 128 GB, Zig 0.17.0, CUDA 13.0. Same checkpoint. **Fidelity gate failed:** original fixture 3/4 greedy, 24/25 teacher-forced, max abs logit **5.51953125** vs limit 0.5. 16-token fixture 4/4 and 25/25, max **5.28125**. Needle SPRUCE-4162 at 132096 tokens in **813.141 s**. COBALT-7391 at 1,048,064 tokens in **7133.128 s**. v1.3.10 refuses EXL3. Kernel contract SM121: **2 kernels pass, 8 controls red**. Other CUDA archs untested. Vision and MTP outside the draft. Receipt path cited, not fetched: `aakaash9/TensorFold` `docs/receipts/qwen4-exl3-cuda/` (`gb10.json`, `README.md`, `reference-controls.json`, `kernel-contract.txt`).

**[#6322](https://github.com/ashhart/TensorFold/pull/6322)** by trozzelle is mlx_tf Ergo-dspark. No live 64-layer receipts. Not a Qwen4 result.

**DSpine title hits:** [#2634](https://github.com/ashhart/TensorFold/pull/2634) "qwen27 Metal: DSpine drafter for Qwen3.8-27B, opt-in" by jschmied, updated 2026-12-05T07:58:13Z, still open, `synthena:needs-changes`. CUDA DSpine for that family is described as already on main since #2633. Speed table is M3 Pro, Qwen3.8-27B 4-bit, mixed sign (agent +12%, chat −14%, code −11% vs DFlash2 tree). Other title hits were #728 (MiMo DFlash) and #5213 (inkling DFlash). Issue search `repo:ashhart/TensorFold qwen4 dspine` is a lexical OR and returned unrelated #2460, #2721, #2095, #3777. **No Qwen4 DSpine engine PR was identified.** The truncated `dflash` page means this is not a certification that page 2 is empty.

### Merged since 2026-12-01 (first search page, all by ashhart)

| PR | Merged | What the body actually says |
|---|---|---|
| [#6262](https://github.com/ashhart/TensorFold/pull/6262) | 2026-12-03T22:25:41Z | Admit the released Qwen4 dense schema. Admission only. Body says real checkpoints were not public yet and "Qwen/Qwen4-27B is not released". That sentence is stale relative to later 35B work. Reported as written. |
| [#6263](https://github.com/ashhart/TensorFold/pull/6263) | 2026-12-03T22:43:49Z | Serve official Qwen4-MoE model type as Flash Next. Alias only. Body also says no real checkpoints yet. |
| [#6354](https://github.com/ashhart/TensorFold/pull/6354) | 2026-12-04T23:43:54Z | TFP6 experts on CUDA, part 19/31 of the Ultra stack split from #6333. No tok/s. "Whole stack serves `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw` on Metal, CUDA, and Radeon Vulkan with the same greedy reply." |
| [#6355](https://github.com/ashhart/TensorFold/pull/6355) | 2026-12-04T23:44:34Z | TFP6 experts on Metal, part 20/31. Same claim. |
| [#6359](https://github.com/ashhart/TensorFold/pull/6359) | 2026-12-04T23:47:09Z | Vulkan Qwen4 indexed attention shaders, part 24/31. No tok/s. |
| [#6369](https://github.com/ashhart/TensorFold/pull/6369) | 2026-12-04T23:53:53Z | mlx_tf serves Qwen4 on the native Metal engine, part 34. Same greedy-reply claim. No tok/s. |
| [#6396](https://github.com/ashhart/TensorFold/pull/6396) | 2026-12-05T05:08:59Z | `TF_QWEN4_PROFILE`. Device check Apple M5 Ultra, TFQ Ultra at `76b5c11840`, greedy 256, drafts off. Profile ON is about half speed, so the ms/token figures are a breakdown, not a record. GPU ms/token with profiler on: routed experts 16.4, shared expert 12.1, attn HC 10.1, MLP HC 10.1, GDN 8.3, QSA 2.8, router 2.4, lm_head 1.9, host encode ~1.9. Decode GPU-bound. Eight replies, same hash, profile off and on, at default ctx and 8192. |
| [#6477](https://github.com/ashhart/TensorFold/pull/6477) | 2026-12-05T12:37:10Z | Device fit by resident GPU bytes. Qwen4 engine does not upload PLE n-gram tables. Packs 53–63 GiB on disk, 17.5–26.9 GiB in GPU memory, fit a 64 GB Mac. Example: `60.8 GiB (25.0 GiB in GPU memory; its lookup tables stay on disk): fits`. Load path unchanged. |

**drowzeys:** the only qwen4-author search hit was closed unmerged PR #159 (closed 2026-10-06, `merged_at` null) for GLM-5.3 TP=4 on four DGX Sparks. Those tok/s are GLM-5.3 EXL3 2.75 bpw. `TF_GLM53_CAPTURE_DIR` is GLM DFlash2 capture, not a Qwen4 DSpine script. No current Qwen4-35B PR for drowzeys in that search.

## 2. `@MiaAI_lab` (`MiaAI-Lab` / `Mia-AiLab`)

Window asked: anything after **17:54Z on 2026-12-05**, plus the three named posts. Public profile slice stops at 19:07:12Z. A post after that can exist behind the login wall.

### The three named posts

**[`2129273272332370096`](https://x.com/MiaAI_lab/status/2129273272332370096)** — Sat Dec 05 **17:54:42 +0000 2026**. Text is only "DGX Spark. FP8. Qwen4-35B". Photo `https://pbs.twimg.com/media/HYyytdfWUAASq1e.jpg` (2400×1720). Counts drifted across fetches: about 19 replies, 9 reposts, 140–141 likes, 32 bookmarks, 12254–12344 views. **The numbers are in the image. Image not OCR'd.** jina caption: a thunderbolt and the words "spark dash". [`devopsfortunato`](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) says his recipe is adapted from Mia's DGX Spark TensorFold template. That README is his measurement, not a transcription of this photo. His screenshot `docs/benchmarks-12g.png` was also not OCR'd.

**[`2129222860090536097`](https://x.com/MiaAI_lab/status/2129222860090536097)** — Sat Dec 05 **14:34:23 +0000 2026** (before the 4-hour window). Text: "16 GB VRAM GPU owners you're going to eat good!!! Qwen4-35B". Photo `https://pbs.twimg.com/media/HYyE2CWXkAAJs4n.jpg` (1206×1122). fxtwitter: 57 replies, 29 reposts, 812 likes, 298 bookmarks, 24029 views. **Image not OCR'd.** jina caption describes three white lines and blue letters on black, with no numbers. No numeric claim can be reported.

**[`2129235911162613860`](https://x.com/MiaAI_lab/status/2129235911162613860)** — **unavailable.** fxtwitter HTTP 404 `tweet: null`. jina returns X's "unable to show this content" / private, deleted, or app-only. The phrase "push TensorFold to new highs" was **not recovered**. No body, no numbers.

### After 17:54Z (public slice)

**[`2129284634450006266`](https://x.com/MiaAI_lab/status/2129284634450006266)** — Sat Dec 05 **18:39:51 +0000 2026**. Text is only "How does it feel in real time". It quotes the 17:54 FP8 post. Video 43.673 s, 1206×2622. 14 replies, 7 reposts, 112 likes, 25 bookmarks, 7022 views. **Video not transcribed. No tok/s in the text.**

**[`2129291517273485785`](https://x.com/MiaAI_lab/status/2129291517273485785)** — Sat Dec 05 **19:07:12 +0000 2026**. "Playing with my kid the Fortnite event! 🎮". Three photos. 7 replies, 2 reposts, 29 likes, 1 bookmark, 2561 views. No model numbers.

No further Mia posts after 19:07Z appeared in the public slice. No new Qwen4 EXL3 / FP8 tok/s, VRAM, KLD, or DSpine number was readable in post text after 17:54Z.

### Same day, before the window (context only)

**[`2129258224180199553`](https://x.com/MiaAI_lab/status/2129258224180199553)** — **16:54:55Z**. "What can I say... I can now convert Qwen4-35B in 35 minutes!!! Ergo convertion now takes 3h instead of earlier 8h (vs earlier 22h). ALL WITH HIGHER QUALITY..." Photo 1034×348 not OCR'd. 41 replies, 14 reposts, 618 likes, 200 bookmarks, 21885 views. Conversion-time claim. Spelling "convertion" is in the source. This is Ergo conversion time, not a DSpine tok/s.

Pinned Dec 2 [`2128386084098711808`](https://x.com/MiaAI_lab/status/2128386084098711808): open-sourcing exl3-fast-quant, up to **2.47×** faster `quantize_tiles` (K=2 **2.47×**, K=3 **2.17×**, K=4 **1.83×**), about **2×** end-to-end ExLlamaV3, "100% bit-exact", measured on **2× RTX PRO 6000s**. "Show more" truncated. Image not OCR'd. ExLlamaV3 quantizer speed, not a TensorFold decode record.

## 3. `@0xSero`, DSpine, and the quoted training post

### Where the quote lives

The sentence "Training dspine for glm-5.3 beating the record by 10-13% (tensorfold optimised recipes by Mia)" was **not found as a status URL**. X search is login-walled, and that sentence is not in the visible `@0xSero` timeline slice.

The numbers match the held-out table on the model card [`0xSero/GLM-5.3-DSpine2`](https://huggingface.co/0xSero/GLM-5.3-DSpine2), created **2026-12-05T10:36:52Z**, modified **2026-12-05T11:02:35Z**, 0 downloads, 0 likes at fetch, library `transformers`, listed license Apache-2.0. Base named on the card: `incoai/GLM-5.3-DFlash2`, and the card also lists `zai-org/GLM-5.3`. Target is **GLM-5.3 753B**. It is not a Qwen4 drafter.

The parenthetical "tensorfold optimised recipes by Mia" was **not** independently recovered as tweet text. What the cards do say: this 753B run captured hidden states with **TensorFold Zig/CUDA on 4× DGX Spark**. The separate Flash card captures from `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`. Those are two different targets.

### Step table on `GLM-5.3-DSpine2` (acceptance tau, not tok/s)

Val set cited for the Step 800 row: **120 traces, 3840 blocks, block size 16.**

| Point | ref_tau | vs DFlash2 step 0 (`4.776`) | Other published fields |
|---|---|---|---|
| Step 0, DFlash2 | **4.776** | baseline | Zero-init injection, so step 0 is bit-identical to DFlash2. `replacement_probability=0.0`. |
| End of stage 1 (step 250) | **5.249** | **+9.9%** | Loss 0.462→0.339. Align 0.950→0.747. |
| **Step 800 (the quote)** | **5.347** | **+12.0% (+0.571)** | `bb_tau` **5.295**. Prose **4.024 (+9.0%)**. Struct **6.670 (+13.8%)**. |
| Step 1000, the published checkpoint | **5.345** | **+11.9%** vs DFlash2 B=16 on val | Fresh random-30: ref_tau **4.148**, **+15.4%** vs native DFlash2 B=8, **+11.3%** vs B=16. |

Stage 2 on the card continues toward step 2000. The released weights called out are **step 1000**, whose val `ref_tau` (5.345) is 0.002 under the step 800 row (5.347).

### What DSpine2 is, on that card

Not a standalone language model. **2.437B** parameters, `block_size=16`.

- Backbone: 6-layer DFlash2, **2.379B**. Hidden **6144**, 64 Q / 8 KV, head_dim 128, sliding window 2048, 2-tap causal grouped dynamic convs.
- Head: **58.2M** AdjacentInjection plus PCA-1024 `transfer_codes`.
- Taps: `[5, 19, 33, 47, 61, 75]` plus final layer **77** ("TAP7").
- Stage 1, steps 0→250: backbone frozen, **4× DGX Spark DDP**, global batch 96.
- Capture: 4× DGX Spark GB10, TP=4, TensorFold Zig/CUDA, `DENSE=q8` / `HEAD=q8`, about **583 tok/s across 4 Sparks**. 5,000 train shards = **11.47M tokens**, plus 120 val shards.
- Stage 2, steps 250→2000: **one A100-SXM4-80GB**, global batch 64. Muon for 2D weights (`backbone_lr` **1.5e-5**, `injection_lr` **6e-5**, cosine to 2000) plus AdamW for 1D. Activation checkpointing, micro-batch 2, accum 32, 64 anchors, about **48 s/step**.
- Card checkbox for a TensorFold Zig port of `DSpine2DraftModel`, and for a live 4× Spark tok/s A/B, is **unchecked**.
- **No GPU-hour dollar cost** on the card.

### Second, older card: do not mix it with the quote

[`0xSero/GLM-5.3-Flash-DSpine`](https://huggingface.co/0xSero/GLM-5.3-Flash-DSpine). Created 2026-11-09. 15 likes, 1418 downloads at fetch. License **CC-BY-NC-ND-4.0**. Datasets: `mlabonne/open-perfectblend`, `open-r1/OpenR1-Math-220k`, `NousResearch/hermes-function-calling-v1`. Target is **GLM-5.3-Flash**, not 753B GLM-5.3 and not Qwen4. December 2026 note on the card: DSpine2 step 2000 replaces the Nov 9 causal checkpoint (that old checkpoint was **38.7** prose / **39.5** structured tok/s).

Architecture notes on this card differ from the 753B card: Flash DSpine2 keeps `is_causal=false`, **10×** 2-tap causal grouped dynamic convs (`conv_kernel_size=2`, `conv_group_size=16`), window 2048, `rope_theta` 10000. AdjacentInjection `transfer_rank=1024`, `message_size=512`, `top_k=16`, `replacement_probability=0.0`. Stage 1 steps 0→350, frozen backbone, lr **4e-4**, global batch 96, DFly2 objective LK `eta=3.0`, D-PACE `alpha=0.25`, `align_weight=0.5`. Stage 2 steps 350→2000, `backbone_lr` **3e-5**, `inj_lr` **1.5e-4**, **3× DGX Spark DDP**. Warm-start `incoai/GLM-5.3-Flash-DFlash2` is CC BY-NC-ND, so the release is non-commercial. Captures from `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`, layers **5, 14, 24, 33, 42** plus the final layer. Held-out prose at step 2000: **1.915** vs step 0 **1.792**. Structured: **5.713** trans / **6.036** bb vs step 0 **3.524** (+62%). Card says it beats DFlash2 b8 on **5 of 7** live TP=2 benches. Stage 3 (53% diverse prose) was "currently training" at fetch. Credits upstream DSpine as `https://github.com/tencent/dspine` (repo contents not fetched).

Live TensorFold, TP=2, **2× DGX Spark**, 262K context, top-k=20, thinking on. DSpine2 vs DFlash2 b8:

| Bench | DSpine2 tok/s | DFlash2 b8 tok/s | Ratio |
|---|---|---|---|
| Prose C1, T=0.7 | 62.54 | 62.04 | 1.01× (**+0.50**) |
| Prose C1, T=0 | 64.60 | 63.09 | 1.02× |
| Prose panel | 52.21 | 53.30 | **0.98×** |
| Prose C16 | 60.02 | 61.90 | **0.97×** |
| Structured C1, T=0.7 | 148.07 | 113.24 | 1.31× |
| Structured C1, T=0 | 160.90 | 117.01 | 1.37× |
| Structured C16 | 148.43 | 112.19 | 1.32× |

Prose peak flags on the card: `DRAFT_POLICY=fnc15:0.35:1.4 TF_GLM_DSPINE_NOISE=1.05 TF_GLM_DSPINE_GREEDY_BETA=1.25 TF_GLM_DSPINE_MULTI_FAST=1`. Panel and C16 use `NOISE=1.00` and `fnc15:0.35:2.0`. The large gains are structured. Two prose cells lose to DFlash2. This is the only published wall-clock DSpine-vs-DFlash2 tok/s table found, and it is **GLM-5.3-Flash on 2× Spark**.

### Public training code (GLM-5.3-Flash config only)

[`github.com/0xSero/dspine-trainer`](https://github.com/0xSero/dspine-trainer). Pushed 2026-11-09, 13 stars at an earlier listing, Apache-2.0. README: "Train a DSpine speculative-decoding drafter." Paper URL in the README: `https://arxiv.org/abs/2609.36173` (abstract not fetched). Code only, no weights. Model and loss come from SpecForge. NVIDIA container path pins SpecForge `@2dadea10e317842af21c79e2097dc05abe1e2b5a` and `transformers==5.12.1`.

```text
uv sync
uv run python -m dspine_trainer.prep --source mlabonne/open-perfectblend --tokens 60000000 --out data/train.jsonl
uv run python -m dspine_trainer.capture_client --data data/train.jsonl --offset-file data/offset
uv run python -m dspine_trainer.train --data shards --out runs/first
uv run python -m dspine_trainer.evaluate --data shards --ckpt runs/first/model-003000.safetensors
```

Config file shipped: `configs/glm-5.3-flash.json`. README says copy it and change target repo/revision, weight names, role tokens, vocab, hidden size, layer count, mask token, and `target_layer_ids`. Capture must save those layers. **Only GLM-5.3-Flash has been tested.**

Measured on their hardware: one Spark for train, two Sparks for capture and serve. Train about **8 s/step** at batch 4 / 64 anchors. Capture about **950 tok/s**. Paper-scale **409K sequences × 512 anchors ≈ 75 days on one Spark**. README sentence: **"A short training run does not beat DFlash2."** After about 4600 steps (~0.6% of paper positions) offline acceptance was **1.31 tok/block**. An earlier live checkpoint was **2.13 tok/round** prose vs DFlash2 **3.25**. Random init at step 800 was **0.28** offline vs warm-start **0.99**. `--warm-from` inherits the source license. `incoai` DFlash2 is CC BY-NC-ND and cannot be redistributed as a public warm-start. Only Open-PerfectBlend has been trained with this code. Default `--min-length 1000` skewed the mix (78% one long-chat source, under 0.5% math). Open-PerfectBlend answers matched GLM-5.3-Flash greedy **68%** of the time. No dollar cost.

Skill repo [`github.com/0xSero/dspine-training-skill`](https://github.com/0xSero/dspine-training-skill), pushed 2026-11-27. Files seen: `LICENSE`, `README.md` (1726 B), `SKILL.md` (11531 B), `reference.md` (8542 B). **Bodies not read**, so this report does not describe the skill's steps. Earlier listing associated it with SpecForge PR #1038.

### `@0xSero` posts, repos, and the Qwen4 EXL3 drop

Profile via jina: EXO Labs affiliation, 27K posts, 86K followers, SF, joined Dec 2020. GitHub login `0xSero`, id 69639595, company Sybil Solutions, blog sybilsolutions.io, 146 public repos, 2489 followers, user `updated_at` 2026-12-04T21:00:59Z. Syndication timeline returned empty. **No exo Qwen4 tok/s** in the public slice.

Visible posts (relative ages at fetch; pinned date is Dec 4):

| Status | Text | Benchmark content |
|---|---|---|
| [`2128846730749726915`](https://x.com/0xSero/status/2128846730749726915) pinned Dec 4 | Personal article "How I fixed my broken self" | None |
| [`2129260738426355767`](https://x.com/0xSero/status/2129260738426355767) ~4h | "I'm elite" | None |
| [`2129260410020712882`](https://x.com/0xSero/status/2129260410020712882) ~4h | Canvi OSS canvas, video | No tok/s |
| [`2129258365583020169`](https://x.com/0xSero/status/2129258365583020169) ~4h | "Qwen4-35B (3.3bpw) Make a sand surfing game..." video. Text says "really fast". | **No tok/s in the text.** Video not transcribed. |
| [`2129255320840995256`](https://x.com/0xSero/status/2129255320840995256) ~4h | Website repaint | None |

Recent GitHub pushes are not a new Qwen4 DSpine trainer: `claude-acp-server` 2026-12-05T13:56:09Z, `blog` 2026-12-05T11:08:02Z, `omarchy-local-ai` 2026-12-05T03:25:03Z, `glm-5.3-flash-spark-mosaic` 2026-12-04T21:01:06Z ("GLM-5.3 Flash on one DGX Spark: M288 mixed-precision mosaic (mul1) + native MTP (mcg)").

**EXL3 card, ExLlamaV3, not TensorFold:** [`0xSero/Qwen4-35B-A3B-EXL3-MCG3`](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3). Created 2026-12-05T07:51:17Z, modified 2026-12-05T10:44:51Z, 11 likes, 0 downloads, library `exllamav3`, marked WIP. Experts only, EXL3 mcg uniform **3.0 bpw** (31488 linears, 40 text layers + MTP). The tweet text says **3.3 bpw**. Those two figures are different publications. Rest of the stack is BF16/FP16, including a **41.0 GB** n-gram table. Shards **19.2 GB** vs source **113.6 GB**. Source rev `849378c8db0d4537b7c6731738147378729d8920`.

Quality vs BF16, panel 25 windows × 2048, 12800 positions: mean KLD **0.0229** nats (95% CI **0.0188–0.0279**), median/p95 **0.0017 / 0.0957**, top-1 **95.26%**, top-3 **99.51%**, top-5 **99.85%**, PPL **2.603 → 2.616** (+0.5%). Shuffle control KLD **19.24**. Runtime: ExLlamaV3 v1.6.9 commit `b92508bcaaecab0a680acc1161488446446c1d7a` plus included patch `runtime/exllamav3-qwen4-moe.patch`. Measured 2026-12-04 on **one RTX PRO 6000 (SM120)**, n-gram from NVMe, 2K cache: peak torch **16.1 GiB**, about **22 tok/s** single stream, unoptimized. A 500K prefill hit a Triton illegal memory access. 24 GB 3090 target not validated. MTP and vision quality/speed not measured. Stock exllamav3 does not support Qwen4 yet.

**No Qwen4 DSpine weights.** Hugging Face search `Qwen4-35B-A3B-DSpine` returned `[]`.

### Qwen4 DFlash2 weights that do exist (context for a warm start)

[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): `DFlash2DraftModel`, 5 causal GQA layers, **395,158,784** params, 81 BF16 tensors, hidden 2048, 16 Q / 2 KV, window 2048, block size 8 (1 anchor + 7), selector rank 256 top-k 16, taps **`[19, 23, 27, 31, 35]`**, draft KV 5120 bytes/token BF16, max position 1,048,576. Acceptance length is **SGLang on GB300 TP1**, NVFP4 target `7d83fac3`, ctx 40960, concurrency 64, thinking on, SpecForge `9d585d67`. SGLang needs `--speculative-draft-kv-cache-dtype bf16` and `radixark/sglang-day0-qwen4` at `e5465283`. This is not TensorFold.

| Task | AL, T=1 | AL, greedy |
|---|---|---|
| GSM8K | 5.535 | 5.800 |
| MATH-500 | 5.017 | 5.385 |
| AIME 2026 | 3.982 | 4.329 |
| HumanEval | 4.519 | 4.933 |
| MBPP | 4.521 | 4.817 |
| MT-Bench | 2.785 | 3.008 |
| Pooled, 2430 calls | 4.354 | 4.664 |

SPEED-Bench, 80 coding prompts, T=1, top_p 0.95: AL **3.91** average (3.88–3.94) over 5 runs.

[`dymoo/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2), modified 2026-12-05T20:01:12Z, 1 like, 0 downloads. Status on the card: **"Architecture Locked & Training Pipeline Preparing"**. Proof-gate ETA about 6–8 hours as of the card text. **No published tau.** Planned shape: 5 SwiGLU layers, hidden 2048, intermediate 6144, 16/4 heads, head_dim 128, window 2048, block 8. Taps `[1, 10, 19, 28, 38]` (GGUF `target_layers` `[2, 11, 20, 29, 39]`). That tap set is a different design from RadixArk. Prior DFly2 pilot on the card is cited as `2.115 / 1.949`. Collection: `https://huggingface.co/collections/dymoo/qwen4-35b-a3b-open-speculative-and-quantization-suite-6b1320b154a19681daddba0f`.

Qwen4-35B-A3B shape used by the devopsfortunato README: 35B total, 3B active, plus about 20B n-gram PLE and 2B MTP. 40 layers (30 GDN linear-attention, 10 GQA full attention). 8 of 256 experts, MoE intermediate 512 plus shared expert 512. Context 1,048,576. Official FP8 `Qwen/Qwen4-35B-A3B-FP8` rev cited as `4d35041f`, about 56.07 GiB / 60.2 GB on disk. Engine reports **37.72 GiB** loaded, FP8 PLE streamed.

The published GLM DSpine2 head (hidden 6144, 6 layers, GLM taps, block 16, AdjacentInjection) does **not** match the RadixArk Qwen4 drafter (hidden 2048, 5 layers, taps 19/23/27/31/35, block 8). GLM DSpine2 weights cannot be loaded as a Qwen4 drafter.

## 4. Freshest verified Qwen4-35B-A3B numbers, and whether to train DSpine

### People the scan was asked to score

| Who | Qwen4-35B TensorFold tok/s in the public slice |
|---|---|
| `@ashxhart` | No Qwen4-35B tok/s in visible Dec 5 text. Open MTP PR [#6409](https://github.com/ashhart/TensorFold/pull/6409) has host tests only. M5 Ultra "1100 prefill / 26 decode" is in the Ergo thread. |
| `@MiaAI_lab` | FP8 Spark post and the 16 GB post keep their numbers in un-OCR'd images. Post `2129235911162613860` is unavailable. Text after 17:54Z has no tok/s. |
| `@0xSero` | No TensorFold Qwen4 tok/s. ExLlamaV3 EXL3 3.0 bpw: **~22 tok/s**, 16.1 GiB torch, one RTX PRO 6000. Tweet says 3.3 bpw and "really fast" with no tok/s. DSpine numbers are GLM. No exo Qwen4 bench found. |
| `aakaash9` | Drafts [#6414](https://github.com/ashhart/TensorFold/pull/6414) / [#6530](https://github.com/ashhart/TensorFold/pull/6530). Logit gates **failed**. No decode tok/s. Needle wall times only. |
| `devopsfortunato` | Fork recipe, not an upstream merge. Table below. |
| `drowzeys` | No current Qwen4-35B PR in the author search. |
| Lasse / Niklas (`aktor-lab`, @lasse_ai / @niklaslenz_ai) | FITQ card. Strongest physical-card TensorFold numbers on `sm_120` and `sm_121`. |
| ajensenwaud | Open [#6544](https://github.com/ashhart/TensorFold/pull/6544). NVFP4 + drafter on one Spark. |
| trozzelle | Open [#6394](https://github.com/ashhart/TensorFold/pull/6394). Metal 8-bit. |

### Table A. TensorFold-family decode, Qwen4-35B-A3B

Engines differ. Fork and open-PR rows are not `ashhart/TensorFold` `main`.

| Source | Status | GPU | Checkpoint | Workload | tok/s | Memory |
|---|---|---|---|---|---|---|
| [aktor-lab FITQ 4.00 bpw](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw) | Fork branch `qwen4-fitq` pin `76055ac6e318e0d630b9c8f12d1f575691ea5372` (card also cites `dd2cfe0a`). Recipes: [aktor-lab/Qwen4-TensorFold-FITQ](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ). File 40,005,459,712 B, SHA-256 `4067a98084a28a04bd5837f5b3384c4801297e12c8531ac223e850e24832be2a`. Card modified ~2026-12-05T13:02Z. | RTX PRO 6000 `sm_120`, FP8 KV, prompt cache off | FITQ 4.00 bpw, card-resident 17.05 GiB. KL vs BF16 0.03695, top-1 93.97%, top-5 99.71%, PPL 3.807 vs 3.813. | plain c=1 code / prose / structured | **149.6 / 148.7 / 148.5** | Peak 8K×8 / 128K×1: plain **22.2 / 25.8 GB** |
| same | same | same | + RadixArk DFlash2 BF16 | DFlash2 c=1 code / prose / structured | **242.4 / 191.6 / 205.0** | DFlash2 peak **26.0 / 27.2 GB** |
| same | same | same | plain | c=8 aggregate | **361.8 / 362.7 / 363.3** | At c=8, plain is faster than DFlash2 |
| same | same | same | DFlash2 | c=8 | **355.9 / 338.0 / 335.1** | |
| same | same | same | plain / DFlash2 | 128K c=1 code | **~144.7** plain. DFlash2 code/prose/structured **232.8 / 195.5 / 229.0** | |
| same card | engine `dd2cfe0a` for the drafter A/B | DGX Spark `sm_121` | 4.00 bpw plain c=1 | code / prose / structured | **53.6 / 53.7 / 53.8** | |
| same | same | Spark | DFlash2 c=1 | code / prose / structured | **76.5 / 65.7 / 62.7** | |
| same | c=8 aggregate is end-to-end and **includes prefill** | Spark | plain c=8 | | **87.4 / 86.9 / 86.9** | |
| same | same footnote | Spark | DFlash2 c=8 | | **90.6 / 85.4 / 83.5** | |
| same | 128K c=1 code | Spark | plain / DFlash2 | | **39.2 / 73.5** | |
| same | FITQ-6 drafter vs BF16 drafter, 4.00 bpw target, 128 out | Spark | c=1 | | **69.58 → 75.17** (**+7.76%**, 95% CI **+3.47 to +9.01**). c=4 **+2.72%**. c=8 **+1.56%**. | Card headline "75.2 tok/s" is this FITQ-6 drafter row. "242.4" is `sm_120` DFlash2 code c=1. "363.3" is plain c=8 structured aggregate. |
| [devopsfortunato FP8 recipe](https://github.com/devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold) | Created 2026-12-05T09:34:37Z. Patched fork. TensorFold `3d0b1b50` + patches 0001–0011. Binary sha256 `0d0e8ed5b7f7`. `PATCHES_HASH` `67153e79fef1`. Image `tensorfold-qwen4:main-3d0b1b5`. | 1× DGX Spark `sm_121`, 121.6 GiB unified | Official FP8 + RadixArk DFlash2 ~0.74 GiB. Mirrored A/B: baseline-pre-r1 `34526d89` vs clean 11-patch `0d0e8ed5`. Prompt cache 8 GiB for the A/B, 5 GiB reserve. | distinct concurrent C=4 | **45.03 → 112.06** (+148.85%, 2.49×). 9/9 cells `AB CONFIRMED_GAIN` | Defaults elsewhere: `CONTEXT=1048576`, `PARALLEL=4`, KV fp8 13.64 GiB/stream = 54.56 GiB, `PROMPT_CACHE_GIB=12`, reserve 8. Component estimate 37.72+54.56+12 = **104.28 GiB** (112.28 with reserve). |
| same | same A/B | Spark | same | C=2 | **46.08 → 71.69** (+55.60%) | |
| same | same A/B | Spark | same | solo cold 16K decode | **81.35 → 87.25** (+7.26%) | |
| same | same A/B | Spark | same | solo prose / code / seeded / think-on / math | **43.60→46.17**, **50.28→52.48**, **39.14→40.73**, **53.06→54.70**, **70.52→71.74** | |
| same | cold 16K prefill | Spark | same | | **4484.6 → 4496.1** tok/s | |
| same | `bench_streams` | Spark | patched | prose 1/2/4 | **46.9 / 89.6 / 166.8** | |
| same | `bench_streams` | Spark | patched | code 1/2/4 | **48.4 / 91.3 / 169.7** | |
| same | cold prefill 3963…62852 tok | Spark | patched | | **4490 / 4581 / 4541 / 4485 / 4387** | |
| same | `concurrency_audit` VALID | Spark | patched | C=1/2/4 | **41.82 / 71.80 / 112.60** | |
| same | `exact.py` | Spark | patched | | **PASS 6/6** (506 drafts; pad 3k, 489 drafts) | |
| same | needles found | Spark | patched | 200k / 512k / 900k | prefill **53.61 s / 174.81 s / 409.91 s** | |
| same | evals on that README | Spark | patched | tool-eval-bench v3 hard; sixcat-eval v0.9.0 challenge-v2; chronos-bench v2.1 | **90** (8m15s); **71.7%**; **63/100** | Startup loaded **63.7 s**. `llm_context_benchmarks` 256k: prose 3489.2 pp / 43.3 tg; code 3424.2 pp / 52.9 tg. |
| [#6544](https://github.com/ashhart/TensorFold/pull/6544) ajensenwaud | **Open, not merged** | 1× DGX Spark `sm_121` | `RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3`, ≤2 drafted tokens/round | 1 stream | **68.9** with drafter, **31.1** without. Tokens match 32/32. | |
| [#6394](https://github.com/ashhart/TensorFold/pull/6394) trozzelle | **Open, not merged.** Metal. | M5 Ultra 256 GB / M5 Max 128 GB | MLX community 8-bit, 55.77 GiB | T=0, 1 stream code | **155.9** Ultra, **105.8** Max | 4-stream code **369.3** Ultra, **215.3** Max. Full grid in section 1. |
| [#6396](https://github.com/ashhart/TensorFold/pull/6396) | **Merged.** Profiler ON, about half speed. | M5 Ultra | TFQ Ultra `76b5c11840`, drafts off, greedy 256 | GPU ms/token breakdown | routed experts **16.4 ms**, not a tok/s record | Eight replies, same hash, profile off and on. |
| `0xSero` EXL3 MCG3 | **ExLlamaV3, not TensorFold** | 1× RTX PRO 6000 SM120 | EXL3 experts **3.0 bpw**, rest BF16, n-gram on NVMe | 1 stream, 2K cache, unoptimized | **~22** | peak torch **16.1 GiB**. KLD mean **0.0229**. |

FITQ card also has 6.00 / 5.00 / 3.50 bpw Spark rows. They were not collapsed into the 4.00 row above. 24 GB and 32 GB lines on that card are **admission estimates**, not serves on a physical 24/32 GB card. MTP head is in the pack and the card says it is slower than plain decode. Use DFlash2 there. Serving note: `TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS=8`, drafts off at 8 streams. `sm_120` kernel contract on the FITQ card: 62/62 PASS, admit 212/212, greedy ID parity plain=DFlash2 7/7.

`mcclanahanaman/Qwen4-35B-A3B-Jetson-AGX-Thor-TensorFold` repo description claims 211 tok/s solo and 412 tok/s at 16 agents, `sm_110a`, NVFP4+DFlash2. **README not fetched.** Description claim only.

### Should we train a DSpine drafter for Qwen4-35B-A3B?

**No, not if the goal is a demonstrated +10–13% over DFlash2 on both `sm_120` and `sm_121`.** That result is not public, and the GLM evidence does not transfer as a tok/s promise.

What the +12% actually is:

- Model: GLM-5.3 **753B**, card `0xSero/GLM-5.3-DSpine2`.
- Metric: held-out **ref_tau** at block size 16. Step 0 `4.776`, step 800 `5.347` (+12.0% overall, prose +9.0%, struct +13.8%).
- The published checkpoint is step 1000 at `5.345` (+11.9% on that val set).
- The card's own TensorFold serving port and live Spark tok/s A/B are unchecked.
- The only live tok/s A/B (Flash DSpine2, 2× DGX Spark) is about **+0.5 to +1.5 tok/s** on prose C1 (~1–2%), **losses** on prose panel and prose C16, and **~1.31–1.37×** on structured. Even a finished GLM DSpine2 did not deliver +10–13% prose tok/s.

What the lab's GPUs can hold:

- One RTX PRO 6000 is 96 GiB. FITQ 4.00 bpw + DFlash2 peaks about **26–27 GB** on that card. Official FP8 is reported loaded at **37.72 GiB** with PLE streamed. 0xSero's EXL3 experts used **16.1 GiB** torch. Qwen4 capture does not need the 4-Spark TP=4 setup that GLM-5.3 753B needed.
- A drafter is small next to that: RadixArk Qwen4 DFlash2 is **0.40B**; GLM DSpine2 is **2.44B**. Either fits beside a Qwen4 quant on one 96 GiB card. The second PRO 6000 is spare for a capture server or for DDP, not a requirement to make the target resident.
- `sm_121` DGX Spark is a different kernel and a different memory system. [#6544](https://github.com/ashhart/TensorFold/pull/6544) says the batched kernels compile on both `sm_120` and `sm_121`. Compile parity is not a speed result. FITQ already shows different DFlash2 gains on the two chips, and on the PRO 6000 at **c=8** plain aggregate (**361.8–363.3**) beats DFlash2 (**335.1–355.9**). A drafter has to beat **those DFlash2 cells**, per chip and per concurrency.

What is public to start from, and what is missing:

| Piece | Public? |
|---|---|
| Trainer | Yes. [`0xSero/dspine-trainer`](https://github.com/0xSero/dspine-trainer). `uv sync`, then `prep` / `capture_client` / `train` / `evaluate` as in section 3. |
| Qwen4 config | **No.** Ship a copy of `configs/glm-5.3-flash.json` and change target repo, revision, weight names, role tokens, vocab, hidden size, layer count, mask token, and `target_layer_ids`. Only the Flash config has been run. |
| Qwen4 DSpine weights | **No.** HF search returned `[]`. |
| Matching init | RadixArk DFlash2 is the public Qwen4 block-diffusion drafter (taps 19/23/27/31/35, hidden 2048, block 8). GLM DSpine2 is a different width, depth, tap set, and block size. Warm-start beat random init on the Flash recipe (0.99 vs 0.28 offline at step 800). `--warm-from` inherits the source license. `incoai` DFlash2 is CC BY-NC-ND. RadixArk's Qwen4 DFlash2 license was not re-read for this verdict. |
| Dataset | Trainer has only trained Open-PerfectBlend, and that mix matched Flash greedy 68% of the time. A Qwen4 run wants target-written answers. No Qwen4 capture set was found. |
| Hours / cost | **No dollar figure.** Flash paper-scale reference: ~75 days on one Spark for 409K sequences × 512 anchors. Their short run did not beat DFlash2. GLM-5.3 753B stage 2 was ~48 s/step on one A100-80GB. Those rates are for GLM shapes, not a quote for Qwen4. |
| TensorFold serve path | **No Qwen4 PR found.** #2634 is Qwen3.8-27B Metal, open, needs changes. The 753B card leaves the Zig port unchecked. Training a head that TensorFold cannot load does not change `sm_120` or `sm_121` tok/s. |
| Acceptance vs tok/s | If greedy tokens match across chips, tau can be similar. SJRonanMD's bit-exact result is Qwen3.8-27B and Nemotron-120B across `sm_103` and `sm_120`, not Qwen4 DSpine. Kernel tok/s still have to be measured on each chip. |

**Practical call.** Skip a Qwen4 DSpine run whose success criterion is "+10–13% tok/s vs DFlash2 on both Blackwell parts." That criterion is not supported by the GLM tau table or by the Flash live benches.

The speed that is already measured on this lab's exact GPU class is FITQ 4.00 bpw + RadixArk BF16 DFlash2: **242.4 tok/s** code, c=1, one RTX PRO 6000, versus **149.6** plain. On Spark the same 4.00 bpw card is **76.5** vs **53.6** code, c=1. The patched FP8 Spark recipe (devopsfortunato, not merged) is the other concrete `sm_121` receipt: solo cold 16K decode **87.25**, distinct C=4 **112.06**. Mia's 17:54Z FP8 screenshot may or may not match that recipe. The image was not read, so it is not evidence either way.

A DSpine experiment becomes a real project only after four missing artifacts exist: a Qwen4 trainer config whose taps match a Qwen4 capture, a warm-start whose license allows training and publishing, a TensorFold loader PR, and a per-chip A/B against the DFlash2 cells in the table above. Until those exist, DFlash2 on the FITQ or the patched FP8 fork is the verified speculative path.