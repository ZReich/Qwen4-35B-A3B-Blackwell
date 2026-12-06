I'll verify Mia's post, the converter, and the lab overlap from primary sources only, and I'll flag anything I can't reach.The public `exl3-fast-quant` README is the older 1.8–2.5× bit-exact release. Next I’ll pull the changelog, commits, and Mia’s Dec 1–5 posts to see whether the 4.5–5× claim is a newer drop.Public GitHub stops at v1.1.0 on Dec 3. A Dec 5 issue already calls Ergo a 1.1T model at 2.5 bpw. I’ll pull that thread, the proof file, and Mia’s X posts before treating the 4.5–5× claim as shipped.# Mia (@MiaAI_lab) Fast Quantization Converter Investigation & Collaboration Map (Grok 4.7 xhigh)

The Dec 5 speed claim is real as a post. The 4.5–5× converter behind it is not in any public commit, release, or Hugging Face upload. What she actually shipped, on Dec 3, is `MiaAI-Lab/exl3-fast-quant` v1.1.0: an EXL3 (ExLlamaV3 trellis) patch with about 2× end-to-end and sub-percent quality moves. The 35-minute Qwen4 run and the 3-hour Ergo run have no log in that tree.

## Access gaps (read these before the numbers)

- Syndication for status `2129258224180199553` has the tweet text and one photo, `HYykz3rXMAAoe3B.jpg` (1034×348). It has no `quoted_status` and no alt text. Jina returned “Screen that contains sentences and gray background” for that file. The sentence beginning “Short answer: Yes — it is a big win…” is the transcription in the task prompt. These pixels were not read here.
- X search is login-walled. The profile scrape shows Dec 5 plus the pinned Dec 3 post. A Dec 1–2 Ergo write-up was not retrieved. DuckDuckGo for `"MiaAI_lab" Ergo 2.5 bpw` did not return that post.
- `docs/grok_quant_drift_report.md` and the local `Qwen4-35B-A3B-Blackwell` tree were not opened. `jcodemunch` was denied by policy, and this session has no filesystem read. Lab items below are the ones named in the task, marked **prompt-supplied**.
- Hugging Face `author=MiaAI-Lab` is an empty list. Her hub account, cited from her own TensorFold PR text, is `Mia-AiLab`.
- GitHub HTML for the profile returned “You can’t perform that action at this time.” The REST API worked. `MiaAI-Lab` is a user account (id `83042094`), 122 public repos, not an organization.

## 1. Thread, Dec 1–5

Times are UTC. Tweet ids are from X. No Dec 5 post links a new repo.

| When | Status | What is actually in the text |
|---|---|---|
| 2026-12-03 07:09 | [`2128386084098711808`](https://x.com/MiaAI_lab/status/2128386084098711808) | Open-sources `exl3-fast-quant`. Claims kernel 2.47× / 2.17× / 1.83× at K=2/3/4, 0 bit diffs on all 32 `(K, codebook)` pairs, and a 2-layer 587B-expert MoE from 22.5 min to 11.0 min (2.04× at chunk 32) or 12.6 min (1.78×, −5.65 GiB) at chunk 24. Multi-GPU RNG race closed. Reply [`2128386086288216564`](https://x.com/MiaAI_lab/status/2128386086288216564) points at the GitHub repo. |
| 2026-12-05 14:34 | [`2129222860090536097`](https://x.com/MiaAI_lab/status/2129222860090536097) | “16 GB VRAM GPU owners you're going to eat good!!! Qwen4-35B” plus photo `HYyE2CWXkAAJs4n`. Photo not read. Replies are reactions, not a recipe. |
| 2026-12-05, ~2h before the profile scrape | [`2129235911162613860`](https://x.com/MiaAI_lab/status/2129235911162613860) | “Feels like a good day to push TensorFold to new highs.” Tags `@ashxhart`. No patch link. |
| 2026-12-05 16:54 | [`2129258224180199553`](https://x.com/MiaAI_lab/status/2129258224180199553) | “I can now convert Qwen4-35B in 35 minutes!!! Ergo convertion now takes 3h instead of earlier 8h (vs earlier 22h). ALL WITH HIGHER QUALITY.” One attached image. Fetched replies are short (“You and Neon the two 🐐”, “what does convert mean?”). No Mia follow-up with a repo, commit, or log was in the fetched conversation. |
| 2026-12-05 17:54 | [`2129273272332370096`](https://x.com/MiaAI_lab/status/2129273272332370096) | “DGX Spark. FP8. Qwen4-35B” plus photo `HYyytdfWUAASq1e`. This is a serve post. It is a different artifact from the converter post an hour earlier. |

GitHub issue [MiaAI-Lab/exl3-fast-quant#1](https://github.com/MiaAI-Lab/exl3-fast-quant/issues/1), opened 2026-12-05 15:43 by `SulimanAbdulrazzaq` (before the 16:54 tweet), says he saw her post about “ergo 1.1t at 2.5 bpw, tool calling at 0.005 kl”. Mia has not answered. The only comment is the same user pinging `@MiaAI-Lab`. That 2.5 bpw / KL 0.005 pair is his paraphrase. It is not a quote of her tweet text, and the source status was not found.

There is no `exl3-fast-quant` GitHub Release (releases API returned `[]`). HEAD is the only branch.

## 2. What Ergo is, and what she is converting into

**Ergo** is Amazon Frontier Model Research’s open-weights model, card [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), release date December 1, 2026.

- Mixture-of-experts transformer. The card does not describe Gated DeltaNet.
- 1.1T total, 55B active. 256 routed experts, 8 active per token, plus 1 shared expert.
- 1,048,576 context, 128K max output, text only, knowledge cutoff June 2026.
- Shipped checkpoints: MXFP4 626 GB (`Amazon-FMR/Ergo`), MXFP8 1.17 TB, BF16 2.22 TB.
- License: Amazon Ergo Open-Weights License.

**Qwen4-35B** in the same posts is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), `model_type: qwen4_moe`, created 2026-12-03. From `config.json`:

- `Qwen4MoeForConditionalGeneration`. Hidden size 2048. 40 text layers: 30 `linear_attention` and 10 `full_attention` (`full_attention_interval: 4`).
- Linear block: conv kernel 4, 16 key heads × 128, 32 value heads × 128, `mamba_ssm_dtype: float32`.
- Full attention: 16 Q heads, 2 KV heads, head dim 256, partial RoPE 0.25, plus an indexer.
- MoE: 256 experts, 8 per token, `moe_intermediate_size` 512, shared expert intermediate 512, SiLU.
- Hyperconnections `hc_count` 4, `hc_lowrank` 256. PLE n-gram table (`ngram_size` 3, `ngram_vocab_size_base` 10,000,000, `ple_layer_ids: [2]`). One MTP layer. Vision tower depth 27. Context 1,048,576. Vocab 248,320.
- Official quant siblings already exist: `Qwen/Qwen4-35B-A3B-FP8` and `RadixArk/Qwen4-35B-A3B-NVFP4`. TensorFold issue [#6299](https://github.com/ashhart/TensorFold/issues/6299) describes the active size as about 3.8B. That figure is the issue author’s, not a number computed in this pass.

**Output format of the converter she published:** EXL3, turboderp ExLlamaV3 trellis (`quantize_tiles`, LDLQ, codebooks `cb = 0..3`, including `mcg` and `TrellisMX`). v1.1.0 says the `sv` rescale stays inside standard EXL3 and adds no inference-time bits. The repo README says the patch applies to any ExLlamaV3 model.

The Dec 5 converter tweet does not name EXL3, QTIP, NVFP4, or GGUF. The only converter repo is EXL3. Her hub also has one EXLR8/GR8 upload, `Mia-AiLab/GLM-5.3-DERISKED-Cyber-GR8-K4`, and many EXL3 bpw tags (2.0 through 5.0). `author=Mia-AiLab` search for Ergo returned `[]`. None of the 22 newest `Mia-AiLab` models is Qwen4 or Ergo. Newest listed upload: `Mia-AiLab/Inkling-2-Small-EXL3-2.35bpw`, last modified 2026-12-03.

The 17:54 “DGX Spark. FP8. Qwen4-35B” post lines up with serving `Qwen/Qwen4-35B-A3B-FP8`, not with the trellis converter.

## 3. What the repo actually contains

Repo: [MiaAI-Lab/exl3-fast-quant](https://github.com/MiaAI-Lab/exl3-fast-quant). Created 2026-12-03 06:32:50Z. `pushed_at` 2026-12-03 08:32:41Z. `updated_at` 2026-12-05 17:17:07Z is metadata (stars), not a new commit. Only branch: `main`. Four commits, author `Zuri <zurih@rtx.internal>`:

| SHA | Date | Message |
|---|---|---|
| `44908009b9122526da861f36c166dba6c63b2d63` | 2026-12-03 06:27:32Z | Initial release: bit-exact EXL3 quantization speedups with verification proofs |
| `9c1bf7c4141b857c1f98b2ba217be66270e0efe2` | 2026-12-03 07:06:54Z | Add banner image to README |
| `b57a4d4beca0e1f68dad81769d7e700995162fad` | 2026-12-03 08:32:01Z | Message says `v2.0.0:` and lists the v1.1 features |
| `ce20cf690010bb5efe8754e3d2d7114ffff25d28` | 2026-12-03 08:32:40Z | `Version release as v1.1.0` (HEAD) |

The `v2.0.0` commit message and the `v1.1.0` changelog label the same tree. CHANGELOG and the follow-up commit both say v1.1.0.

Tree that matters: `exllamav3/exllamav3_ext/quant/quantize_tiles_kernel.cuh`, `quantize.cu`, `quantize_tiles_instances.cuh`, `exllamav3/modules/quant/exl3_lib/quantize.py`, `patches/exl3_fast_quant.patch`, `proof/gate1_gate2_summary.json`, `proof/gate3_e2e_2layer.json`, `proof/v2_spark5_research.json`.

### Speed that is measured in-repo

**v1.0.0, 2× RTX PRO 6000 Blackwell, sm_120, 188 SMs, 96 GB, CUDA 13.3, PyTorch 2.14.1+cu130.**

Kernel, 4,608 tiles, `mcg`, 0 bit diffs: K=2 103.32 → 41.82 ms (2.47×), K=3 87.25 → 40.22 ms (2.17×), K=4 68.20 → 37.18 ms (1.83×). Gate 1: 291/291 cases, `idx_diff == 0`, `max_w_diff == 0.0`.

Mechanisms named in the README: bit-packed `temp_edges` (`uint8_t`, 2/4/8 bits per edge by K), branchless `half2` `__hlt2_mask` plus `LOP3` argmin, 4-wide threads for K≥2, skip of dead pass-1 `temp_edges` stores (~25% less store traffic), parallel `backward()` decode, sm_120 launch bounds (1024 threads at K=2, 512 otherwise), larger waves from the smaller edge buffer, missing `cb == 3` linear-step path, 64-bit tile offsets.

Python: per-`H_data` locks, thread-local `torch.Generator` instead of global `manual_seed`, vectorized `block_ldl` and Hadamard preapply, `id(H_data)` grouping so `gate_proj` and `up_proj` share one `L`, `torch.empty_like` instead of `zeros_like`. Gate 2: 2-GPU vs 1-GPU tensor diffs 0.

End-to-end is two layers of a 48-layer × 384-expert MoE (H=4608, I=2304), not Ergo and not Qwen4. Baseline 1,348.4 s. Optimized chunk 24: 757.7 s (1.78×, −5.65 GiB). Chunk 32: 661.7 s (2.04×).

**v1.1.0, on top of v1, measured on GB10 (sm_121, 128 GB, CUDA 13.0) on 16 Inkling-2-Mini-Derisked NVFP4 gate experts, 2304×1152.** Those NVFP4 tensors are the calibration source. The output is still EXL3.

- Warm-started `g_scale` (`fast_g_scale`, default True): 1.55–1.59× on the scale search, changelog claims +11–13% end-to-end, full-grid fallback if the optimum hits the grid edge.
- Vectorized `block_trace`: 2.4–3.5×, `max_rel_diff` 2.55e-6.
- 8-wide `quantize_tiles` for K=2 and K=3 only: about +2.5% kernel, 0 stack spill.
- Combined 16-expert wall time vs v1: K=2 19.22 → 17.08 s (1.13×), K=3 15.70 → 14.14 s (1.11×), K=4 15.63 → 14.07 s (1.11×).

A 2.04× e2e patch times a ~1.12× second pass is a bit above 2.2× against the original converter. That is the whole public speed story.

### The Dec 5 ratios are a different claim

| Comparison | Ratio |
|---|---|
| Tweet, Ergo 22h → 8h | 2.75× |
| Tweet, Ergo 8h → 3h | 2.67× |
| Tweet, Ergo 22h → 3h | 7.33× |
| Prompt transcription of the attached card | 4.5–5× |
| Repo, 2-layer MoE, chunk 32 | 2.04× |
| Repo, v1.1 vs v1 on 16 experts | 1.11–1.13× |

4.5–5× matches none of the tweet’s own wall-clock ratios and none of the committed benches. No commit after `ce20cf69` describes the extra factor. Qwen4 in 35 minutes has no proof file and no `Mia-AiLab` upload.

### Quality, and “safer against hidden regressions”

Shipped quality work is small and local. There is no KLD, perplexity, Top-1, or flip-rate in `proof/`.

- Upstream `argmin_cost()` read `temp_costs_inc` (step i=254) after `forward` had left the final costs in `temp_costs` (i=255). Reading `temp_costs` changes tile MSE by −0.20% at K=2, −0.12% at K=3, −0.04% at K=4. Changelog also cites −0.20% held-out `out_S` at K=2. Cost 0 ms. `-DEXL3_EXACT_UPSTREAM_ARGMIN_BUG` restores the old read.
- Post-LDLQ `sv` rescale, `α_j = (A_jᵀ H B_j) / (A_jᵀ H A_j)`, clamped to `[0.5, 2.0]`, `quant_args["post_ldlq_sv"]` default True. `proxy_err` −0.53% to −0.68%. Held-out `out_S` −0.07% to −0.09%. About 2 ms/expert.
- Combined v1.1 vs v1 `proxy_err`: K=2 −0.49%, K=3 −0.63%, K=4 −0.56%. Held-out `out_S`: K=2 −0.22%, K=3 −0.05%, K=4 0.00% (0.023525 → 0.023526).

v1 is bit-exact to upstream. v1.1 is not, once the argmin fix and `sv` rescale are on. The README’s “zero quality regression” line describes v1. v1.1 is an intentional weight change with a sub-percent proxy move.

“Safer against hidden regressions,” as far as the repo shows, is the harness: 291/291 exact tile checks, 2-GPU determinism with 0 diffs, and a written reject list in `proof/v2_spark5_research.json`:

- Shortened pass-1 (`W64`): 1.31×, MSE +0.66% at K=2, rejected.
- Hessian-weighted `g_scale`: `proxy_err` +0.10% at K=2, rejected.
- Two-pass LDLQ: `proxy_err` −0.33% at K=2, slower than the single post-LDLQ `sv` pass (−0.68%), rejected.

No control-tensor, calibration-set rewrite, or McNemar/KLD gate is in the tree. The card’s “significantly higher quality at 2–3 bits” is stronger than these sub-percent `proxy_err` deltas. Nothing committed explains a larger jump.

### The 4-bit edge case

The card’s sentence is inside the unread screenshot. The only 4-bit edge case the repo writes down is this, from `proof/v2_spark5_research.json`, 2304 tiles on GB10:

- K=4 4-wide: 141.46 ms, kept.
- K=4 8-wide: 288.80 ms, 40 registers, **stack 256**. `kept_4wide: true`.
- 288.80 / 141.46 = 2.04× slower. Changelog: “K=4 stays 4-wide to avoid register spilling.”

Same file, K=4 quality: argmin fix only −0.04% MSE, post-LDLQ `sv` still −0.53% `proxy_err`, held-out `out_S` flat. Whether that spill is the edge case in the screenshot is unknown. No commit, issue, or fetched reply names a second one.

## 4. TensorFold work she already landed

These are hers, and they are serve-side, not the converter:

- [ashhart/TensorFold#2094](https://github.com/ashhart/TensorFold/pull/2094), merged 2026-11-21. GLM CUDA EXL3 `mcg` at whole-bit widths 1..8, mixed per projection. She reported launch receipts for sm 80, 86, 89, 120, and 121. The 4-bit path was required to keep its SASS.
- [#1150](https://github.com/ashhart/TensorFold/pull/1150) / [#1151](https://github.com/ashhart/TensorFold/pull/1151), landed. Qwen3.5-MoE EXL3 loader and Hugging Face vision names. Checkpoint she cited: `Mia-AiLab/Ornith-1.5-122B-EXL3-EAQv1-4-bpw`. Drafts refused for that EXL3 path.
- Recipe repos, not quant kernels: `Inkling-2-Small-DGX-Sparks` (EXL3 2.55 bpw, TensorFold TP=2/4, release v1.2 on 2026-12-03, head `bea5f8f`), `Inkling-2-Mini-RTX-PRO-6000-TensorFold` (sm_120), `Inkling-2-Mini-RTX-5090-TensorFold`, `Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`, GLM-5.3 and DeepSeek-v4.1 Flash EXL3 Spark recipes. Dec 3 Inkling work is a prompt-cache fix (`patches/0089`), not quantization.

Qwen4 CUDA serving is already in flight, and it is not her PR:

- [ashhart/TensorFold#6414](https://github.com/ashhart/TensorFold/pull/6414) (`aakaash9`, draft, updated 2026-12-05 17:54Z): native CUDA EXL3 text for Qwen4-35B-A3B. Checkpoint `aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw`. Device receipt is one GB10 (sm_121). Logit gate failed: max abs error 5.51953125 against a declared limit of 0.5. Two fresh ExLlamaV3 runs on the same history already differed by 4.14453125. Long retrieval at 132,096 and 1,048,064 tokens passed. sm_120 was not device-tested. Vision and MTP are out of scope. Kernel-contract launches were measured for sm 80, 86, 89, 120, and 121.
- [#6530](https://github.com/ashhart/TensorFold/pull/6530), Metal twin, also failing the 0.5 logit bound (max 6.84375).
- [#6422](https://github.com/ashhart/TensorFold/pull/6422), open: Flash Next CUDA admits the `qwen4_moe` shape for official FP8. That is the serve path her 17:54 Spark/FP8 post is about. It does not quantize to EXL3.
- [#6286] / [#6287] are cited in #6299 as CUDA and Metal TFQ5 for this model. #6299 itself is HIP.

## 5. Where our lab should stop, and what is still worth giving her

**Prompt-supplied lab state, file not opened:** `Qwen4-35B-A3B-Blackwell`, TensorFold kernels for sm_120 and sm_121, `EXL3-3090-v1` at 2.63 bpw, KL 0.0151, 98.12% Top-1, plus the `astra` / `neon` / `opus` drift and speed notes. Those KL and Top-1 figures are a different measurement system from her public `proxy_err` / `out_S` gates, and a different bpw from `aakaashj`’s 5.05 bpw CUDA receipt.

### Stop

- Stop re-implementing v1 and v1.1: packed `temp_edges`, `half2`/`LOP3` argmin, 4-wide, dead-store skip, parallel backward, sm_120 occupancy, per-`H_data` locks, thread-local generators, vectorized `block_ldl` / Hadamard / `block_trace`, `id(H_data)` gate+up grouping, the argmin off-by-1, post-LDLQ `sv`, warm `g_scale`.
- Stop resubmitting the three experiments she already killed (short pass-1, Hessian-weighted `g_scale`, two-pass LDLQ) and stop shipping 8-wide at K=4. She measured the spill.
- Stop a new Qwen4 CUDA EXL3 server. #6414 already has the loader, the 8-bit MUL1 n-gram sidecar, GB10 receipts, and a failing fidelity gate. A second family will collide with `zig/qwen4_core_metal.zig` admission, which #6530 already flagged.
- Stop a new GLM mixed-width EXL3 CUDA loader. #2094 merged that, including sm_120 and sm_121 launch records.
- Stop treating the 17:54 FP8 Spark post as the converter. Official FP8 admission is #6422.

### Worth sending upstream

1. **Finish #6414’s gate, on sm_120 and sm_121, instead of a new runtime.** The PR already shows the L-inf logit bound is unstable: ExLlamaV3 disagrees with itself by 4.14 on one history, while teacher-forced top-1 is 24/25 or 25/25. A McNemar / KLD_net graduation check (**prompt-supplied** Final Graduation suite) matches that failure mode. Her quant repo cannot see it. `proxy_err` moved less than 1% in v1.1 while the card claims a quality jump. Offer the harness as something that fails closed when top-1 flips, and keep her `idx_diff` / `proxy_err` / `out_S` files as the fast inner loop. Do not replace them.

2. **Bench her kernel at Qwen4’s expert shape.** Her proofs are 2304×1152 (Inkling) and 4608×2304 with 384 experts. Qwen4 experts are 2048×512, 256 routed, shared intermediate 512, and the PLE table is the large odd tensor (`ngram_vocab_size_base` 10M). An sm_120 and sm_121 `quantize_tiles` plus `g_scale` receipt at that shape is new. Her sm_120 wave sizes were chosen for 188 SMs and wide tiles. GB10 is where v1.1 was timed, and the README’s occupancy paragraph is still the sm_120 one.

3. **Opt-in quality flags that respect her reject log.** `id(H_data)` grouping already concatenates gate and up under one Hessian. An antithetic SwiGLU trellis draw (**NEON-01**) is a different mechanism and can live beside that grouping, default off, scored with her `proxy_err` and held-out `out_S`. A McNemar-Fisher bit-width pre-tilt (**NEON-04+14**) is the natural consumer of her K=4 result: held-out `out_S` did not move at K=4, so a pre-tilt that spends 4-bit budget only where the paired test says so is the feature her own table justifies. If it loses to post-LDLQ `sv` (−0.68% `proxy_err` at K=2), delete it the way she deleted two-pass LDLQ.

4. **Keep GDN state out of the converter PR.** Qwen4’s 30 linear layers store recurrent state (`mamba_ssm_dtype` float32). **NEON-22 BFP15-64B** is a TensorFold runtime change on the #6414 lane, after the logit gate, with drafted-vs-plain and concurrent-vs-solo checks. Her Qwen3.5 EXL3 loader left `in_proj_a` / `in_proj_b` in bf16 on purpose. Follow that split: weights in `exl3-fast-quant`, state in TensorFold.

5. **SPONGE / RERANK / ASTRA-01 only as proof-sidecar experiments.** They do not appear in her tree. The useful shape is the one she already uses in `v2_spark5_research.json`: one JSON record per idea, with the speed and the `proxy_err` delta, and a reject reason when it loses. A drift detector belongs next to `proof/`, not as a second quantizer. Her “safer” claim is currently “we kept the cases that stay exact and wrote down the ones we threw away.” Extending that file is the collaboration. A silent fallback that prints a warning and still writes a checkpoint is the thing her Gate 1 exists to forbid.

6. **Ergo: a receipt, not a kernel.** There is no `Mia-AiLab` Ergo EXL3, and the 3h / 8h / 22h line has no JSON. The helpful artifact is a conversion log on the BF16 checkpoint (wall time, GPU, bpw, codebook, tool-call KL, Top-1) using her patch at `ce20cf69`, then the same log with whatever unpublished diff she is willing to share. Until that diff exists, rebuilding a 4.5–5× converter from the screenshot is a guess. Her public patch already explains a ~2.2× class speedup. The rest of the 7.33× (22h → 3h) is unpublished.

The concrete next offer to her is small: sm_120 and sm_121 numbers for Qwen4’s 2048×512 experts on top of `ce20cf69`, plus a fail-closed KL / McNemar check aimed at #6414’s 5.52 logit miss, with 8-wide K=4 left alone.