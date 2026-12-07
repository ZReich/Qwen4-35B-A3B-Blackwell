I'll search X, GitHub, Hugging Face, and Reddit for the Qwen4 answer-loop / test-time thinking trick and only cite sources I can verify.GitHub is full of same-day “Looped Qwen4” repos. I’ll open the ones that look like the source, then check Hugging Face, Reddit, and X for the original author and numbers.The recurrent-depth adapter points at Jason Titus. I’ll read his repos, the model card, and the write-up, and separately check whether a prompt-level “Wait” / self-verify loop is a different thing.The thing people are bolting onto Qwen4-35B-A3B is a recurrent-depth sidecar, not a chat template, "Wait" injector, or answer-text loop. The shipped v1.0 adapter does not clear a multi-seed gain. A file drop-in will not turn it on inside TensorFold.

## 1. Origin

One method accounts for the December 2026 wave. Two other public artifacts are different mechanisms. A prompt-level budget-forcing file for Qwen4 was not found.

### A. Jason Titus, Open-Channel pure recurrence (the one the forks run)

| | |
|---|---|
| Person | Jason Titus |
| X | His project blog links [x.com/jasontitus](https://x.com/jasontitus). X search is login-walled, so no specific post URL was opened. GitHub `twitter_username` is empty. |
| GitHub | [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) (created 2026-11-24, MIT, 475 stars; this repo started as Looped Qwen3.8-27B and now holds the Qwen4 trainer, vLLM plugin, and scorecard) and [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next) (created 2026-12-01, MIT, 25 stars) |
| Weights | [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), Hugging Face `createdAt` 2026-12-05T00:03:40Z, `license: mit`, 241 likes, `lastModified` 2026-12-07T00:38:35Z |
| Write-up | [blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth) |
| Files that actually run | `sushi/default_t3/` (22.8 MB, T=3, zero LoRA), `sushi/default_t2/` (22.5 MB), `mlx/default_t3/`, `mlx/default_t2/`, `ckpt_best.safetensors` (104.6 MB), `ckpt_best_alesha_v3.safetensors` (104.6 MB, what the vLLM plugin loads) |
| Plugin | `vllm_looped_qwen38/` inside `jasontitus/loopedqwen`, installed with `pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"` |

Prior scaffold he names, for the earlier Qwen3.8 loop rather than this Qwen4 checkpoint: Alexey, [x.com/superalesha](https://x.com/superalesha), [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), [alesha-pro/Strata](https://github.com/alesha-pro/Strata), MIT. Optional decode trick he stacks on top: LoopCD-Hidden, [arXiv:2610.02185](https://arxiv.org/abs/2610.02185) (Weihao Liu, Huangjie Zheng, Tianrong Chen, Rohit Dilip, Richard He Bai, Yizhu Jiao, Yuyang Wang, Ruixiang Zhang; submitted 2026-10-01). Titus calls those authors Apple's; the arXiv header does not.

Runners of his weights, not new methods:

- [internet-projects/looped-qwen4](https://github.com/internet-projects/looped-qwen4) — MLX tool plus `llama.cpp/qwen4exp-loop.patch` (~400 lines, 4 files, against llama.cpp `4066b9d`). Pinned sidecar revision `7b08957d`. Their README states TensorFold has no Qwen4 loop support.
- [beamivalice/sushi](https://github.com/beamivalice/sushi) — native `--loop` / `--loop-depth`, Zig `src/qwen4/qwen4_loop.zig`. Titus audited `35dc854`.
- [aiordanescu/Strata](https://github.com/aiordanescu/Strata) branch `qwen4-titus-loop`, and [aiordanescu/talus-public](https://github.com/aiordanescu/talus-public) branch `strix`.
- [joshhu/looped-qwen4-4spark](https://github.com/joshhu/looped-qwen4-4spark) — reproduction write-up (20 stars), training still in progress as of the README.

### B. Yian Wang, frozen-weight local-layer replay (different, and the measured GPQA move is down)

| | |
|---|---|
| Person | Yian Wang, independent |
| Repo | [ShokouP/looped-qwen4](https://github.com/ShokouP/looped-qwen4), paper text CC BY 4.0, December 2026 |
| Report | [Shokou1/looped-qwen4-report](https://huggingface.co/Shokou1/looped-qwen4-report) |
| Weights | [Shokou1 collection](https://huggingface.co/collections/Shokou1/looped-qwen4-35b-a3b-6b14dcff7612721c640595b9): `Looped-Qwen4-35B-A3B-2x-q4`, `3x-q4`, `2x-q3`, `3x-q3`. Each repo ships `llama-qwen4-loop.patch`. No trained mixer. |

This replays llama.cpp layers 20–23 two or three times on frozen Qwen weights. It is not Titus's L12–27 adapter.

### C. Training-free damped-Euler loop, and a separate v3 LoRA adapter

- [Zihao-Wu06/LLM-ThinkMore](https://github.com/Zihao-Wu06/LLM-ThinkMore), Apache-2.0, one commit, 2 stars. Wraps a Transformers model with `loopify()`. Published scores are Qwen3-4B only (SciQ 93.30 to 95.10, MMLU 68.35 to 69.34, GSM8K 85.90 to 87.34). It lists `qwen4_exp` (Qwen3.8-Flash-Next) as loadable. It publishes no Qwen4-35B-A3B AIME, GPQA, or LiveCodeBench number. Operator source: [arXiv:2605.23872](https://arxiv.org/abs/2605.23872).
- [xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B) is a different 600-step v3 adapter (854 tensors, pass-conditioned LoRAs). [tlpinney/exl3-looped-qwen4](https://github.com/tlpinney/exl3-looped-qwen4) (MIT) runs that adapter on stock ExLlamaV3. On a 6-problem reasoning slice, base scored 3/6 and T=2 and T=4 scored 0/6 because generation stopped inside `<think>` at 256 tokens with an empty answer.

### Not found

GitHub repository search for `Qwen4 "budget forcing" OR "Wait," s1` returned 0 repositories. No Qwen4 s1-style "Wait" injector, self-verify proxy, or answer-loop Jinja showed up as a popular artifact. Reddit's own search was blocked from this network. PullPush returned 0 submissions for `sliderforthewin`.

## 2. How Titus's loop works

Per token, prelude layers 0–11 run once (including the layer-2 3-gram PLE), core layers 12–27 run T times, coda layers 28–39 run once. T=2 or T=3 are the trained settings. Between passes, five small bridges mix the 4-stream HyperConnection state back into the next pass: one `HCWorkspaceEntry` (layer 27 into layer 12) and four `HCCrossPassMixers` (layers 15, 19, 23, 27). The winning `ckpt_best` is step 40 of Phase A, so every layer LoRA B is exact 0. The live sidecar is about 22.8 MB and about 11.4M parameters, 0.03% of 35B. Base Qwen weights stay frozen. Each core pass keeps its own QSA KV, indexer, and Gated DeltaNet recurrent/conv state.

That is latent recurrence inside one forward pass. It does not append "Wait", draft a second answer, or majority-vote samples.

It does require an engine that knows how to repeat those layers. A Jinja template or OpenAI proxy in front of stock TensorFold cannot do it. Working engines today are the vLLM plugin (`VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_CKPT`, `VLLM_LOOPED_CD_OMEGA`), sushi's Zig loop, the llama.cpp patch (`--shard looped-qwen4-loop.gguf` plus `--override-kv qwen4exp.loop.count=int:N`), Strata, and Talus. [internet-projects/looped-qwen4](https://github.com/internet-projects/looped-qwen4) lists TensorFold in the "no Qwen4 loop support" row, next to LM Studio and Ollama.

LoopCD-Hidden is a separate optional scalar (`ω`, default 0; Titus uses 0.15 at T=3). It contrasts the final recurrent state with an earlier pass at decode time. It is not the loop itself.

Untrained replay is a different and damaging operator. [LiRunGuo's audit](https://github.com/jasontitus/loopedqwen/issues/7) set the entry gate to 1 with mixers off and got held-out NLL 1.6602 and BFCL 0/120, against stock NLL 0.8542 and BFCL 112/120. On the real v1.0 checkpoint the entry gate is tiny (`|tanh(gs)|` RMS 0.0176), so pass 2+ is about 98.2% the layer-11 anchor.

Yian Wang's patch is smaller: only layers 20–23, no trained bridge, optional writeback into layer 24. On an RTX 5090 Laptop, 2× decode went from 13.223 ms/token to 14.105 ms/token (+6.67%), with +16.29 MiB cache per extra pass at 4K.

## 3. Scores and cost

The blog and the top of the model card still show a single-seed 681-problem run. The same card, updated by Titus on 2026-12-06/07, says that run does not hold.

Single-seed table he published (Qwen4-35B-A3B-FP8, one sample, stop-only grading). Stock T=1 versus looped T=3:

| Suite | Stock | T=3 | Delta |
|---|---|---|---|
| LiveCodeBench v6 (60) | 29/60 (48.33%) | 40/60 (66.67%) | +18.33 pp |
| LCB Hard 33 | 6/33 | 10/33 | +12.12 pp |
| AIME 2024 (30) | 26/30 | 28/30 | +6.67 pp |
| AIME 2025 (30) | 26/30 | 27/30 | +3.33 pp, −13.9% tokens (9,672 to 8,326) |
| BFCL (120) | 108/120 | 112/120 | +3.33 pp |
| Agentic planner (80) | 78/80 | 79/80 | +1.25 pp |
| HumanEval+ direct (164) | 127/164 | 128/164 | +0.61 pp |
| HumanEvalFix think (164) | 161/164 | 161/164 | 0 |
| Micro | 561/681 | 585/681 | +24 |

His own `d=1` control, mathematically the same as stock, scored 24/60 versus 29/60 on that same LiveCodeBench slice. That spread is the warning.

What replaced it, and Titus accepted these in the card and in [issue #7](https://github.com/jasontitus/loopedqwen/issues/7):

- [chenjiel, full LiveCodeBench, 454 problems](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/8): T=3 71.67% versus stock 70.87%, +0.80 pp, paired 95% CI [−0.2, +1.8].
- LiRunGuo, 1,066 paired trials, same plugin and grader: grand total 780/1066 versus 779/1066, +0.09 pp, +61/−60, McNemar p = 1.000. GPQA Diamond greedy: 156/198 versus 155/198, +0.51 pp, p = 1.000. AIME 2025, 4 seeds: 105/120 versus 101/120, +3.33 pp, p = 0.4545, tokens −3.0%. LiveCodeBench v6, 4×60: 145/240 versus 138/240, +2.92 pp, p = 0.3604. Greedy LiveCodeBench on the 60-slice went the other way: 34/60 versus 40/60.
- Titus's own 5-seed, 220-run re-audit: 62.73% versus 60.45%, +2.27 pp, 95% CI [−3.18, +8.18].
- Talus re-run on the card (UD-IQ4_XS, one sample): LiveCodeBench 38/60 versus 34/60; AIME 2025 26/30 versus 27/30. Strata Balanced: AIME 2025 24/30 versus 25/30.

His current recommendation on the card: run T=1. v2 (larger gates, multi-seed gates before release) is in training and is not a downloadable checkpoint.

There is no verified GPQA, AIME, or LiveCodeBench jump for Qwen4-35B-A3B that survives those audits. The larger jumps on his Qwen3.8-27B and Qwen3.8-Flash-Next posts are a different model and a different checkpoint. Do not paste them onto this one.

Decode cost, measured:

- [internet-projects](https://github.com/internet-projects/looped-qwen4), M5 Max, MLX 4-bit: 90 / 68 / 54 tok/s at T=1 / 2 / 3. T=3 is 1.67× the decode time. Peak memory 20.8 to 21.0 GB. GGUF Q4_K_XL Metal: 88 / 64 / 50 tok/s.
- Same README: MTP is off while that llama.cpp loop is on.
- Titus, 1× H100, vLLM, FP8: T=3 about 1,120–1,360 tok/s, T=2 about 1,490–1,740 tok/s. He does not publish the matched stock tok/s next to those two figures.
- LiRunGuo, A100 80GB: T=1 at 1,092 tok/s, T=8 at 240 tok/s (4.6×). T=4, T=6, and T=8 did not move BFCL (stayed 91.67–92.50%).
- Strata on the card: RX 6900 XT T=3 about 34 code / 30 prose tok/s versus 44 / 54 stock; RTX 5080 T=3 with MTP about 84–95 tok/s versus 51 without the drafter. Those MTP-on claims are that fork, not TensorFold.

Yian Wang's 4-layer replay is the opposite quality result: GPQA Diamond short-answer 81/198 down to 65/198 at full writeback (19 gained, 35 lost, exact McNemar p = 0.040). Half-strength writeback was 73/198. A 3× run on 156 items was 54 versus 66 for 1× (p = 0.134).

## 4. What an opt-in would be in `ZReich/Qwen4-35B-A3B-Blackwell`

[ZReich/Qwen4-35B-A3B-Blackwell](https://github.com/ZReich/Qwen4-35B-A3B-Blackwell) is a patch series on [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Zig + CUDA `flashnext`, Apache-2.0). The certified path is `flashnext` + DFlash2. TensorFold's README has no Qwen4 `--loop` flag. internet-projects already recorded that the engine does not run this sidecar.

A sidecar, Jinja file, or proxy script will not loop layers inside that server. The only add-on that leaves the speed recipe untouched is documentation that points at someone else's loop-capable server and stays off the TensorFold binary.

Concrete optional surface:

- `docs/looped-qwen4.md` — says the default server is unchanged; gives the HF download, the vLLM env vars, and the audit links; states v1.0's multi-seed effect is inside noise and v2 is unreleased.
- One row in `CREDITS.md`, same table shape the repo already uses.
- One README paragraph under an "optional, off the certified path" heading.

Do not vendor the safetensors. The adapter is MIT; `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8` stay Apache-2.0. Copying the llama.cpp patch or sushi's Zig into TensorFold is a new engine port, not an extras file, and it would sit under TensorFold's Apache-2.0 plus the upstream MIT notices.

CREDITS row:

| Project | Author | Link | License | How used |
|---|---|---|---|---|
| Looped-Qwen4-35B-A3B v1.0 recurrent-depth sidecar | Jason Titus (`jasontitus`, HF `sliderforthewin`) | [weights](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), [trainer](https://github.com/jasontitus/loopedqwen), [write-up](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth) | MIT (adapter and code). Base Qwen weights remain Apache-2.0 | Optional external loop. Not loaded by the TensorFold speed recipe. Cite the 2026-12-06 audit: full LiveCodeBench +0.80 pp, 1,066-trial paired p = 1.000. |

README wording that matches the evidence:

> Optional and off by default. Looped Qwen4 v1.0 (Jason Titus, MIT, https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) repeats layers 12–27 with a 22.8 MB bridge sidecar. TensorFold does not run that sidecar. The certified flashnext + DFlash2 path is unchanged. Independent replications put v1.0 within about 0–2 points of stock and not statistically separable (https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/discussions/8, https://github.com/jasontitus/loopedqwen/issues/7). v2 is not released.

A later in-process port would be a default-off TensorFold forward change: per-pass KV and GDN state for layers 12–27, load the 22-tensor sidecar, and a proof that flag-off matches today's bit-exact SHAs and tok/s. DFlash2-on-while-looping has no TensorFold measurement. That work does not belong in the current speed-recipe patches.

Gaps: no verified X post URL, and no verified Reddit thread.