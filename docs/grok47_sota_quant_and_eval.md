I'll verify the LoopCD release and the quantization frontier from primary sources, then draft the certification blueprint against what this lab already measures. No invented repos or scores.GitHub has several LoopCD repos, but none of the first page is the claimed 22.8 MB Qwen4 add-on. I'll chase the authors, the Apple paper, and the exact size claim next.The 22.8 MB artifact is Jason Titus’s sidecar, not a base-weight change. I’ll read the architecture spec and the independent rerun, then sweep the quant papers the same way.# Quantization Frontier Sweep, LoopCD Analysis & Final Intelligence Certification Blueprint (Grok 4.7 xhigh)

Sources were opened on 2026-12-05. Scores below are copied from those pages. Where a page was search-snippet only, or a repo flag was not on the page we opened, that is labeled. Nothing below is a lab measurement on TensorFold or EXL3.

## Access gaps

- X search itself returned the logged-out shell. The Titus thread was read through the Teapaw mirror of `https://x.com/jasontitus/status/2129020596189274305`, plus DuckDuckGo snippets. `@mushanchu1`'s profile page did load.
- GitHub code search requires login, so "22.8 MB" was not searchable in code.
- `local-ai-lab/SKILL.md` was not opened this session. Part 3 is a drop-in section, not a patch.
- ExLlamaV3 README does not mention `exl3-fast-quant`, `mcg`, or `shared_gu_in`. Those names are unverified here.
- CHALICE was not read past the search snippet and the PDF URL `https://arxiv.org/pdf/2612.04850`.
- QuaRot, AWQ, AutoRound, and BitNet abs pages were not re-opened. They are named only where another opened paper cites them, or marked as not re-fetched.

---

# Part 1 — The 22.8 MB middle-16 loop on Qwen4-35B-A3B

## 1. Who actually published it

The artifact author is **Jason Titus** (`@jasontitus`, Hugging Face `sliderforthewin`, blog `blog.tiltastech.com`). The release post is 2026-12-05 01:10 UTC:

- Thread: [https://x.com/jasontitus/status/2129020596189274305](https://x.com/jasontitus/status/2129020596189274305) (read via [Teapaw](https://teapaw.org/jasontitus/status/2129020596189274305))
- Blog: [https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/)
- Weights: [https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT on the blog; base Qwen4 card is Apache-2.0)
- Code: [https://github.com/jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) and [https://github.com/jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)
- Architecture plan: [docs/QWEN4_35B_LOOP_PLAN.md](https://github.com/jasontitus/loopedqwen/blob/main/docs/QWEN4_35B_LOOP_PLAN.md)
- Sushi sidecar spec: [docs/SUSHI_QWEN4_35B.md](https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md)
- Scorecard path cited by the blog: `docs/SCORECARD_QWEN4_35B.md` in `loopedqwen` (the card also points at `runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md`)

There is **no paper** for this sidecar. Academic LoopCD is a different method (below).

`@mushanchu1` (display name Close) is a real account: [https://x.com/mushanchu1](https://x.com/mushanchu1). GitHub user search for `mushanchu1` returned 0 users and `https://github.com/mushanchu1` is a 404. The profile posts visible on 2026-12-05 are a pinned 16 GB "uncensored Qwen4" thread (`status/2129019343703052345`, ~98K views) and unrelated Antigravity / GPT routing posts. They are not the 22.8 MB release. Chinese quote-posts tag `@mushanchu1` and `@jasontitus` together and describe Titus as an independent tester. That role split does not match the primary pages. Titus is the author of the weights, the blog, and the scorecard. The independent rerun in the thread is **Bojie Li** (`@bojie_li`), [status 2129159539996148167](https://teapaw.org/jasontitus/status/2129020596189274305).

Secondary write-up, useful only as a claimed-versus-verified frame: [explainx.ai, 2026-12-05](https://explainx.ai/blog/looped-qwen4-35b-a3b-22mb-adapter-livecodebench-claimed-vs-verified-december-2026).

## 2. What the 22.8 MB file actually is

`Qwen/Qwen4-35B-A3B` (`model_type: qwen4_moe`), from the model card and the loop plan:

- 40 layers = 10 macro-blocks of **3 Gated DeltaNet + 1 Qwen Sparse Attention**.
- `hidden_size = 2048`, HyperConnection `hc_count = 4`, so the residual highway is `4 × 2048 = 8192`.
- 256 routed experts, `top_k = 8`, `moe_intermediate_size = 512`, shared expert 512. Plan text: about **3.8B active** per token. The blog's marketing line says 3B active.
- 3-gram PLE at `ple_layer_ids = [2]`, about **20.5 GB**, inside the prelude. `max_position_embeddings = 1_048_576`.
- Heads 16 / KV heads 2 / `head_dim = 256`.

Loop geometry that shipped:

| Stage | Layers | Runs |
|---|---|---|
| Prelude | L0–L11, including PLE | once per token, frozen |
| Core | L12–L27, four macro-blocks, **12 GDN + 4 QSA** | T times |
| Coda | L28–L39 | once per token |

Effective layer-applications: 40 at T=1, 56 at T=2, **72 at T=3** (12 + 16×3 + 12). The plan's compute claim is about **+1.5B active parameters per extra pass**, experts shared by reference, **0 duplicate expert VRAM**.

The winning checkpoint is **Step 40, Open-Channel Phase A**, chosen by held-out NLL: `0.16205` (T=1) → `0.15474` (T=2) → `0.15450` (T=3), `loop_gain_t3 = +0.00755` nats. `lora_frozen = True`, so every Core and Coda LoRA `B` is exact 0. Phase B (steps 70–240 in the blog) moved validation NLL from `0.15450` to `0.15714`, so the selector kept Step 40. Stripping 342 zero LoRA pairs takes the sidecar from 69.3 MB to **22.8 MB**. The blog's count is about **11.4M BF16 parameters, 0.03% of 35B**, and **0 LoRA GEMMs at runtime**.

What those bytes are, from the card plus `SUSHI_QWEN4_35B.md`:

- One `HCWorkspaceEntry` (L27 → L12), rank 128, `s_hat_mode = "rms_match"`.
- Four `HCCrossPassMixers` at the QSA boundaries **L15, L19, L23, L27**, rank 128, `mixer_source = "core_exit"`.
- Sushi `default_t3`: `tensor_count = 22`, `coda_lora_layers = 0`. `default_t2` is 16 tensors / 22.5 MB.
- The training plan still describes 16 mixers plus rank-16 LoRAs on GDN/QSA, the shared expert, and the router. That is the Phase B recipe. The released 22.8 MB bundle is the Phase A bridge only.

Bundle table on the card:

| Path | Size | Runtime |
|---|---|---|
| `loop/` = `sushi/default_t3` | 22.8 MB | `beamivalice/sushi` v1.9.1, STQ or BF16 Cooler |
| `mlx/default_t3` | 23.4 MB | Hibana v4, full `delta_rms_match` keys (`gm_tanh`, `gamma_tanh`, `one_plus_dkappa_tanh`) |
| `ckpt_best_alesha_v3.safetensors` | 104.6 MB | vLLM plugin, multi-horizon T=1..8 |

Sushi `qwen4_loop.zig` whitelists keys. The 22.8 MB sushi bundle **folds tanh into `gm` / `gamma` / `one_plus_dkappa`** so current sushi loads it. Full v4 `delta_rms_match` is the MLX bundle plus a ~25-line sushi patch the author wrote up and upstream had not shipped in the audited commit `35dc854`.

The dominant gate already in sushi, quoted from their spec:

```text
s_hat = (aux / rms_s) * nw * s_scale
mixed = af + g_s * (s_hat - af)
```

v4 then RMS-matches the rank-128 residual `acc` onto the target stream before a small tanh gate (`|gm_tanh| ≈ 0.0021`, `|gamma_tanh| ≈ 0.0012` in the spec). `gs_tanh` on the main state mix is described as up to a few percent, not a large rewrite of the residual.

**LoopCD on this release is not the 22.8 MB.** It is Apple's training-free contrast, wired as `LoopCD-Hidden`, `ω = 0.15`, `loop_cd_ref = "first"`, per-stream RMS. Apple's formula ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185), Liu et al., Apple, 2026-10-01):

```text
h' = h_R + ω (h_R − h_1)     # LoopCD-Hidden, one coda+head pass
z' = z_R + ω (z_R − z_1)     # LoopCD-Logits, extra coda+head pass
```

Apple evaluated Ouro, Huginn, Parcae, and a looped Qwen3, on models **trained** to loop. Headline from that abstract: Ouro-2.6B-Thinking AIME 2024 pass@1 61.88% → 73.33% (LoopCD-Logits); Huginn HumanEval pass@1 22.56% → 31.71% (LoopCD-Hidden); half depth still matches full depth, −22.5% to −48.2% forward FLOPs. A second, earlier paper is POSTECH EMNLP 2026, [arXiv:2609.24196](https://arxiv.org/abs/2609.24196), code [byeonghoyu/LoopCD](https://github.com/byeonghoyu/LoopCD), Huginn + Ouro only, no Qwen4 weights.

Titus's Qwen4 loop is a **trained** hidden-state bridge on a frozen hybrid MoE. LoopCD is an optional decode-time extra on top. Treating "T=3 + LoopCD" as one intervention mixes two levers. On their own table they do not move every benchmark the same way.

## 3. The scorecard, exactly, and where the viral line compresses it

Author protocol: `Qwen/Qwen4-35B-A3B-FP8`, vLLM `0.19.1rc1`, symmetric stop-only grading, `max_tokens = 28,672` on coding/math, uncapped on tool / agentic / HumanEval. Single run per cell. `n` is small.

| Benchmark (n) | Stock T=1 | d=1 control | T=3 | T=3 + LoopCD ω=0.15 |
|---|---|---|---|---|
| LiveCodeBench v6 (60) | 48.33% (29/60) | 40.00% (24/60) | **66.67% (40/60), +14/−3** | 65.00% (39/60), **−14.5% tokens** |
| LCB Hard DSV4.1-33 (33) | 18.18% (6/33) | 30.30% (10/33) | 30.30% (10/33) | **33.33% (11/33)** |
| AIME 2024 (30) | 86.67% (26/30) | 86.67% | **93.33% (28/30), +2/−0** | 90.00% (27/30) |
| AIME 2025 (30) | 86.67% (26/30) | 93.33% (28/30) | **90.00% (27/30), −13.9% tokens** | 90.00% (27/30) |
| BFCL tool (120) | 90.00% (108/120) | 90.00% | **93.33% (112/120), +4/−0** | 92.50% (111/120) |
| Agentic State Planner (80) | 97.50% (78/80) | 100% | 98.75% (79/80) | **100% (80/80)** |
| HumanEval+ Direct (164) | 77.44% (127/164) | 78.05% | **78.05% (128/164)** | 78.05% |
| HumanEvalFix Think (164) | 98.17% (161/164) | 95.73% | 98.17% (tie) | 98.17% |
| Macro | 75.37% | 76.76% | **81.08%** | 80.88% |
| Micro / 681 | 561 | 561 | **585** | 584 |

Read of that table:

- The **+18.33 pp LiveCodeBench** number is **T=3 with LoopCD off**. T=3+LoopCD is 65.00% on that suite. The −14.5% token line belongs to T=3+LoopCD on LiveCodeBench, not to the 66.67% cell.
- AIME 2024 **+6.67 pp** is T=3. LoopCD lowers that cell to 90.00%.
- AIME 2025 **+3.33 pp and −13.9% tokens** is the T=3 row (9,672 → 8,326 tokens on the blog). One extra solved problem.
- BFCL +3.33 pp is T=3. Agentic 100% needs LoopCD (or the T=2+LoopCD arm). HumanEval+ is +1 item.
- "Zero regressions" is **7 suite-level wins, 1 tie, 0 suite-level losses** versus stock. It is not "no item got worse." LiveCodeBench T=3 is **+14 / −3** items. `@lu_huanyu37749` on the thread said this plainly.
- The d=1 control is the right scientific check, and it **fails equality on the sampled suites**. The blog says d=1 is bitwise identical to stock on temp-0 BFCL (108/120, +0/−0) and ties the 561/681 micro total. The same table shows LiveCodeBench d=1 at 24/60 versus stock 29/60, and AIME 2025 d=1 at 28/30 versus stock 26/30. `@0xE2E` and Bojie Li both flagged that. A control that should be the frozen model and is 8 points off on the headline suite means the headline gap is inside sampling noise until someone publishes seeds and per-item rows.

Other families, **author blog only**, each versus its own stock, different caps and different `n`:

| Family | Loop | LiveCodeBench | Other |
|---|---|---|---|
| Qwen3.8-27B dense, core L24–L39 | 60.0% → 80.0% (n=60 @ 28k in that row) | AIME 2025 70% → 90% | vLLM, mlx-serve. Separate README has an 80k scorecard with different cells (stock LCB 72.6% on n=175). Do not mix the two tables. |
| Qwen3.8-Flash-Next 180B-A6B, core L16–L31 | 57.5% → 80.0% (n=40 @ 24k) | AIME 2025 63.3% → 86.7% | ~268 MB adapter in the explainx comparison, different author path (`alesha-pro`) for one public Flash-Next loop repo |
| DeepSeek-V4.1-Flash 552B, core L24–L35 | 75.8% → 84.8% on the 33-item Medium+Hard slice @ 32k | hardest 13: 61.5% → 84.6% | Plan table also lists 1.75 bpw 57.6% → 75.8% on that 33 |

The Qwen3.8 README also claims the 240 MB v3.1 adapter, zero-shot, cut KL versus the 8-bit model from **0.217 to 0.160 (−26%)** on Prism 1.76-bit Bonsai, and a Hard-18 scoreboard on an M2 Max. That is author-reported, n=18, and it is **not** a Qwen4 EXL3 result.

## 4. The independent rerun

Bojie Li, same thread, about 6 hours later. Setup he disclosed:

- `ckpt_best_alesha_v3.safetensors`
- Author vLLM plugin on `vllm/vllm-openai:qwen4`
- `scripts/vllm_eval_v4_six_arm.py` at commit `33bc0da`
- Stratified LCB-60, author grader, xhigh, **temperature 0.6, top_p 0.95, top_k 20**, cap 28,672, LoopCD off
- Three runs: author seeds `42+i` plus two shifted seeds
- He changed three serve flags versus the card: `--attention-config` instead of `--indexer-kv-dtype`, compile `mode: 0`, explicit `--tokenizer-mode qwen4 --reasoning-parser qwen4`

| Suite | Published stock → T=3 | Li means (3 runs) stock → T=3 | Paired T=3 vs stock |
|---|---|---|---|
| LCB v6 / 60 | 48.3 → 66.7 | **61.1 → 60.0** (stock runs 60.0, 56.7, 66.7; T=3 runs 56.7, 58.3, 65.0) | 14 wins, 16 losses |
| AIME 2024 / 30 | 86.7 → 93.3 | 91.1 → 90.0 | 2 and 3 |
| AIME 2025 / 30 | 86.7 → 90.0 | 88.9 → 91.1 | 3 and 1 |

Same-arm noise: 6–12 of 60 LCB items flip between two stock runs; 1–3 of 30 on AIME. AIME 2025 mean tokens were about **5% higher** at T=3 in his runs. About **27% of LCB items hit the cap inside the reasoning block in every arm**. No author reply is in the mirror we read. Explainx's summary (~61% vs ~60%) matches these means.

This does not prove the architecture is empty. It does prove the published +18 pp is **not confirmed**, and that a single 60-item sampled run cannot carry it. Protocol mismatches that could still matter: greedy versus temp 0.6, cap 28,672 versus the plan script's 32,768, FP8 kernel, chat template, and whether `alesha_v3` is the exact scorecard checkpoint. Li asked those questions in public. Until per-item rows are diffed, the lab should treat +18.33 pp as a hypothesis.

## 5. GDN state versus QSA KV, and whether a loop can heal 2-bit / 3-bit

The plan states the vLLM runtime keeps **per-pass isolated** `QSACache`, QSA indexer cache, and **Gated DeltaNet recurrent state**. Combined with the mixer placement, the dataflow is:

- Prelude (L0–L11) runs once. PLE is not inside the loop.
- Each extra pass re-executes L12–L27 on the **same frozen weights**.
- The only learned path from pass `p` into pass `p+1` is the 8192-wide HyperConnection: workspace blend at the core entrance, and a mixer after each in-loop QSA (L15, L19, L23, L27).
- GDN layers sit between those boundaries. Their recurrent state is **not** the bridge. If the engine does what the plan says and isolates state per pass, pass 2 does not continue pass 1's delta memory. It starts a pass-local recurrent state and sees the previous pass only through the HC residual. If an engine instead carries one GDN state across passes, that is a different model than the one they trained, and the rank-128 gates are the wrong interface.
- QSA KV is the part that grows with sequence. Four of the ten QSA layers are inside the loop. The other six run once. If each pass has its own cache and the layers are similar width, QSA KV scales as `(6 + 4T) / 10`: **1.4× at T=2, 1.8× at T=3**. Indexer cache scales the same way on those four layers. GDN state is O(batch × loop-GDN-layers × state), times T if isolated, and does not grow with context. At 256k–1M the KV term dominates the 22.8 MB weights by orders of magnitude.
- Router: the same top-8-of-256 gate runs again on each pass. Off-policy traces were an author-stated failure mode because pass 0 and pass 1 route to different experts. A quantized router that already disagrees with FP16 will be consulted T times.

Latency arithmetic, not a benchmark: 72/40 = **1.8× layer-applications per token**. A 14.5% token cut leaves about **1.54× wall time** if the band is the whole cost and tokens fall that much. Zeke's reply on the thread is the same ratio. It pays for itself only when tokens fall by more than ~1.8×. The only public "faster" anecdote is **not Qwen4**. `@Beamsters1` ([status 2129047508437565876](https://teapaw.org/jasontitus/status/2129020596189274305)) ran **DeepSeek-V4.1 STQ 1.75 bpw**, 4 LiveCodeBench items, Sushi, M5 Max 128 GB, and said 3 loops + LoopCD was 2× faster and almost 3× fewer tokens than stock. Four items, one quant family, one machine.

**Can this recover intelligence lost at 2-bit or 3-bit on TensorFold + EXL3?** No evidence says yes, and the mechanism says it mostly cannot.

1. Sushi `qwen4_cooler.zig` **rejects legacy affine-EXL3 and MXFP4** packs. The 22.8 MB sidecar is validated on STQ, BF16, and the author's FP8 vLLM path. There is no public TensorFold run.
2. The loop does not restore base weights. It replays them. [llama.cpp PR #33685](https://github.com/ggml-org/llama.cpp/pull/33685) (open as fetched, `fish2lab`, 2026-12-04) measured Qwen4-35B-A3B on an RTX PRO 6000 Blackwell, WikiText-2, 512 ctx, 40 chunks, PLE offloaded to CPU. Unprotected `Q2_K`: mean KLD **0.9454**, same-top-1 **64.2%**, PPL ratio **1.88**. Flooring `hc_*` to `Q8_0` and leaving `ssm_beta`, `ssm_alpha`, and `ple_conv1d` in BF16 (~7.9 MB): mean KLD **0.4581**, same-top-1 **74.3%**, PPL ratio **1.22**, file 23.26 → 23.50 GiB. Keeping all `hc_*` in BF16 matches that KLD and **loses 2.7–3.9% decode** on an A100. The damage is in the control tensors the loop does not replace. Replaying a broken GDN gate three times does not un-quantize it.
3. The closest "low-bit + loop" numbers are author-only, other quantizers, other models: Qwen3.8 Bonsai KL on a toy set, and DeepSeek 1.75 bpw on 33 items. Li's FP8 rerun already shows no T=3 gain. Healing EXL3 is a hypothesis that has to clear Part 3, not a technique to build a climb loop around.

`<=24 GiB` math for this model:

- PR #33685 file sizes, PLE included: `Q4_K_M` **33.59 GiB**, protected **33.75 GiB**. `Q2_K` **23.26 GiB**, protected **23.50 GiB**. A 24 GiB resident budget that keeps PLE on device is a 2-bit file, and even the protected one still has KLD 0.46.
- PLE is ~20.5 GB and runs once, in the prelude. Offloading `per_layer_token_embd` to CPU (what that PR did) or streaming it from SSD (what the Titus plan describes for MLX) is what makes a non-lobotomized trunk fit. Under a 24 GiB **VRAM** cap, PLE offload is the whole ballgame. The 22.8 MB adapter is noise next to it.
- After PLE offload, a 3–4 bpw trunk of the non-PLE weights can fit in 24 GiB. Q4 with PLE resident cannot.
- T=3 then adds ~1.8× the in-loop QSA KV, not 3× the whole model. On a 1M-context claim, KV still blows a 24 GiB budget long before the adapter matters. sm_120 (RTX PRO 6000, 96 GB) and sm_121 (GB10, 128 GB unified) can hold the trunk easily. The 24 GiB figure is a recipe cap, not the card's memory.

Practical lab stance: do not port the sidecar onto EXL3 until (a) `hc_*` / `ssm_*` / `ple_conv1d` are at Q8 or BF16, (b) per-pass GDN state and per-pass QSA KV match the plan, (c) a temp-0 d=1 control matches stock item-for-item, and (d) the graduation suite shows a McNemar win against the same quant with the loop off. The FP8 single-run table is not that evidence.

---

# Part 2 — Quantization frontier, late 2026

White space at the bottom is where TensorFold + EXL3 on sm_120/sm_121 and Qwen4's GDN/QSA/HC/PLE stack is actually empty. Rows are "already shown" only when this session opened a primary page.

## Unsloth Dynamic 2.0 / 3.0 / V3.1

Page: [https://unsloth.ai/docs/basics/dynamic-3.0-ggufs](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs). HF trunk used by PR #33685: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

**Shown.** Dynamic v2.0 (the long section of that same doc) is per-layer type selection plus a chat-heavy calibration set, PTQ only, and they argue KL plus flips, citing [arXiv:2407.09141](https://arxiv.org/pdf/2407.09141) ("Accuracy is Not All You Need"). Their Gemma 3 27B table: dynamic Q4_K_XL 71.47% MMLU 5-shot at 15.64 GB versus their reported Google QAT Q4_0 at 70.64% / 17.2 GB. Dynamic v3.0 claims **>10% top-1 at the same size** versus other Qwen3.8-27B providers, with a higher-quality agentic/chat/multilingual imatrix, still no QAT. They define Divergence-300 @32: 300 held-out prompts, greedy, 32 tokens, versus BF16. V3.1 (Nov 2026) is what they call current for Qwen3.8-27B, DeepSeek-V4.1-Flash-1017, and Qwen3.8-Flash-Next: "10–15% increased accuracy and 50% less token usage" versus other quants of the same size, and they say it beats their own UD3, ExLlama-3, and GSQ-RCO on the Qwen3.8-27B plot. Cited V3.1 points: Qwen3.8-Flash-Next 1-bit **54.0% DeepSWE v1.1**, **68.3% Terminal Bench 2.1**; DeepSeek-V4.1-Flash IQ1_S **65.8% / 69.5% / 51.5%** on DeepSWE, Terminal Bench 2.1, Automation Bench v1.0.6.

**Already failed, in their own words.** Below `UD-Q2_K_XL`, Divergence-300 @32 falls from about 25% to **under 8–10%**. Tool calling breaks. They tell users not to use 1-bit for agentic work, to force thinking on, and to set `presence_penalty = 1.5` because of loops. A 77% top-1 recovery coexists with that 8% multi-token number. Wikipedia imatrix overfits Wikipedia KL. Perplexity hides flips. MTP is stripped from quants under `UD-Q2_K_XL`.

**Doc conflict.** The Dynamic page says a better Dynamic "will be applied to Qwen4." A DuckDuckGo snippet of [their changelog](https://unsloth.ai/docs/new/changelog) says Qwen4-35B-A3B Dynamic v3.1 GGUFs are already out. PR #33685 used an Unsloth BF16 plus `imatrix_unsloth.gguf_file` and still needed a hand-written `hc_*` floor. Assume the Qwen4 GGUF exists and that hybrid control tensors are not yet a solved Dynamic recipe.

## ExLlamaV3 / EXL3 / QTIP

Repos: [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), QTIP paper [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) (Tseng et al., NeurIPS 2024 Spotlight, v4 2025-06-18), code [Cornell-RelaxML/qtip](https://github.com/Cornell-RelaxML/qtip). README also points at QuIP# as [arXiv:2402.04396](https://arxiv.org/abs/2402.04396).

**Shown.** EXL3 is a consumer QTIP: trellis-coded quantization, Hessians on the fly, fused Viterbi, one bitrate flag (`convert.py -b`), 2–8 bit cache quant, tensor-parallel and expert-parallel, CPU offload. The README's architecture table includes DeepSeek V4, Qwen 3.5 / 3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`), Inkling 2, Nemotron-H, GLM 5.x. It does **not** list `qwen4_moe` / Qwen4-35B-A3B. QTIP's contribution is a hardware-shaped trellis so vector-quant dimension is not capped near 8.

**Failed or blocked for this lab.** Sushi will not load an affine-EXL3 Qwen4 pack into the loop runtime. No opened page shows EXL3 numbers on Qwen4 GDN+QSA+HC. Flag names `exl3-fast-quant`, `mcg`, `shared_gu_in` were not on the README.

## ik_llama.cpp

[https://github.com/ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp). README "Latest News" stamp **2026-11-17**. Fork last synced with upstream **August 2024**. Maintained backends: CPU AVX2/NEON and CUDA. ROCm, Vulkan, and Metal are explicitly unsupported by the maintainers.

**Shown.** IQK / trellis / ternary types, Gyro trellis (`TQ2_T`, `TQK6/7`, `TQP5–7`, PR 2812), Q2_0 and PQ2_0 CUDA, fused GDN, MLA, MTP, DFlash, MoE expert cache. Qwen-3.8-Flash-Next PR 2365, DeepSeek-V4/V4.1 PRs 2165 and 2455, sparse FA for `qwen4exp` PR 2738. **Blackwell NVFP4:** PR 2868 native W4A4 via `--nvfp4-precision`, PR 2858 `NVFP4_KS` to load mainline/NVIDIA NVFP4 GGUFs. The README says "CUDA Blackwell." It does not say sm_120 versus sm_100 versus sm_121.

**Already failed.** `-rtr` repacks CPU-resident tensors to row-interleaved format and then **forces k-quant GEMMs onto the CPU** even when the GPU should have run them. Unsloth `*_XL` GGUFs that contain f16 tensors are called out as likely broken. Graph-parallel plus `--cpu-moe` has produced gibberish unless `-cuda graphs=0`. A vanilla Release build on AVX-512 silently stays on the AVX2 IQK path unless `HAVE_FANCY_SIMD` is on.

## llama.cpp mainline, PR #33685

[https://github.com/ggml-org/llama.cpp/pull/33685](https://github.com/ggml-org/llama.cpp/pull/33685). Open in the page we fetched. Not described as merged.

**Shown.** On Qwen4-35B-A3B, quantizing `hc_*`, `ssm_beta`, `ssm_alpha`, and `ple_conv1d` at low bits is the quality cliff. Q4_K_M master mean KLD 0.1025, same-top-1 87.64%, 33.59 GiB, BF16 PPL 6.5091. The Q8 floor on `hc_*` plus BF16 control tensors: KLD 0.0944, same-top-1 88.03%, +164 MiB, and tg128 on A100 **+0.3% to +1.0%** versus master (about 119–120 tok/s). Q2_K numbers are in Part 1. All-BF16 `hc_*` matches KLD and slows decode.

**Failed.** "Leave every control tensor in BF16" is the wrong default: almost no KL win over Q8, measurable decode loss. "Let the global ftype quantize `hc_*`" is how Q2_K hits KLD 0.95.

Follow-ups visible on that page: PrismML port draft, a closed Vulkan empty-output bug on a long Qwen4 prompt ([issue #33763](https://github.com/ggml-org/llama.cpp/issues/33763)). No merged sm_120 EXL3 path.

## NVIDIA ModelOpt / NVFP4 / MXFP4 / FP8

[https://github.com/NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer). NVFP4 intro blog linked from the README: [2025-06-24](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/).

**Shown, from the README news list.**

- W4A4 NVFP4 PTQ **plus QAD** on Qwen3.6-35B-A3B: up to **1.30×** vLLM throughput versus BF16, **3.1×** smaller, accuracy recovery attributed to QAD. Tutorial in-repo.
- GLM-5.3-Flash: IQ2_S experts with NVFP4 down-projections **match the FP8 checkpoint without training** at under half the size. All-IQ2_S loses long context; **QAD** is what they say brings it back ([2026-10-28 blog](https://nvidia.github.io/Model-Optimizer/announcements/20261028-glm53-flash-iq2.html)).
- Nemotron 3 Ultra 550B NVFP4: README cites up to **5.9×** decode-heavy throughput versus GLM-5.1 754B FP4 while matching BF16 accuracy. That is an NVIDIA blog claim, not a number we re-ran.
- Scale learning for NVFP4 block scales (2026-09-16), local-Hessian weight scales (2026-09-09), AutoQuant mixed precision (2026-08-24), AutoQuant KV (2026-10-08).
- Deploy targets they name: SGLang, TensorRT-LLM, TensorRT, vLLM.

CHALICE search hit, PDF not read: [https://arxiv.org/pdf/2612.04850](https://arxiv.org/pdf/2612.04850), title "Hardware-Legal Code and Scale Optimization for FP4 Quantization." Snippet: MXFP4 is one E8M0 scale per 32 weights; NVFP4 is one E4M3 scale per 16 plus an FP32 multiplier; illegal scales change code boundaries. Treat the abstract as unread.

**Already failed.** Plain W4A4 NVFP4 is described as the thing QAD has to repair. All-IQ2_S without QAD loses long context. FP4 codebooks that ignore the legal scale grid are the problem CHALICE claims to attack. None of these recipes are a Qwen4 hybrid GDN/QSA measurement.

SVDQuant / Nunchaku ([arXiv:2411.05007](https://arxiv.org/abs/2411.05007), v4 2025-11-08) is a **diffusion** W4A4 result: 12B FLUX.1, 3.5× memory, 3.0× versus W4A16 on a 16 GB 4090, and 3.1× on an RTX 5090 using NVFP4. It is not an LLM hybrid-MoE recipe. Useful kernel idea (fuse the low-rank outlier branch). Wrong domain to copy numbers from.

## Academic and indie methods

| Method | What an opened source actually says | Dead end already in that source |
|---|---|---|
| SpinQuant, [arXiv:2405.16406](https://arxiv.org/abs/2405.16406), ICLR 2025, [facebookresearch/SpinQuant](https://github.com/facebookresearch/SpinQuant) | Learned rotations. W4A4KV4 gap to FP on Llama-2-7B zero-shot is 2.9 points. Beats LLM-QAT by 19.1 and SmoothQuant by 25.0 on that setup. Random rotations vary by up to 13 points. On Llama-3-8B, reduces the QuaRot gap to FP by up to 45.1% relative. | Random Hadamard is not "the" rotation. Some random rotations are much worse. Results are dense Llama, not GDN/QSA. |
| FlatQuant, [arXiv:2410.09426](https://arxiv.org/abs/2410.09426), ICML 2025 | Learnable Kronecker affine per linear, fused kernel. Claims <1% drop W4A4 on Llama-3-70B, +7.5% versus SpinQuant, up to 2.3× prefill and 1.7× decode versus FP16. | Same dense-Llama scope. Affine overhead is why they had to fuse. An unfused port will lose the speed claim. |
| HIGGS, [NAACL 2025](https://aclanthology.org/2025.naacl-long.543/), [HF docs](https://huggingface.co/docs/transformers/quantization/higgs) | Data-free Hadamard + MSE-optimal grids. Beats NF4 in the data-free setting. | Data-free grids still lose to a real Hessian / imatrix method once you are allowed a calibration set. Not a hybrid control-tensor story. |
| CurveTQ, [OpenReview](https://openreview.net/forum?id=5n4xeaG7bM) | Snippet: curvature-weighted trellis, rotation-free, claims to beat QTIP and Proteus at 2 bits and decode faster. PDF not read. | Do not adopt the "rotation is unnecessary" claim until the PDF and a Qwen4 KLD are in hand. QTIP's rotations exist because weights are incoherent only after a transform. |
| ParetoQ, [arXiv:2502.02631](https://arxiv.org/abs/2502.02631), NeurIPS 2025 PDF linked from search | Unified 1 / 1.58 / 2 / 3 / 4-bit QAT comparison. Snippet of the camera-ready: binary hurts; ternary, 2-bit, and 3-bit tie and often beat 4-bit. Full PDF not read. | "4-bit is always the accuracy-optimal point" is not what their scaling law says. "1-bit PTQ keeps agent skill because top-1 looks fine" is contradicted by Unsloth's own Divergence-300. |
| SelfQuant, [arXiv:2611.40586](https://arxiv.org/abs/2611.40586) | Snippet: frozen BF16 model quantizes itself, no stronger teacher, eight independent runs. Abstract not fully read. | A self-quant loop that grades itself on KL-to-self will reward imitation of its own errors. It still needs an external McNemar suite. |
| Apple LoopCD + POSTECH LoopCD | Training-free contrast **on models trained as loops**. Numbers in Part 1. | Applying the formula to a non-looped model with no bridge is not the paper. Titus had to train gates. Austin DeWolfe's skepticism on the thread is the right prior until a seeded rerun exists. |
| AWQ, AutoRound, BitNet | Not re-fetched this session. AWQ remains the activation-scale PTQ baseline. AutoRound is Intel's sign-round PTQ. BitNet-class results are **trained** ternary, which ParetoQ separates from PTQ-to-1-bit. | Do not spend PRO 6000 hours PTQ-ing a dense Qwen4 trunk to 1.58 bits and expecting BitNet papers to apply. Unsloth already measured that collapse on a newer model. |

## White space that is actually open for this lab

These are gaps in the pages above, not a feature list.

1. **Hybrid control-tensor policy inside EXL3 / TensorFold.** Mainline llama.cpp just learned `hc_*` wants Q8 and `ssm_beta` / `ssm_alpha` / `ple_conv1d` want BF16. EXL3's public table does not include `qwen4_moe`. A trellis that is allowed to spend bits on those tensors, and is forbidden from trellising them, is unpublished.
2. **sm_120 and sm_121 kernel parity for that policy.** ik's NVFP4 note says Blackwell, not sm_120 versus sm_121. ModelOpt's Qwen NVFP4 tutorial is Qwen3.6, deployed through vLLM. A QTIP/EXL3 decode kernel that is fast on both the RTX PRO 6000 and the GB10, for GDN recurrent state plus QSA indexer KV, is not in these READMEs.
3. **PLE residency as a first-class quant decision.** 20.5 GB at one layer. Every 24 GiB recipe is a PLE-offload recipe. Nobody in the opened docs publishes KLD and router Jaccard with PLE in BF16-on-CPU versus PLE quantized. That interaction is the lab's, especially on unified GB10 memory where "offload" is just a bandwidth placement.
4. **Per-pass state contracts for low-bit loops.** Isolated GDN state and isolated QSA KV at T=3, on already-quantized weights, with a temp-0 d=1 bitwise check. Sushi forbids EXL3. vLLM numbers are FP8 and unreproduced. This is the experiment, and it is cheap to **disprove** (Part 3, loop-off versus loop-on, same quant).
5. **QAD aimed at routers and GDN gates, not at all linears.** NVIDIA's own writeups say QAD is what saves NVFP4 and all-IQ2_S long context. A full QAD of 35B is out of scope for a climb. A QAD or LoRA-QAT that touches only `hc_*`, the router, and GDN decay/gates, then folds back into an EXL3 pack, is not a recipe on the Unsloth or ModelOpt pages for this architecture.
6. **Calibration that matches the failure.** Unsloth moved imatrix off Wikipedia because Wikipedia KL lied. Qwen4 fails on tool calls, long GDN state, and expert identity. An imatrix / Hessian set built from BFCL traces, 32k GDN rollouts, and router-disagreement prompts is the calibration analog of their Divergence-300, and it is not shipped for `qwen4_moe`.

Do not redo: global 1-bit PTQ for agentic use, all-BF16 `hc_*` for speed, Wikipedia-only imatrix, perplexity-only gates, `-rtr` on k-quant MoE offload, EXL3 packs inside current sushi, or a T=3 sidecar as a substitute for protecting control tensors.

---

# Part 3 — Final graduation suite

Run this **once**, after the recipe is frozen and the speed work is done. Climb loops stay on a cheap proxy (a few hundred KLD tokens and a 32-item smoke). A recipe that skips this and ships on tok/s is a fail even if tok/s is the best number in the lab.

Reference arm is always the **same architecture, same prompts, same seeds, temp 0 unless the suite's official protocol forces sampling**. For Qwen4 that reference is BF16 or the official FP8 checkpoint with PLE placement recorded. A 2-bit recipe is also scored against the best existing ≤24 GiB public pack (protected Q2_K from PR #33685's recipe, or the Unsloth GGUF at the same file size), not only against BF16.

### Tiers and time

Estimates, not measurements. The only decode number we opened is PR #33685's A100 Q4 tg128 ≈ **119 tok/s**. PRO 6000 was used there for KLD, without a published tg128. Scale after the first real `llama-bench` on each box. Spark will differ by bandwidth, not by the gate.

| Tier | Contents | When | Planning budget, one arm, PRO 6000 |
|---|---|---|---|
| Smoke (not graduation) | 40-chunk WikiText KLD at 512, 32 fixed prompts, temp 0 | every climb | under 30 min |
| **Fast graduation** | Rows F below | every candidate that might ship | about half a day once tok/s is known; KLD itself is the same order as the PR's 40 chunks |
| **Thorough graduation** | Rows F+T | the one recipe you intend to keep | a day to two on one GPU if caps are 8k–16k; the author's 28k cap with a 27% truncation rate (Li) turns LCB into an overnight run per arm |

Li's observation matters: at a 28,672 cap, 27% of LCB-60 never left the reasoning block. Graduation uses a **pinned cap of 8,192** for the fast tier and **16,384** for thorough, records the fraction that hit the cap, and **fails the run** if the candidate's cap-rate exceeds the reference by more than 5 points. Publishing a higher score that came from a longer leash is not a pass.

### Composition

Harnesses that already exist, pinned by commit in the result JSON: `evalplus` (HumanEval+, HumanEvalFix, MBPP+ if thorough), LiveCodeBench's own grader on a **checked-in id list**, BFCL v3 AST, `lm-eval` only for GPQA Diamond and MATH-500, plus the lab's paired script for KLD and McNemar. No new benchmark code inside the model repo.

**Fast (F)**

- Coding: LiveCodeBench v6 **stratified 60**, ids checked in, temp 0, cap 8192. Overlap with the Titus 60 is fine only if the id file is committed. HumanEval+ **164**, greedy, EvalPlus.
- Tools: BFCL v3 **120**, temp 0. One lab JSON-schema set of **40** (valid JSON, required keys, no extra keys) and one unified-diff set of **40** (patch applies, tests still pass).
- Math: AIME 2024 **and** 2025, 30+30, temp 0, `\boxed{}` only. MATH-500 stays in thorough.
- Forensics, all paired against the reference on one pinned prompt file of **≥400** short completions (the fast McNemar set can be these 400 plus the graded items):
  - `KLD_net = mean(KLD) − η_0`, where `η_0` is the engine+chip noise floor measured by running the **reference against itself** on that box (two loads, same weights). A second PRO 6000 load is not allowed to use the Spark's η_0.
  - Same-top-token % at the argmax, and top-5 overlap.
  - Paired McNemar on every graded item: `n_01` = reference wrong and candidate right, `n_10` = reference right and candidate wrong. Exact two-sided test. Publish the 2×2, not just accuracy.
  - MoE router Jaccard: mean over layers of `|top-8 ∩ top-8| / |top-8 ∪ top-8|` on 128 pinned tokens.
  - GDN state relative RMS versus BF16 at **512** tokens and at **32,768** tokens, loop band and non-loop band separately.
  - Needle: **one** pass at **256k**, 8 needles, temp 0. Not 1M.

**Thorough (T), added on top**

- LiveCodeBench v6 full public set at cap 16,384, still temp 0, plus the 60-id slice reported separately so it stays comparable.
- HumanEvalFix and MBPP+ via EvalPlus.
- GPQA Diamond (198) and MATH-500 via `lm-eval`, temp 0, official extraction.
- McNemar expanded so the graded-item union is **≥500**.
- Needle at **512k**. **1M only if the recipe claims 1M.** Eight needles, must include a needle placed inside a GDN-heavy region of the prompt, not only at the start.
- If the recipe is a loop: a third arm, **same weights, T=1 / d=1**, must match the reference **item-for-item** at temp 0 on BFCL-120 and on the 400-prompt set (zero mismatches). Titus's own sampled d=1 gap is why this is a hard gate.

### Pass, warn, fail

Two classes. A ≤24 GiB recipe that loses to BF16 on AIME and passes every budget gate is a **budget pass**, and the report must say so. It is not an intelligence pass.

**Quality class** (Q4-equivalent and up, or any recipe marketed as "no loss"):

| Gate | Pass | Warn | Fail |
|---|---|---|---|
| `KLD_net` mean, 512, ≥40 chunks | ≤ 0.05 | (0.05, 0.10] | > 0.10, or p99 > 1.5 |
| Same-top-token | ≥ 88% | [85, 88) | < 85% |
| McNemar vs reference | `n_10 ≤ n_01` and exact p ≥ 0.05 on harm, on every suite with n ≥ 30 | harm not significant but `n_10 > n_01` | exact p < 0.05 **and** `n_10 ≥ n_01 + 8` on any suite, or `n_10 / n > 0.05` on the ≥400 set |
| LCB v6 pinned 60, temp 0 | drop ≤ 1 item vs reference | drop of 2 items | drop ≥ 3 items, or cap-rate +5 points |
| AIME 2024+2025 (60) | drop ≤ 1 problem | drop of 2 | drop ≥ 3 |
| BFCL 120 | drop ≤ 2 | drop of 3 | drop ≥ 4, or any illegal-JSON increase |
| Router Jaccard | mean ≥ 0.90 | [0.85, 0.90) | < 0.85 |
| GDN state rel RMS | ≤ 0.02 at 512 and ≤ 0.05 at 32k | up to 2× those | above 2×, or any non-finite state |
| Needle 256k | 8/8 | 7/8 | ≤ 6/8 |
| Loop d=1 control, if present | 0 mismatches vs reference at temp 0 on BFCL and the 400-set | — | any mismatch |

**Budget class** (file or resident set ≤ 24 GiB, PLE placement declared):

Compare to the **best same-size baseline you actually ran**, not to a blog. Fail if any of these hold:

- `KLD_net` worse than that baseline by > 0.02, or worse than protected-Q2_K's published 0.46 mean KLD **without** beating it on McNemar.
- McNemar `n_10 ≥ n_01 + 8` with exact p < 0.05 against that baseline.
- LCB-60 drop ≥ 3 items, or AIME drop ≥ 3, or BFCL drop ≥ 4, versus that baseline.
- Router Jaccard < 0.80, or GDN rel RMS at 32k > 0.15, or needle 256k ≤ 5/8.
- 1-bit or sub-Q2 marketed for tools. Automatic fail. Unsloth's Divergence-300 already showed why.

Warn on a budget recipe is "shipable for local chat, not for the agent harness." Pass means it beat the same-size baseline on KLD **and** did not lose McNemar.

Speed is recorded and **cannot** promote a Warn to a Pass. A Fail on McNemar or on GDN state is a Fail even if tok/s doubled.

### Negative controls the suite must include

Each control is a command that must exit non-zero or flip the gate to Fail. If it passes, the harness is broken.

1. Score a model against itself with a **shifted** tokenizer or a swapped chat template. `KLD_net` and McNemar must Fail.
2. Inject a one-layer router shuffle. Jaccard must Fail. Accuracy-only must not be the only red light (it might stay green).
3. Drop `hc_*` to the global Q2 type on a known-good Q4 pack. KLD must move from the ~0.10 band toward the PR's 0.95 band. If it does not, the KLD prompt file is not sensitive to this model.
4. For a loop recipe, run d=1 and require byte-identical temp-0 BFCL. The Titus table's 24/60 versus 29/60 would be a Fail under this gate. Good.

### Drop-in section

Paste the fenced block into `local-ai-lab/SKILL.md` as its own section. It is the contract. The prose above is the evidence.

```markdown
## Final intelligence certification (once, after speed work)

Do not ship a quant or a loop on tok/s. Climb loops use a 40-chunk KLD smoke only.
Graduation runs once on the frozen recipe, temp 0, pinned commits, pinned prompt ids.

Reference: same model in BF16 or official FP8, same PLE placement, same seeds.
Budget recipes (resident or file ≤ 24 GiB) are also scored against the best
same-size pack you ran. PLE offload must be written in the result JSON.
If the recipe loops, a d=1 arm of the same weights must match the reference
item-for-item at temp 0 on BFCL-120 and on the 400-prompt set. Any mismatch fails.

### Fast gate (required)

- LiveCodeBench v6, checked-in stratified 60, cap 8192, EvalPlus HumanEval+ (164)
- BFCL v3 (120) plus 40 JSON-schema and 40 apply-able diffs
- AIME 2024 and AIME 2025 (60), boxed only
- Paired forensics on ≥400 prompts: KLD_net = mean(KLD) − η_0,
  η_0 = reference-versus-itself on this engine and this chip,
  same-top-token, McNemar n_01 / n_10 with exact test,
  per-layer MoE top-8 Jaccard, GDN state rel RMS at 512 and 32k,
  8 needles at 256k
- Fail the run if the candidate hits the cap more than 5 points above the reference

### Thorough add-on (the one recipe you keep)

Full LiveCodeBench v6 at cap 16384, HumanEvalFix, MBPP+, GPQA Diamond,
MATH-500, McNemar union ≥500, needle at 512k.
1M needle only if the recipe claims 1M.

### Quality pass / warn / fail

- Pass: KLD_net ≤ 0.05, same-top ≥ 88%, no significant McNemar harm,
  LCB drop ≤ 1/60, AIME drop ≤ 1/60, BFCL drop ≤ 2/120,
  router Jaccard ≥ 0.90, GDN rel RMS ≤ 0.02 at 512 and ≤ 0.05 at 32k,
  needle 8/8
- Warn: KLD_net ≤ 0.10, same-top ≥ 85%, LCB drop ≤ 2, AIME drop ≤ 2,
  Jaccard ≥ 0.85, needle ≥ 7/8
- Fail: anything outside Warn, or n_10 ≥ n_01 + 8 with exact p < 0.05,
  or cap-rate excess > 5 points
- Speed never promotes Warn or Fail

### Budget pass (≤ 24 GiB only)

Must beat the same-size baseline on KLD_net (margin 0.02) and must not lose
McNemar to it. Fail if Jaccard < 0.80, GDN rel RMS at 32k > 0.15,
needle ≤ 5/8, or the pack is sub-Q2 and is described as tool-capable.
Label the result "budget pass". It is not a quality pass.

### Harness self-test (must fail)

Swapped chat template must fail KLD. One shuffled router layer must fail
Jaccard. Q2-typed hc_* on a Q4 pack must blow KLD up. If those stay green,
do not trust a green recipe.
```

---

## What to do with this

The viral +18.3 pp line is one FP8 sample of 60 coding items from the person who trained the adapter. The independent three-seed rerun on his plugin sits at about 61% stock and 60% looped, with stock-versus-stock flips large enough to cover the published gap. The 22.8 MB file is real, small, and a high-precision HyperConnection bridge around a frozen middle band, with Apple's LoopCD as a separate zero-weight decode option. It is not an EXL3 recovery method. Protect `hc_*` and the GDN/PLE control tensors first. That already has a measured KLD cut on this GPU family. Put the loop, and every new trellis, through the fast gate before it touches a climb.