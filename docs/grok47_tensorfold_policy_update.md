I'll look up Ash's TensorFold posts from the last 48 hours on X and GitHub, then map only the verbatim policy onto your Blackwell pieces.The repo is live. Next I’ll pull the contributor docs, recent commits, and Ash’s X posts so the policy quotes stay verbatim.The Dec 6 commit that opens default-off lossy modes is on `main`. I’ll pull that diff, the prior exactness rule, and Ash’s posts from the same window.The policy edit is only in `CONTRIBUTING.md`. Ash’s X handle is `@ashxhart`; I’ll pull that timeline and check whether any other doc or PR comment restates the rule.The Dec 6 change is a docs landing on `main`, not a new X post. Default serving stays bit-exact. Lossy speedups are now reviewable only behind a default-off flag, with a bit-exact default regression and separate quality and speed receipts.

## What was found

**Landed policy:** [PR #6699](https://github.com/ashhart/TensorFold/pull/6699) by `@ashhart`, opened `2026-12-06T19:32:37Z`, merged `2026-12-06T21:01:46Z`. Docs only. `README.md` and `AGENTS.md` were not in the diff. `AGENTS.md` was last touched on 2026-11-22.

**X:** One policy-relevant post in the last 48 hours, from Dec 5, and it states the old stance. No Dec 6 post announcing the relaxation was found. `@tensorfold_dev` has no posts. Live search and the reply thread are login-walled, so absence of a later tweet is not fully proven past the indexed hits and the newest profile page.

## Verbatim sources

### X, 2026-12-05 10:11:55 UTC

[@ashxhart](https://x.com/ashxhart), [status `2129156807201280335`](https://x.com/ashxhart/status/2129156807201280335). Confirmed through the status page and the fxtwitter payload. Typo is in the original.

> Just remember, if you want lossy shortcuts, choose other engines.
>
> It you want byte exact, choose TensorFold.

GIF attached. At fetch time: 9 replies, 8 reposts, 74 likes, 5 quotes, 11,146 views. Reply text was visible without reliable handles, so those replies are not quoted.

Newest profile posts after that are not this policy: [2129737447760105542](https://x.com/ashxhart/status/2129737447760105542), [2129730206374256779](https://x.com/ashxhart/status/2129730206374256779) (Ergo TFQ 3bpw), [2129710371350917345](https://x.com/ashxhart/status/2129710371350917345), [2129702704683622701](https://x.com/ashxhart/status/2129702704683622701).

### PR body, `@ashhart`, 2026-12-06

[https://github.com/ashhart/TensorFold/pull/6699](https://github.com/ashhart/TensorFold/pull/6699)

> Clarifies `CONTRIBUTING.md` under **Exactness and precision**:
>
> - **Default path remains strictly bit-exact** with `main` (identical token IDs and logits bits, no silent fallback or precision drop).
> - **Lossy / reduced-precision / non-bit-exact fast modes** may now be adopted behind an explicit, default-off opt-in flag (CLI option or `TF_*` environment switch).
> - Every opt-in lossy mode must ship with: (1) a regression test verifying that the default-off path is bit-exact and untouched, and (2) measured quality and speed receipts for the opt-in arm against the exact default.
>
> Docs-only change; no runtime code modified.

Ash’s only comments, no reviews:

- [2026-12-06T19:32:40Z](https://github.com/ashhart/TensorFold/pull/6699#issuecomment-7463488684): `READY to land on this head. Docs-only policy clarification for default-off opt-in lossy modes while keeping default serving strictly bit-exact.`
- [2026-12-06T19:38:51Z](https://github.com/ashhart/TensorFold/pull/6699#issuecomment-7463579793): `READY to land on this head. Docs-only clarification of CONTRIBUTING.md codifying default-off opt-in lossy modes while keeping default serving strictly bit-exact.`

### `CONTRIBUTING.md` on `main`

Commit [`3dd6c615`](https://github.com/ashhart/TensorFold/commit/3dd6c615535100ae2abe6cbb5a5abffe423394cc), author `2026-12-06T19:31:58Z`, committer Ash `2026-12-06T21:01:45Z`. Message: `docs: allow opt-in default-off lossy modes with bit-exact default checks`. Current text:

> By default, every served path remains bit-exact with main: the same token ids and the same logits bits, with no silent fallback or precision drop.
> A change to reduction order, accumulation order, rounding point, or a lower-precision / lossy mode (for example FP8 KV cache, reduced-precision transport, or non-bit-exact fast accumulation) may be adopted only behind an explicit, default-off opt-in flag (CLI option or `TF_*` environment switch).
> Every opt-in lossy or approximate mode must include: (1) a regression test verifying that the default-off path is bit-exact and untouched, and (2) measured quality and speed receipts for the opt-in arm against the exact default.
> A checkpoint's own trained format (for example a KV cache format the checkpoint was trained and published in) remains checked bit for bit against the serial reference.

`CHANGELOG.md` Unreleased, and `lines/6699.txt`, same sentence:

> docs: allow explicit default-off opt-in lossy modes while keeping defaults bit-exact (#6699)

### What those three lines replaced

Still on `main` until this merge, from parent [`dbbf5a42`](https://github.com/ashhart/TensorFold/commit/dbbf5a42195925ef7d4c13f7d13ea87768e3e6cd). The strict wording came from [`9852a756`](https://github.com/ashhart/TensorFold/commit/9852a756ad2fbbd7e73754d6dcc4512e15f26865) on 2026-11-24 (`Exactness is now bit for bit, by default and with any switch on`).

> A change to reduction order, accumulation order or rounding point must keep every output bit equal to main's: the same token ids and the same logits bits, by default and with any switch on.
> An FP64 reference or an error bound does not make a different result acceptable, and lower-precision formats are not accepted, even opt-in.
> The one exception is a checkpoint's own trained format (for example a KV cache format the checkpoint was trained and published in), checked bit for bit against the serial reference.

The day before the docs PR, Ash committed [`0045a6e6`](https://github.com/ashhart/TensorFold/commit/0045a6e6db12ee19d20a8b3fcdd7a88fa7027ddb) (`2026-12-05T07:02:42Z`), which already landed a token-changing opt-in: `TF_HIP_GFX12_WMMA=1`, off by default, because gfx12 WMMA moves prompt values by 1 fp32 ULP and greedy replies can differ from main. #6699 is the general rule for that pattern.

## Before vs after

| Rule | Before 2026-12-06 21:01 UTC | After #6699 |
| --- | --- | --- |
| Default path | Same token ids and same logits bits as `main`, with every switch on | Same token ids and same logits bits as `main`. No silent fallback or precision drop |
| Reduction / accumulation / rounding changes that move bits | Rejected, including behind a switch | Allowed only behind an explicit default-off CLI or `TF_*` flag |
| Lower precision (FP8 KV, reduced-precision transport, non-bit-exact fast math) | `lower-precision formats are not accepted, even opt-in` | Same default-off flag rule |
| FP64 reference or an error bound | Does not make a different result acceptable | That sentence was deleted. Default path still has to match `main` bit for bit. `docs/recipes/SKILL.md` still says an improved FP64 error does not waive replacement equality |
| Checkpoint’s own trained format | Bit for bit against the serial reference | Unchanged |
| Proof for a lossy arm | No acceptance path | (1) regression that flag-off is bit-exact and untouched (2) measured quality and speed receipts for flag-on against the exact default |
| Draft acceptance | Draft token must equal the same engine’s plain token | That sentence was not edited |
| `tools/perf_receipt.py` | Required for an inference speedup. Checks reject token drift | That section was not edited. It still gates the default path |

## What contributors can do now

**Allowed, and only this way.** A lossy or approximate mode, or a reduction/accumulation/rounding change that is not bit-exact, can be reviewed if all of these hold:

- The flag is explicit and default-off: a CLI option or a `TF_*` environment switch.
- Flag-off is the current `main` path: same token ids and same logits bits, proven by a regression test that the default path is untouched.
- Flag-on has measured quality and speed receipts against that exact default.
- Prompt and decode are compared separately on identical input rows.
- One change per pull request. A new family, backend, or arithmetic change still needs an issue first so the gate can be agreed.

The examples Ash wrote are FP8 KV cache, reduced-precision transport, and non-bit-exact fast accumulation. Speculative decoding that keeps the draft token equal to `"draft": false` was already allowed. #6699 does not waive that.

**Still required on every inference speedup.** From the sections #6699 did not touch:

- `tools/perf_receipt.py` against the merge base, ABBA (`base -> head -> head -> base`), planted negative control, `docs/receipts/<slug>/perf-receipt.json`.
- Token hashes equal on the default path. The existing line still says: `An opt-in that changes tokens says so and shows its proof.`
- GitHub receipt checks still reject token drift, stale SHAs, vacuous controls, non-ABBA order, gains inside base-vs-base noise, and private paths. Run that receipt with the flag off. Put the lossy arm in the separate quality and speed receipt.
- Kernel-contract `SUMMARY` for a new or changed GPU kernel.
- `python3 tools/zig/lean_check.py` adds zero problems. Files stay at or below 600 lines. Comments stay one line, at most 120 columns.
- Drafted output equals `"draft": false`, token for token, at the same settings. Resumed equals fresh. Concurrent equals solo.
- `Keep the checkpoint's activation precision and the required accumulation precision.` That line is still there.

**Still out.** Default-on lossy paths, silent precision drops, treating 0 token flips as logit-bit equality, using an FP64 bound as the default-path pass, and changing a published checkpoint format away from the serial reference. `docs/recipes/SKILL.md` was not edited. It still says: `Do not add FP8/int8 activations, lossy caches, reduced-precision sums or fast-math changes merely to clear a speed gate.` And: `If an intended reduction reorder changes bytes, stop treating it as that drop-in replacement and resolve the arithmetic/comparison contract with the maintainer before landing it.` #6699 is that resolution, and the skill’s “merely to clear a speed gate” line still means a flag plus both receipts, not a default speed hack.

## What TensorFold would want from the Blackwell Qwen4-35B-A3B stack

Qwen4-35B-A3B is already upstream (1.3.10 TFQ Ultra on CUDA, plus later CUDA/Metal/XPU work). These rows use your reported measurements as your evidence. They were not re-run here. `0 flips` is token identity. The default-path gate is still logit bits.

| Piece | Tier | Why |
| --- | --- | --- |
| `cuda_streams.zig` `grow=0` fix, alone | Tier 1 | A bit-preserving stream bugfix is an ordinary exact PR. Keep it out of the FP8 PLE bundle |
| `cuda_batch_hc` fusion `sms>=96?64:1`, alone, if output bytes match `main` | Tier 1 | Exact kernel scheduling is already in scope. If Blackwell takes the 64-wide path by default and bytes move, it is default-on lossy and fails #6699 |
| `TABLE_WARM=1` (credit tonyd2wild), if bits match | Tier 1 | Exact warmup was already welcome. If the flag moves logits, it has to be default-off under the new rule |
| Exact prefill slice behind `PF16k 4,401` on Spark | Tier 1 | Bit-exact prefill, one PR, `perf_receipt.py` on sm_121, prompt and decode separated. The tok/s figure is the receipt, not the patch |
| `W10-D02` / Gittins-block async DFlash + `noteVerify`, if default logits bits match and drafted equals plain | Tier 1 | Exact speculative scheduling was already allowed. `+6.06%`, `328.69–331.63 tok/s`, `0 flips` supports a token claim. Logit bits and `draft == "draft": false` still have to be shown. If `noteVerify` changes acceptance versus plain, it stays out |
| `HEAD_FP8` + byte-exact Top-64 BF16 rerank | Tier 1 under #6699 | This is the new door: lower precision, default-off `TF_*`, flag-off bit-exact regression, flag-on quality and speed versus the exact default. `0 flips` is the quality half, not a substitute for logit bits or `perf_receipt.py` |
| `Opus W9-L01` selective FP8 KV `mask=1`, split from the reclaim | Tier 1 under #6699 | FP8 KV cache is the example in the new paragraph. `mask=1`, McNemar `p=0.7011`, and the 4×262K fit are the right kind of quality and memory evidence. Still needs a speed receipt and a flag-off bit-exact regression. Default-off |
| `sealkv3` + Zig `-358 MiB`, if bytes match | Tier 1 | Memory reclaim with unchanged logits is an exact PR. They ask for peak footprint on the machine that claims the fit (`<= 23.96 GiB`), not a budget copied from a larger host |
| `TF_FLASHNEXT_DFLASH_V65K` (65K+512 NVFP4 + top-16 rerank) | Tier 2 | NVFP4/rerank can be a default-off lossy mode now. The bundle is context window plus draft plus quant plus rerank, and it is inspired by SSHdotCodes. The contributor skill says to write it for TensorFold, name the other source and license, and wait for the maintainer. Split it. `+2.46%`, `337.23 tok/s`, `0 flips`, `19/20` Hard-20 belong in the opt-in receipt |
| `GPU-direct FP8 PLE`, split from fusion and `grow=0` | Tier 2 | “Reduced-precision transport” is named, so a single default-off flag can be reviewed. The current bundle is three changes |
| `EXL3` / `EXL3-3090-v1` (2.633 bpw) loader, then `DFlash2` on that format | Tier 2 | A new arithmetic format needs an issue and an agreed gate first. A published EXL3 checkpoint stays on the old exception: bit for bit against the serial reference, not the lossy opt-in. `DFlash2` is a second PR and still needs draft tokens equal to plain tokens on that checkpoint. Upstream already has EXL3 on other families, so this is a Qwen4 format proposal, not a new engine |
| Top-k draft vocab and speculative tree/window tweaks that keep drafted equal to plain | Tier 2 until proven exact | If verification still forces plain-token equality and default logits match, they were already allowed and can move to Tier 1. If the window changes served tokens versus plain, they need the new default-off package |
| Dual-sampling, online drafter bias, slot-tilt | Keep downstream | These change the distribution. The unedited rule is still that a draft is accepted only when it equals the plain token. #6699 does not bless a biased acceptor. They can be re-proposed only as a default-off approximate mode whose own drafted output still equals its own plain output, with quality and speed against the exact default |
| Looped reasoning sidecars | Keep downstream | This is a behavior change, not FP8 KV, transport precision, or fast accumulation. It needs an issue and an agreed gate. The skill says not to invent that gate |
| The combined Blackwell stack, anything default-on, anything that silently drops precision | Keep downstream | One change per PR is unchanged. Default serving remains bit-exact |

Practical order if you upstream: exact stream fix, exact fusion, exact warmup, exact prefill, exact DFlash schedule. Then one FP8 KV flag and one FP8-head-plus-rerank flag, each with flag-off bit-exact regression and a flag-on quality/speed receipt. Leave EXL3, NVFP4 DFlash, sampling bias, and reasoning sidecars in the downstream repo until each has its own issue.