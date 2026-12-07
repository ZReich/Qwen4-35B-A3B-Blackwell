# Qwen4-35B-A3B Frontier Phase-2 Consolidation Handoff (`M-FP2-CONVERGE`)

> **Status:** Frontier Phase 2 (`M-FP2-B4-SM120`, `M-FP2-B4-SM121`, `M-FP2-B5-SM120`, `M-FP2-B5-SM121`, and Wave 13 `4/4` read-only triage) is **COMPLETE** with unanimous Verification Gate **PASS** on both Blackwell architectures (`sm_120` & `sm_121`).  
> **Hard Critical-Path GPU Lock:** ZERO `M-FP2-B6` or Wave 13+ side GPU climbs until **`M4C`** (Spark `EXL3-3090-v1` + unified `sm_120`/`sm_121`/`EXL3` convergence) and **`M5`** (Graduation Certification + Public Parity + Publishing) are certified complete.

---

## 1. Verified Promoted Deliverables (`1x C1` Single-Stream FIRST)

### 1.1 `sm_120` — RTX PRO 6000 Blackwell Max-Q (`<= 300.00 W`, `server1` GPU 0, `gpu0.lock` FREE)
- **Batch 4 (`M-FP2-B4-SM120`, `a6d86e3bb6`):** **0 promoted patches** (`patches/frontier_p2_sm120/` empty); all 13 tested candidates/flags failed at least one gate or were falsified analytically and reverted cleanly, while `a6d86e3bb6` (`fn-sm120-r2`) passed full Iteration 2 re-verification (`Reviewer 2 APPROVE`, `Challenger 2 CONFIRM`, `Auditor 2 CLEAN`).
- **Batch 5 (`M-FP2-B5-SM120`, `1c96900d2d` over `a6d86e3bb6`):**
  - **Image & Commits:** `tensorfold-qwen4:fn-sm120-b5` (`sha256:0280a384a7c8ca5a78f614a9350fa7dde02ce21eabe04d45afb25069fbacea75`), branch `frontier-p2-b5-sm120`, 4-commit pure-LF patch bundle `patches/frontier_p2_b5_sm120/0001..0004*.patch`:
    1. `965432733d`: `DFLASH2_FP8=1` + `PARITY=1` graph-cache `SharedKey` + `uint4` 512-thread `fn_head_rerank_top64` (ported from `MQ3B2`).
    2. `2917e69d98` + `1c96900d2d`: `Opus W10-D02` online sparse drafter bias (`TF_FLASHNEXT_DRAFTER_BIAS=1`), fixed in `1c96900d2d` so `Drafter.noteVerify()` preserves bias fields and `Drafter.restart()` clears on slot reuse (`96/120` Worker / `105/120` Reviewer / `88/120` Challenger live draft diffs vs `DRAFTER_BIAS=0`, `0/16` flips, isolated `1x C1 @ 256` `+0.89%` / `1x C1 @ 1024` `+6.06%`).
    3. `65debb641e`: `RollbackKey` settle-pointer parity in `cuda_window_graph.zig`.
  - **4-Leg Fresh-Restart Pinned-Seed `A-B-B-A` (`<= 300.00 W` NVML cap):**
    - **`1x C1 @ 256`:** **`291.12` vs `278.90` tok/s (`+4.38%`)** (`A=(274.69, 283.11)`, `B=(290.77, 291.48)`, `C1_SHA=efed6c0bdc46`; Challenger 2 `291.39`, Reviewer 2 `292.05`).
    - **`1x C1 @ 1024`:** **`328.69` vs `300.85` tok/s (`+9.25%`)** (`A=(303.22, 298.48)`, `B=(328.50, 328.87)`, `C1_SHA=a3db978785ba`; Challenger 2 `330.01`, Reviewer 2 `329.80`).
    - **`1x S1` (`T=0.7`):** **`240.13` vs `226.79` (`+5.88%` @ 256)** | **`250.38` vs `237.30` (`+5.51%` @ 1024)**.
    - **Multi-Stream & `DEC_GEO`:** `C2 = 437.56 (+5.18%)` / `489.87 (+10.98%)`, `C3 = 557.76 (+6.34%)` / `574.50 (+4.84%)`, `S2 = 287.25 (+1.58%)` / `313.43 (+2.42%)`, **`DEC_GEO = 345.19 (+4.66%)` / `373.40 (+6.56%)`** (Reviewer 2 `346.51 / 375.20`).
    - **Cold Prefill (`16k..131k`, steady-state `rep2` parity):** `12,865 (+0.29%)` / `12,777 (+0.20%)` / `12,440 (+0.23%)` / `11,664 (+0.02%)`.
    - **Agentic (`reps=2`):** **`GEO_ALL = 625.35 (+0.56%)`**, `GEO_RAW = 541.50 (+0.29%)`, `GEO_JSON = 722.20 (+0.84%)`, `AGG = 636.70 (+0.68%)` (Reviewer 2 `635.3`).
  - **Quality, Exactness, Needles, Spills & Safety:**
    - `Math 10/10`, `Code 5/5`, **`Hard-20 = 19/20 (95.0%)`** (`12/12` Math, `7/8` Code; only `C6_lru_ttl_cache` fails).
    - **Exactness:** `0` flips (`r1_vs_r2=6/6`, `r1_vs_b4=6/6`, `plain_vs_draft=2/2`, `warm_pad3072=1/1`, `s4_parallel=4/4`; Challenger 2 `0/14` incl. slot-reuse).
    - **Needles:** `135k` (`11,138.45` PF / `146.64` dec) & `256k` (`10,095.62` PF / `101.37` dec) **PASS** (`gilded-prism-4557`).
    - **7-SM `ptxas -v` (`sm_80..sm_121a`):** **`0/0/0 B`** stack/spills on `fn_head_rerank_top64`.
    - **`compute-sanitizer --tool memcheck`:** `MEMCHECK_EXIT_CODE=0`, **`ERROR SUMMARY: 0 errors`** (`4x` concurrent HTTP 200).
    - **Zig Host & Static Gates (Correcting Non-Blocking Typo):** `16/16` steps PASS (**`114/114` total**: `43/43` `dflash-host` + `45/45` `warm-host` + **`26/26` `contract-host`** — correcting the `"88/88"` typo at `results/frontier_p2_b5_sm120.json:112`), `pr_check.py 0` errors, `env_names.py` `869` vars `0` problems, `lean_check.py 0` new, `privacy_check.py` `0/0`.
    - **Verifiers:** `Auditor 2 CLEAN` (`f6556306`), `Reviewer 2 APPROVE` (`c77e29d8`), `Challenger 2 CONFIRM` (`2d015165`).

### 1.2 `sm_121` — Dual DGX Spark GB10 (`48 SMs`, `273 GB/s`, `spark-1` & `spark-2`, `spark1.lock`/`spark2.lock` FREE)
- **Batch 4 (`M-FP2-B4-SM121`, `dc5665024` over `2989cc40d`):**
  - Promoted **`W6-Z01 SLOT-TILT`** (`448 B` per-slot `DFlash2` logit tilt in `cuda_dflash_select.zig`, `0` CUDA files touched; `patches/frontier_p2_sm121/0001-*.patch`, `tensorfold-qwen4:fp2-b4-sm121` `sha256:7cba726bcac3353518fdf8026946c9756f7e1e59145b36b38a8d70e2e0c39820`).
  - Swapped-host 4-leg `A-B-B-A`: **`1x C1 climb_bench = 67.81 vs 65.79 (+3.08%)`** (`B1=68.32 / B2=67.31`, `SHA=efed6c0bdc46`), `1x` code `55.50 (+0.55%)`, `1x` prose `54.15 (+2.56%)`, `S1 = 56.92 (+4.89%)`, `DEC_GEO = 77.97 (+1.10%)`, `Hard-20 19/20`, `exact 6/6+6/6`, `135k/262k` Needles PASS, `0/0/0 B` spills across `179` fatbins (`1,784` funcs), `memcheck 0 errors`.
  - Verifiers: `Reviewer 0625fa9c APPROVE`, `Challenger 848779d5 CONFIRM`, `Auditor bd112dcb CLEAN`.
- **Batch 5 (`M-FP2-B5-SM121`, `510e67aec` over `2838b8829` & `dc5665024`):**
  - **Image & Patches:** `tensorfold-qwen4:fp2-b5-sm121` (`sha256:9019e5195d3d6a01067df6354ff72f660017d22604d99a5fb0615dc2c36997d3`), branch `p5-fp2-b5-final`, `patches/frontier_p2_sm121_b5/0001..0002*.patch`: ports `DFLASH2_FP8=1` + `PARITY=1` (`SharedKey` + `RollbackKey`) + `uint4`/512-th `fn_head_rerank_top64` + live-fixed `Opus W10-D02` (`DRAFTER_BIAS=1` with `noteVerify`/`restart()` preservation) + `dr.slot_tilt_on = false` test init.
  - **Swapped-Host 4-Leg `A-B-B-A` (`spark-1` & `spark-2`):**
    - **`1x C1 climb_bench`:** **`68.33` vs `67.98` tok/s (`+0.52%` over Batch 4, `+3.86%` cumulative vs `2989cc40d` `65.79`)** (`B1=68.49 / B2=68.18`, `SHA=efed6c0bdc46`; Reviewer `68.71`; Challenger `spark-2` `68.255 vs 66.91`, `+2.02%`).
    - **`1x` Prose / Code & `S1`:** `bench_streams` `1x C1` prose `54.55 (+2.28%)`, code `54.15 (-0.70%)`, `S1 = 57.70 (+1.48%)`.
    - **Multi-Stream & `DEC_GEO`:** `C2 = 99.18 (+5.52%)`, `C3 = 123.62 (+4.19%)`, **`DEC_GEO = 79.66 (+2.30%)`** (Reviewer `80.10`), `streams 4x` prose `194.10 (+5.05%)` / code `195.95 (+1.06%)`.
    - **Prefill & Agentic:** `PF16k..131k = 4,509 / 4,438 / 4,350 / 4,096` (`+2.09%` at `131k`); `Agentic GEO_ALL = 139.23 (+0.09%)`, `GEO_JSON = 159.58 (-0.02%)`.
    - **Isolated `W10-D02` Live Proof:** `106/152` Worker (`99/124` Challenger) draft diffs, `1x C1 = 69.05 vs 68.99`, `C2 = 100.51 vs 97.38`, `C3 = 124.27 vs 121.34`, `0` target flips across `(DRAFTER_BIAS={0,1} x SLOT_TILT={0,1})` x `13` adversarial prompts.
  - **Quality, Exactness, Needles, Spills & Safety:**
    - `Math 10/10`, `Code 5/5`, **`Hard-20 = 19/20 (95.0%)`** (`C6` only miss); `exact 6/6 (572) + --pad 3072 6/6 (523)` (`0` flips); `135k` (`3,807.03` PF / `34.91` dec) & `262k` (`3,461.69` PF / `25.73` dec) Needles **PASS** (`gilded-prism-4557`); `7-SM 0/0/0 B` spills on `fn_head_rerank_top64` (Auditor extracted fatbin `#12` & `fn_head_rerank_top64` SASS byte-identical across both Sparks); `memcheck 0 errors` (Worker & Challenger); `pr_check 0` err, `lean_check 0` new, `4` Zig host suites PASS, `127` pytest + mock E2E PASS, `privacy_check 0/0`.
    - **Verifiers:** `Reviewer 9111c0d9 APPROVE`, `Challenger e6f6c324 CONFIRM`, `Auditor 7603eac1 CLEAN`.

---

## 2. Complete Empirical Phase-2 Kill Ledger (DO NOT Re-Test Unmodified in `M4C`/`M5`)

| Platform / Batch | Candidate / Flag | Measured Result & Failure Mode | Disposition |
|---|---|---|---|
| `sm_120` B4 | `W6-Z01 SLOT-TILT` | `1x C1 = 263.19` (`-7.23%`) | **KILLED on `sm_120`** (kept on `sm_121`) |
| `sm_120` B4 | `DFlash2 maybeRerank` (`M=7`) | `1x C1 = 279.01` (`-1.65%`) | **KILL** |
| `sm_120` & `sm_121` B4 | `W7-NEON-08` (`TIEBREAK`) | `Hard-20` `16..17/20`, `C2/C3` halved (`sm_120`), `200+` exact flips (`sm_121`) | **KILL** |
| `sm_120` & `sm_121` B4 | `GDN_FP4` (`out_fp4`, `vz_fp4_out_bf16`, `statepure_fp4`, `w5_fp8g`, `P1-A0`, `P1-C`, `P1-B0 + OUT_COMP=1/2` / `top10` / `bnd8`) | `Hard-20` `14..18/20 < 19/20` (and `OUT_COMP=2` cut `sm_121` `1x C1` to `63.26`) | **KILL** |
| `sm_120` & `sm_121` B4 | `W6-D02 CLUSTER-MCAST`, `W5-NEON-10` DSM ring, `W6-P02`, `W7-L02` | `R=1.00 <= 1.15`; `60 MiB > 10.69 MiB` SMEM; `qmmf` already `mbarrier`+TMA | **KILL / DEFER (`W6-P02` to EXL3)** |
| `sm_120` & `sm_121` B4 | `W7-P01 WIDTH-HORIZON`, `FUSED_ROWS=256`, `W6-P01` | `PF32k -3.27%` (`sm_120`) / `1x C1 65.17` (`sm_121`); `13,244..13,597 < 13,681` | **KILL** |
| `sm_120` B4 | `TF_FLASHNEXT_CHUNK_SOLO=16384` @ `32K` | 4-leg `A-B-B-A`: `+0.44% PF32k` (`B1 < A1` noise), `-0.06% 1x C1`, `+3.06 GiB` VRAM (`256K` Needle `+8.06%` remains `UN_ABBAD_SINGLE_DIRECTION_ONLY`) | **REJECT AT `32K`** |
| `sm_121` B4 | `W5-PARAREAL-GDN` | `18.4–19.9%` slow-decay heads (`prod_384 > 0.5`); `S_final_rel_err 2.07..10.64` | **STAGE-1 KILL** |
| `sm_120` B5 | `GITTINS_ALPHA=0.065` & `GITTINS=0 CONFIDENCE=0.30` | `1x C1` regressed (`282.34` / `267.97` vs `287.81`) | **KILL** |
| `sm_120` B5 | `GDN_QUANT=mxfp8` / `mxfp8_out` & `W11-NEON-07` (`in_proj_ba=BF16`) | `Hard-20 = 16..17/20` (`13..16/20` in `MQ3B2`), `5/6` flips | **KILL** |
| `sm_120` B5 | `Opus W8-P02` (`.f16` accum) & `Opus W8-P01` (`7001 MHz` memclk) | `1.004x` (< `1.70x`); `-8.3%` prefill | **KILL** |
| `sm_120` B5 | `Opus W11-D01` (`HARQ-CHASE`) & `Opus W11-D02` (`NEELY-VQ`) | CPU replay `-2.63%..-5.60%` tau; `+0.44% C1 / +0.13% C3` | **KILL** |
| `sm_120` B5 | `Opus W9-D01` / `W11-NEON-09` / `W8-NEON-09` (`FnTreeArgs` 2-branch) | `3–4/6` flips at `first_diff_idx=5`, `16/20`, `< 289.05` `1x C1` | **KILL** |
| `sm_120` & `sm_121` B5 | `W12-NEON-10` Stage A (`4096/8192` `NVFP4` `V_hot`) | `sm_120`: `1x C1` dropped `290.67 -> 282.11 (-8.56)`; `sm_121` `<3m` CPU sim `+1.17%..+2.60% < +3.0%` | **KILL** |
| `sm_120` B5 | `W8 GITTINS_BUCKET=1..3` | `C3 = 519.83..534.02 < 555.61` | **KILL** |
| `sm_120` B5 | `W11-NEON-12` LPT & `W10-NEON-12` 2-chunk wavefront | `-1.21%` PF32k (LPT); `-2.85%` PF32k + `307.96 W` spike (Wavefront) | **KILL** |
| `sm_120` B5 | `W9-NEON-11` affine GDN & `W8A8` `fp8_experts` | `0.805x` (`2.083 vs 1.678 ms`) & `0.701x` (`1.173 vs 0.823 ms`) | **KILL** |
| `sm_120` B5 | `W9-NEON-12` / `W10-NEON-11` / `W12-NEON-11` (`kind::mxf4`) | `rel_err = 0.096..0.1287` vs `0.0220` (`F8_E4M3`) | **KILL (for FP8)** |
| `sm_120` B5 | `W10-NEON-13` (`KV_DCNULL=1`) & `W11-NEON-13` (`LLOYD_V`) | Falsified in `MQ3B2` (`Hard-20 = 13/20..14/20`); FP8 KV `19/20` kept | **BLOCKED / KILL** |
| `sm_121` B5 | `W12-NEON-07` (`uint4` row-looped `OUT_COMP=2`) | **`1x C1 = 80.75 (+16.94%)`**, `0/0/0 B` spills, `exact 6/6+6/6`, **BUT** `Hard-20 = 16/20` (no `s.gout`/`F_y` dump) | **KILL (`W13-NEON-07` rescue queued)** |
| `sm_121` B5 | `Opus W12-P02` `TF_CUDA_SCHED=blocking` | `1x C1 = 65.19` (`-5.40%` vs `68.91`); `yield` `-0.46%` kept off by default | **KILL** |

---

## 3. Passive Curated `M4C` / `MQ3C` / `M5` Backlog from Wave 13 `4/4`

> **STRICTLY PASSIVE BACKLOG AFTER `M4C` + `M5`:** Under the Hard Critical-Path GPU Lock, **NO `M-FP2-B6` or Wave 13+ side GPU climbs** may run until `M4C` (`EXL3-3090-v1` + unified convergence on both chips) and `M5` (Graduation Gate + Parity + Publishing) are certified complete.

Audited read-only against live `1c96900d2d`, `510e67aec`, `ce082b1bed`, and `results/fn2_sm120_kprof.json` (`56` proposals total):
1. **`W13-NEON-07` (`MARGIN-GAIN-LOCK`):** Zero-cost offline `F_y` / floored Top-2 margin-gradient covariance + `HC`/`o_norm` gain lock (dropping `C_half`) to rescue the already-verified `0`-spill `80.75 tok/s` `sm_121` kernel from `16/20 -> 19/20`.
2. **`Opus W13-D02` (`SNELL-WAVE`):** Conditional `4+4` staged verify over `BLOCK=8` `DFlash2` (`0` flips, `0 B` VRAM), cutting `|U(8)| -> |U(4)|` on `~65–75%` of rounds (`<6m` CPU replay for `M4C` `sm_121` `EXL3`).
3. **`W13-NEON-13` (`ROPE-OCTAVE-RADEMACHER-SEALKV3` w/ `half=32` RoPE Fix):** Corrected for Qwen4's true `half=32` (`32` RoPE pairs + `192` unrotated dims; `+0 B` VRAM, `+0` FLOPs) to target `18/20 -> 19/20` inside `<= 24 GiB`, with **`Opus W13-L01`** (`ELASTIC-KV-KNAPSACK`) as fallback.
4. **`W13-NEON-11` (`WOODBURY-GDN256`):** `6` `64x64` Tensor-Core Woodbury tiles targeting `fn_gdn_rows` (`18.51%` of `PF32k`, `+12–15%` `PF32k`, exact at `p90(alpha)>=0.9991`, `0` chunk bloat).
5. **`Opus W13-Q02` (`NEWTON-VITERBI`):** Zero-ALU-cost projected Newton-KL + Viterbi re-encode for `MQ3C` (`EXL3-3090-v2` `<= 2.2 bpw`).
6. **`W13-NEON-12` (`W4A6/W6A4` `mxf8f6f4`):** `M4C` `96/128 GiB` prefill only (`+9%` `PF32k` standalone, NOT `<= 24 GiB`), gated on `<5m` `e3m2 x e2m1` microbench.
7. **`22` Wave 13 Hard Kills (DO NOT Test):** `W13-NEON-09`, `W13-NEON-10`, `Opus W13-D01`, `Grok W13-Z01`, `Grok W13-Z02`, `Grok W13-D02`, `Astra W13-D01`, `Opus W13-P01`, `Opus W13-P02`, `Grok W13-P01`, `Grok W13-P02`, `Astra W13-P01`, `Astra W13-P02`, `Grok W13-Q01`, `Grok W13-Q02`, `Astra W13-Q01`, `Astra W13-Q02`, `W13-NEON-06` (decode speed), `Astra W13-L01`, `Grok W13-L01`, `Grok W13-L02`, and `W13-NEON-05`'s false `128 KiB` LUT claim.

---

## 4. Mandatory Community & X Attribution Checklist (`M4C` / `M5` Public Release)

Before any `M4C` / `M5` push to `ZReich/local-ai-lab` or `ZReich/Qwen4-35B-A3B-Blackwell`, enforce **all four attribution surfaces**:
1. **`CREDITS.md` (Root & Per-Patch-Dir):** Every external project, flag, kernel, or X idea gets an explicit row with **Author / X handle / GitHub handle / Direct URL / License / Exact piece used or adapted**:
   - Core & Quant Foundations: `ashhart/TensorFold` (`@ashxhart`, Apache-2.0), `devopsfortunato/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold` (Apache-2.0, adapted from `MiaAI-Lab`), `MiaAI-Lab` (`@MiaAI_lab`), `RadixArk/Qwen4-35B-A3B-Dflash2`, `z-lab/dflash` (MIT), `turboderp/exllamav3` (MIT), `MiaAI-Lab/exl3-fast-quant`, `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0), `@0xironyAditya` (`arXiv:2611.15671`, Bench Lab anti-drift methodology), `Minseok Shin` (`arXiv:2611.38968`), `SealKV` (`arXiv:2612.02036`).
   - Community Tricks / Leaderboard Baselines (`M4C`/`M5`): `tonyd2wild` (`TF_FLASHNEXT_TABLE_WARM=1` + Spark benchmarks), `sojufx` + `Pett_K` (`@Pett_K` on X, `--sleep-on-idle` / Spark NVFP4), `SSHdotCodes`, `LowKey88`, `robbert229`, `seppia`, `ISTA-DASLab`, `Grawnch`.
2. **`README.md`:** Prominent **"Credits & Community Attribution"** section PLUS inline attribution right next to every adopted patch, flag, or benchmark comparison.
3. **Git Commits & Patch Headers:** Standard open-source trailers (`Credit:`, `Inspired-by:`, `Based-on:`, `Co-authored-by:`) and preserved upstream license headers (`Apache-2.0` / `MIT`).
4. **X / Social Post Drafts (`results/redstapler_x_reply_draft.md`):** Present `1x` single-stream numbers first and explicitly tag/credit every adopted X handle & repo.

### Audit of Current `patches/frontier_p2_*/CREDITS.md` & Gaps for `M4C`/`M5`
- **Present (`PASS`):** `patches/frontier_p2_sm121/CREDITS.md`, `patches/frontier_p2_b5_sm120/CREDITS.md`, and `patches/frontier_p2_sm121_b5/CREDITS.md` cleanly credit `ashhart/TensorFold`, `devopsfortunato`, `MiaAI-Lab`, `Qwen/Qwen4-35B-A3B-FP8`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `z-lab/dflash`, and Frontier / Track A / Track C contributors.
- **Actionable Gaps for `M4C` / `M5` Before Public Push:**
  1. Update root `CREDITS.md` to add **X handles** (`@ashxhart`, `@0xironyAditya`, `@MiaAI_lab`, `@Pett_K`, etc.), verify exact license strings for `RadixArk/Qwen4-35B-A3B-Dflash2` and `turboderp/exllamav3` (`MIT`), and add rows for any community tricks adopted or benchmarked in `M4C`/`M5` (`tonyd2wild` `TF_FLASHNEXT_TABLE_WARM=1`, `sojufx` + `Pett_K`, `SSHdotCodes`, `LowKey88`, `robbert229`, `seppia`, `ISTA-DASLab`, `Grawnch`).
  2. Add a prominent **"Credits & Community Attribution"** section + inline credits to root `README.md` (currently only links `CREDITS.md` at the footer).
  3. Ensure all `M4C`/`M5` commits and `.patch` exports include `Credit:`/`Inspired-by:`/`Based-on:` trailers.
  4. Tag all relevant X handles & repos in `M5`'s `results/redstapler_x_reply_draft.md` (`1x` first).

---

## 5. Verification & Hygiene Status

- **Hub & Ledger Sync (`local-ai-lab-notebook` under `.hub_sync.lock`):** Appended `M-FP2-B4-SM120`, `M-FP2-B4-SM121`, `M-FP2-B5-SM120`, and `M-FP2-B5-SM121` to `ledger.jsonl` (`143` entries total), updated `qwen4_climb_state.json` (`1x C1` first, `EXL3` / `Small` / `Mini` intact), ran `python render_hub.py` (`rc=0`, synced to both Desktops), verified inline JS with `node --check` (`rc=0`), and released `.hub_sync.lock`.
- **Unit-Test Hardening Note for `M4C`:** `patches/frontier_p2_sm121_b5/0001-*.patch` already adds `dr.slot_tilt_on = false;` at `zig/src/families/flashnext/cuda_dflash_select.zig:108`; keep this preserved and add a `slot_tilt_on = true` unit test during `M4C` convergence.
- **Privacy & Line-Ending Gate (`scripts/privacy_check.py`):** **`OK: 0 CRLF files, 0 privacy leaks.`** (exit `0`).
