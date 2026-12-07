# Frontier Phase-2 Batch 4 `sm_120` Screening & Verification Report (`<= 300.00 W`)

**Hardware:** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, 188 SMs, 95.59 GiB GDDR7, `300.00 W` TDP cap, pinned single-GPU `TP=1` GPU 0)  
**Baseline:** `tensorfold-qwen4:fn-sm120-r2` (`1a707dc10f13`, `FN-2+` commit `a6d86e3bb6a9a55d41353391a1fe3bed2639f096`)  
**Outcome:** **0 promoted code patches** — every tested Priority 1, Priority 2 (including Wave 8 `STATEPURE-FP4`), Priority 3, and Priority 4 code candidate failed at least one promotion gate (`1x C1`, `Hard-20 >= 19/20`, or `PF32k`) and was cleanly reverted back to `a6d86e3bb6`. All static, host, 7-SM `ptxas`, exactness, `compute-sanitizer --tool memcheck`, and 6-pillar verification gates on clean `a6d86e3bb6` **PASS**. `TF_FLASHNEXT_CHUNK_SOLO=16384` failed Challenger's 4-leg `A-B-B-A` at `32k` (`+0.44% PF32k` `13,456.68 vs 13,397.75`, `B1 < A1`, `-0.06% 1x C1`, `+3.06 GiB` VRAM) and is not recommended at `32k`; its single-direction `256k` Needle prefill observation (`+8.06%`, `+7.11 GiB` VRAM) remains un-ABBA'd (`UN_ABBAD_SINGLE_DIRECTION_ONLY`).

---

## 1. Headline Summary (`1x C1` Priority #1 First — Verified `a6d86e3bb6` Baseline)

- **`1x` Code (`C1`, Greedy, `256`-tok / `1024`-tok):** **`283.69` tok/s** (`BASE_8K`, `C1_SHA=efed6c0bdc46`) / **`303.45` tok/s** (`VERIFY_BASE_8K`, `reps=3`, `C1_SHA=a3db978785ba`).
- **`1x` Sampled (`S1` `T=0.7`):** **`228.37` tok/s** (`256`) / **`237.48` tok/s** (`1024`).
- **`2x`/`3x` Multi-Stream & Geo (`1024`-tok, `reps=3`):** `C2=447.11`, `C3=556.92`, `S2=307.02`, **`DEC_GEO=353.36`**.
- **Cold Uncached Prefill (`PF16k..131k`, `reps=3`, FP8 KV `--parallel 4`):** `PF16k` **`12,684.74`**, `PF32k` **`12,598.92`**, `PF64k` **`12,301.17`**, `PF131k` **`11,624.19`** tok/s (`PF32k` at default env = **`13,394.22`** tok/s).
- **Agentic Copy & JSON (`reps=3, warm`):** **`GEO_ALL=636.1`**, `GEO_RAW=559.0`, `GEO_JSON=723.8`, `AGG=643.1` tok/s (`code_refactor 887.1`, `edit_file_json 728.3`, `write_file_json 719.4`, `diff_patch 352.2`).
- **Quality & Needles:** Math **`10/10`**, Code **`5/5`**, Hard-20 **`19/20 (95.0%)`** (`12/12` Math, `7/8` Code; only `C6_lru_ttl_cache` fails); **`135k` Needle** (`11,108.48 tok/s` PF, `151.94 tok/s` dec) and **`256k` Needle** (`10,081.90 tok/s` PF, `100.15 tok/s` dec) **PASS** (`gilded-prism-4557`).
- **`CHUNK_SOLO=16384` Runtime Flag Evaluation (Not Promoted):** Under Challenger's 4-leg `A-B-B-A` at `32k` (`FN-2+` `--context 262144 --parallel 4 --kv-cache fp8`), `1x C1@256 = 281.61 vs 281.77` (`-0.06%`, `0` flips, `C1_SHA=efed6c0bdc46`) and `PF32k = 13,456.68 vs 13,397.75` (`+0.44%`, `B1 < A1` within monotonic thermal drift, `+3.06 GiB` VRAM -> rejected/noise at `32k`). Separately, `VERIFY_16K` measured `1x C1@256 = 284.05`, single-direction `BASE_16K` measured `PF32k = 13,681.26` (`+2.14%` single-dir artifact overturned by `A-B-B-A`), and `256k` Needle (`10,894.07 tok/s` PF, `+8.06%` single-dir, `113.87 tok/s` dec, PASS, `+7.11 GiB` VRAM `76,440 vs 69,156 MiB`) remains **`UN_ABBAD_SINGLE_DIRECTION_ONLY`**.

---

## 2. Batch 4 Screening & Kill Table (`1x C1` First)

| Candidate | Priority | `1x C1` (`256`) | `1x S1` | `C2` | `C3` | `DEC_GEO` | `PF32k` | `Hard-20` | Exact (`C1_SHA`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **`BASE_8K` (`a6d86e3bb6`)** | Control | **283.69** | 228.37 | 424.76 | 530.50 | 334.29 | 13,394.22 | **19/20** | `efed6c0bdc46` | **KEEP (Baseline)** |
| `BASE_16K` (`CHUNK_SOLO=16384`, default ctx) | P4 (0-patch) | — | — | — | — | — | 13,681.26 (`+2.14%` single-dir) | — | — | **NOT KEPT (single-dir)** |
| `VERIFY_16K` (`CHUNK_SOLO=16384`, `FN-2+` ctx) | P4 (0-patch) | **284.05** | 229.23 | 424.08 | 534.06 | 335.40 | — | 19/20 (inherited) | `efed6c0bdc46` (`0` flips) | **VERIFY ONLY (`256k` un-ABBA'd)** |
| `CHUNK_SOLO=16384` 4-Leg `A-B-B-A` (`FN-2+` ctx) | Challenger | **281.61** (`-0.06%`) | 227.81 | 421.55 | 528.36 | 332.84 (`-0.08%`) | 13,456.68 vs 13,397.75 (`+0.44%`) | — | `efed6c0bdc46` (`0` flips) | **REJECT AT 32K (noise, `+3.06 GiB` VRAM)** |
| `W6-Z01 SLOT-TILT` | P1-A | 263.19 (`-7.23%`) | 240.51 | 402.21 | 510.08 | 325.00 | — | — | `efed6c0bdc46` (`0` flips) | **KILL** (`1x C1` regression) |
| `DFlash2 maybeRerank` (`M=7`) | P1-A | 279.01 (`-1.65%`) | 226.02 | 416.29 | 530.44 | 330.53 | — | — | `efed6c0bdc46` (`0` flips) | **KILL** (`1x C1` regression) |
| `W7-NEON-08` Role A (`HEAD_RERANK=0`) | P1-B | 285.24 | 226.84 | 198.11 | 270.93 | 254.35 | — | **17/20** (`P10, C2, C6`) | `efed6c0bdc46` | **KILL** (`Hard-20` & `C2/C3` collapse) |
| `W7-NEON-08` Role B (`HEAD_RERANK=1`) | P1-B | 276.33 | 228.01 | 193.44 | 264.87 | 246.41 | — | **16/20** (`P02, C2, C4, C6`) | `efed6c0bdc46` | **KILL** (`Hard-20` & `C2/C3` collapse) |
| `GDN_FP4` Shot 2 (`out_fp4`) | P2 | 261.43 (`-7.85%`) | 236.16 | 441.21 | 519.34 | 340.19 | 13,434.30 | **17/20** (`P05, P10, C6`) | `7bf10cab41b7` | **KILL** (`Hard-20 < 19/20`, `-7.85% C1`) |
| `GDN_FP4` Shot 1 (`vz_fp4_out_bf16`) | P2 | 271.09 (`-4.44%`) | 253.42 | 416.45 | 518.57 | 339.17 | 12,797.22 | **16/20** (`C2, C4, C5, C6`) | `644325ed7ea7` | **KILL** (`Hard-20 < 19/20`, `-4.44% C1`) |
| `W8-NEON-08` (`statepure_fp4`) | P2 / W8 | 277.78 (`-2.08%`) | 220.33 | 384.15 | 486.16 | 323.46 | 12,638.97 | **16/20** (`P02, C2, C4, C6`) | `a804bec8391b` | **KILL** (`Hard-20 < 19/20`, `-2.08% C1`) |
| `GDN_FP4` Shot 3 (`w5_fp8g`) | P2 | 276.83 (`-2.42%`) | 236.19 | 440.48 | 518.33 | 338.50 | 12,557.31 | **17/20** (`P02, C2, C6`) | `c50f391ecc48` | **KILL** (`Hard-20 < 19/20`, `-2.42% C1`) |
| `W6-D02 CLUSTER-MCAST` | P3 | — | — | — | — | — | — | — | — | **CONFIRMED KILL** (`R=1.00 <= 1.15`, no TMA mcast) |
| `W7-P01 WIDTH-HORIZON` | P4 | — | — | — | — | — | 12,956.10 (`-3.27%`) | — | — | **FAST-KILL** (`PF64k -5.09%` `12,616.74`) |
| `FUSED_ROWS=256 + HCN_DOWN_MT=1..4` | P4 | — | — | — | — | — | 13,244..13,597 | — | — | **NOT KEPT** (< `13,681.26` default `FUSED_ROWS=768`) |
| `W6-P02` / `W7-P02` / `W7-L01..02` / `W6-P01` | P4 | — | — | — | — | — | — | — | — | **DEFER (`W6-P02`) / KILL** |

### Key Diagnostic Takeaways
1. **Why all 4 `GDN` quant shots failed `Hard-20`:** Converting FP8 weights to NVFP4 (`out_fp4`, `vz_fp4_out_bf16`, `statepure_fp4`, `w5_fp8g`) introduced quantization error in recurrent DeltaNet / HC paths (`Math 12/12` on `vz_fp4_out_bf16` proved `out_proj` BF16 fixes `P05`/`P10`, while Code `C2`/`C4`/`C5` and `P02` remained sensitive to `V+Z` or `Q+out_proj` precision). Native `nvfp4.Prompt` (`W8-GDN-FP4` / `W5-NEON-08`) still belongs to `M-Quant` / `M4C` with genuine calibrated weights rather than lossy post-hoc FP8->NVFP4 re-quantization.
2. **Why `W6-Z01`, `DFlash2 maybeRerank`, and `W7-NEON-08` killed:** Slot tilt (`W6-Z01`) and `DFlash2 maybeRerank` added per-step overhead on `1x C1` without improving acceptance enough (`-7.23%` / `-1.65%`). `W7-NEON-08` teacher tiebreak broke near-tie math/code trajectories (`17/20` and `16/20`) and halved `C2`/`C3` throughput (`198`/`271` tok/s).
3. **`TF_FLASHNEXT_CHUNK_SOLO=16384` `A-B-B-A` resolution:** Challenger's true 4-leg `A-B-B-A` (`8192` vs `16384` on `FN-2+` ctx) overturned the single-direction `+2.14%` `PF32k` claim (`13,456.68` vs `13,397.75` = `+0.44%`, `B1 < A1` amid monotonic `13,544.81 -> 13,538.02 -> 13,375.34 -> 13,250.69` thermal drift, `-0.06%` `1x C1@256`, `+3.06 GiB` VRAM at `32k`). `CHUNK_SOLO=16384` is not recommended at `32k`, and its single-direction `256k` Needle observation (`10,894.07` PF, `+8.06%`, `+7.11 GiB` VRAM `76,440` vs `69,156 MiB`) remains `UN_ABBAD_SINGLE_DIRECTION_ONLY` (requiring 4-leg `A-B-B-A` if ever promoted).

---

## 3. Clean `a6d86e3bb6` Baseline Verification & Gate Proof

### 3.1 Full 6-Pillar Verification (`VERIFY_BASE_8K`, `--context 262144 --parallel 4 --kv-cache fp8`, `1024`-tok `reps=3`)
- **Decode (`1x C1` first):** `1x C1 = 303.45` (`C1_SHA=a3db978785ba`), `1x S1 = 237.48`, `C2 = 447.11`, `C3 = 556.92`, `S2 = 307.02`, `DEC_GEO = 353.36` tok/s.
- **Cold Prefill (`reps=3`):** `PF16k = 12,684.74`, `PF32k = 12,598.92`, `PF64k = 12,301.17`, `PF131k = 11,624.19` tok/s.
- **Agentic (`reps=3, warm`):** `GEO_ALL = 636.1`, `GEO_RAW = 559.0`, `GEO_JSON = 723.8`, `AGG = 643.1` tok/s (`2410` tok in `3.75s`).
- **Needles:** `135k` (`11,108.48` PF / `151.94` dec, PASS) & `256k` (`10,081.90` PF / `100.15` dec, PASS); `CHUNK_SOLO=16384` `256k` (`10,894.07` PF / `113.87` dec, PASS, `UN_ABBAD_SINGLE_DIRECTION_ONLY`).
- **NVML Power & VRAM (`<= 300.00 W` TDP cap):** `nvml_verify.csv`: `226` samples, avg **`243.03 W`** (transient peak `306.29 W`), peak VRAM `69,156 MiB` (`67.54 GiB`); `nvml_verify2.csv` (`16384` Needle): `471` samples, avg `76.86 W` (peak `300.05 W`), peak VRAM `76,440 MiB` (`74.65 GiB`).

### 3.2 Mandatory Static, Compiler, Exactness & Memory Safety Gates
- **`env_names.py`:** `867 variables read, 0 problems`.
- **`pr_check.py --base 1fce48c016`:** `0 error(s), 3 warning(s)` (inherited module cycles only).
- **Python Receipt Tests:** `27/27` tests OK in `12.964s` (`test_exact_receipt.py`, `test_perf_receipt.py`, `test_memory_receipts.py`).
- **Zig Host Suites:** `test-flashnext-{batch,dflash,window,warm,draw}-host` + `test-flashnext-batch-host -Doptimize=ReleaseFast` ALL PASS.
- **7-SM `ptxas -v` Audit (`sm_80, sm_89, sm_90, sm_100, sm_103, sm_120, sm_121a`):** `0 B` spills on `sm_120` and `sm_121a` across all audited FlashNext/router/FP8-expert units (`flashnext_{gdn,batch,hc,attn,hcf,hcn,fexp,mtp,dflash}`, `route_rows`, `fp8_experts`, `experts_rows`, `qmm_prefill`); `0/0/0 B` across all 7 SMs on `flashnext_{gdn,hc,attn,hcn,fexp,mtp}`, `route_rows`, `fp8_experts`, `experts_rows`; `flashnext_dflash` has `40/0/0 B` on `df_ctx_kv` & `df_block_qkv` across all 7 SMs. Pre-existing untouched `a6d86e3bb6` items: `flashnext_batch` `fn_shift_window` (`32/0/0 B` across all 7 SMs), `fn_gdn_chain_tpr{,_h8}` (`64/0/0 B` on `sm_80..sm_90`), `fn_qsa_select{,_lanes}` (`8/4/4 B` on `sm_100` & `sm_103`), `flashnext_hcf`/`qmm_prefill` spills on `sm_80..sm_90` (`0/0/0 B` on `sm_100..sm_121a`), and legacy `qmmf` (`2/124` kernels `24/40/40 B` on `sm_120`/`sm_121a`), `prompt16` (`2/8` bf16 kernels `16/64/32 B`), `flashnext_fact` (`1/2` kernels `64/84/60 B`).
- **Exactness Parity Matrix (`fn-sm120-r2`):** **`0` flips** (`6/6` `r1_16k_vs_r2_8k` incl. `p6_pad3072` `pt=7928`, `2/2` `plain_vs_draft`, `1/1` `warm_pad3072`, `4/4` `s4_parallel`; persisted in `fn_scripts/results_b4/exact_capture.json`).
- **`compute-sanitizer --tool memcheck --target-processes all --error-exitcode 1` (`/opt/tensorfold/native/bin/tensorfold-native` symlinked at `/usr/local/bin/tensorfold-native`, `--parallel 4 --kv-cache fp8`, `4x` concurrent HTTP 200 `[(200, '17'), (200, '34'), (200, '51'), (200, '68')]`, graceful `SIGTERM` to child PID + `docker wait`):** **`========= ERROR SUMMARY: 0 errors`**, exit code `0` (`fn_scripts/results_b4/memcheck.log`, `88` lines, `6,287 B`; `nvml_memcheck.csv`: `52` samples, avg `76.90 W`, max `151.16 W`, `300.00 W` cap, `60,928 MiB` VRAM).

---

## 4. Ready-to-Append `ledger.jsonl` Record

```json
{"ts_utc": "2026-12-06T16:58:00Z", "milestone": "M-FP2-B4-SM120", "silicon": "sm_120", "gpu": "RTX_PRO_6000_Blackwell_MaxQ_300W", "commit": "a6d86e3bb6a9a55d41353391a1fe3bed2639f096", "image": "tensorfold-qwen4:fn-sm120-r2", "event": "baseline_verified_all_candidates_killed", "c1_1x_256": 283.69, "c1_1x_1024": 303.45, "s1_1x_1024": 237.48, "c2_1024": 447.11, "c3_1024": 556.92, "s2_1024": 307.02, "dec_geo_1024": 353.36, "pf16k": 12684.74, "pf32k": 12598.92, "pf64k": 12301.17, "pf131k": 11624.19, "agentic_geo_all": 636.1, "needle_135k": "PASS", "needle_256k": "PASS", "hard20": "19/20", "exact_flips": 0, "chunk_solo_16384_abba_32k_pf_pct": 0.44, "chunk_solo_16384_abba_32k_c1_pct": -0.06, "chunk_solo_16384_abba_32k_vram_delta_gib": 3.06, "chunk_solo_16384_disposition": "REJECTED_AT_32K_NOISE_256K_UNABBAD", "chunk_solo_16384_needle_256k_pf_unabbad": 10894.07, "kept_code_patches": 0, "killed_candidates": ["W6-Z01", "DFlash2-maybeRerank", "W7-NEON-08-RoleA", "W7-NEON-08-RoleB", "GDN-out_fp4", "GDN-vz_fp4_out_bf16", "W8-NEON-08-statepure_fp4", "GDN-w5_fp8g", "W6-D02", "W7-P01", "FUSED_ROWS=256+HCN_DOWN_MT=1..4", "W6-P01", "CHUNK_SOLO=16384@32k"]}
```
