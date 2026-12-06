# Qwen4-35B-A3B Frontier Phase-1 Handoff (`flashnext` + `DFlash2` Pivot)

> **Status:** Phase-1 legacy single-load Frontier screening is cleanly concluded on pivot to `ashhart/TensorFold` `flashnext` + `RadixArk/Qwen4-35B-A3B-Dflash2` across all 4 GPUs. Zero Batch-3 Iteration-2 GPU runs were executed after the strategic pivot; `server1` GPU 1 is clean and free of Batch-3 jobs/locks.

---

## 1. Phase-1 Verified Wins (`Batch 1` + `Batch 2`)

### 1.1 Frontier Batch 1 (`18` Actionable Blueprints PASS / `36` Kills)
- **Summary (`results/frontier_batch1_survivors.{json,md}`):** `50` ideas evaluated (`FR-B1-S01..S25`, `Q01..Q25`), **`14` standalone Stage-2 PASS + `4` Stage-3 Zombie-Synergy PASS (`18` total)**, `36` honest `KILL`s.
- **TensorFold Kernel Winners (`sm_120` / `sm_121`):**
  - `FR-B1-S01`: Packed GDN/QSA projections (`N_qsa=9856`) -> `3.13x–10.66x` vs scalar and `1.78x–1.79x` vs separate cuBLAS at `B>=4` (`B=1` is `1.42x`, `< 1.5x` bar).
  - `FR-B1-S07` + `FR-B1-S09`: L2-pinned circular ring `conv1d+SiLU+L2norm` (`16.71x–20.50x` vs 7 eager ops, `32.8 us` at `B1`) + zero-copy `K<=16` GDN speculative verify (`2.09x–2.41x`, BF16 `diff<=4.9e-4`).
  - `FR-B1-S14` + `FR-B1-S25` + `FR-B1-S16`/`S23`/`S21`: Single-pass QSA `chunks+merge+gate` (`1.60x` `B1`..`19.87x` `B16`), fused `HC+RMSNorm+Dynamic FP8` (`1.50x–1.52x`, `KL=0.00489`), slot-256 shared-expert MoE fusion (FP8 `1.16x–1.20x`) / fork-stream overlap (EXL3 `1.12x–1.18x`), `C>=2` multi-stream overlap (`1.38x–1.91x`), and `FR-B1-S22` (`sm_121` UMA GPU-direct PLE proxy `2.60x–4.59x`, awaiting Spark A-B-B-A).
- **Quantization & Co-Design Winners:**
  - `FR-B1-Q12` (`SwiGLU-PairScale`, `+14.74%` held-out MSE cut) & `FR-B1-Q13` (`DownProj-ShrinkLDLQ`, `+36.07%` held-out MSE cut) via true backward `j=127..0` `ldlq_block_wht` Cholesky feedback (`0%` runtime cost, `shared_gu_in` compliant).
  - `FR-B1-Q06` (`Tri-Band 248K lm_head` with specials `>=248044` pinned in FP8: `204.40 MB/tok`, `KL=0.00153`, `Top1=99.77%`, `NeedleKL=0.00068`).
  - `FR-B1-S08` (`GDN Online Low-Rank State r=16`: `KL=0.00261`, `Top1=100%`) + `FR-B1-Q19` (`ShExp-WH-NVFP4`).
  - `ZOMBIE-1` (`1.2005 GiB` dense), `ZOMBIE-2` (`0.301 GiB` embed), `ZOMBIE-3` (`Ring+INT6/INT8` GDN state), `ZOMBIE-5` (`MTP(t+1)->SAM16` JSON arbiter `+0.442 tok/rnd`).

### 1.2 Frontier Batch 2 (`6` Strict PASS + `4` Zombie PASS / `38` Kills)
- **Summary (`results/frontier_batch2_survivors.{json,md}`):** `50/50` Stage-1 PASS, **`6` strict Stage-2 PASS**, `6` policy/conditional/deferred, `38` honest `KILL`s, and **`4/8` Stage-3 Zombie PASS** (`10` actionable blueprints).
- **Strict Stage-2 Survivors:**
  - **`FR-B2-26` (`BFP15-64B`)**: Block-32 shared-exponent 15-bit mantissa GDN recurrent state (`2x` state memory/BW reduction vs BF16 with zero drift).
  - **`FR-B2-07`**: Exact-rerank Top-64 FP8/BF16 `lm_head` + grammar row union.
  - **`FR-B2-39`**: Engram receipt + token-hash lookahead async PLE prefetch (zero page-fault jitter).
  - **`FR-B2-22`**: Targeted mini-QAD / rank-16 SVDQ folded into HC-mixers & sensitive writers.
  - **`FR-B2-37`**: PLE-gated residual Lyapunov outlier firewall.
  - **`FR-B2-44`**: 1-bit trellis parity twin for antithetic batch-2 first-order error cancellation.
- **Stage-3 Zombie Composite Winners:**
  - **`B2-ZOMBIE-6`**: `17.493 GiB` GPU + `20.48 GiB` Host PLE, `KLD_net = 0.049407` (`B2-ZOMBIE-6_P2_IQ4`: `17.493 GiB` GPU + `11.52 GiB` Host PLE).
  - **`B2-ZOMBIE-1`**: `21.433 GiB` GPU, `0.0 GiB` Host PLE; **`B2-ZOMBIE-4`**.

---

## 2. Structural Silicon & Verification Laws Learned in Phase 1

1. **Noise Floor Discipline (`eta_0`):** `eta_0_b1_vs_b8 = 0.0071` applies ONLY to `B=1 vs B=8` comparisons (`results/frontier_b2_noise_floor.json`). Intra-batch `B=8 vs B=8` comparisons have `eta_0_kernel_toggle = 0.0` — never inflate `eta_0 = 0.0071` inside `B=8 vs B=8` quality gates.
2. **Fail-Closed McNemar Gate:** Every quality gate must reject degradation when `n_10 > n_01 and exact_p < 0.05` (`_mcnemar_ok`). Small `KLD_net` alone does not excuse statistically significant hard-set regressions.
3. **Full 40-Layer Architecture Accounting (`3xGDN + 1xQSA + HC + shared_expert`):** Prefill (`LAYER-MAJOR-CASCADE`), decode ABFT/CUDA-graph collapse, and SGEA/KV pruning must include ALL `3xGDN + 1xQSA + HC + shared_expert` layers (and `10/10` QSA layers rather than single-layer proxy hooks like L35 alone).
4. **Real Baselines (`EXL3 QTIP` + `true post-final-norm` logits):** Any sub-2-bpw algebraic code (`HERMITIAN-A`, `GOLAY-LEECH-24`) MUST beat actual `quantize_exl3_batch` (`EXL3 K=2`) on the identical calibration/evaluation slice without unbound `4*round(...)` quotient cheats or unbounded level explosions. Speculative drafting (`PREFIX-RESUME-SPEC`) MUST read `model.modules[-1]` post-final-RMSNorm hidden states (never un-normed raw pre-norm hidden states).
5. **Cold-DRAM & ABBA TDP Realism:** Bit-level / packetized GEMVs (`KRONE-QTIP-PACKET`, `GOLAY-LEECH-24`) must benchmark genuine cold-DRAM `> 160 MiB` workloads (`diff < 1e-3`), and power/TDP gates (`TOGGLE-TSP`) must measure background NVML telemetry over warmed-up 4-leg `ABBA` schedules rather than polluting the hot GEMM loop with NVML sync calls.
6. **Target-Silicon Honesty:** Work executed only on `sm_120` must never be reported as verified `sm_121` Spark UMA `PASS` (`PROJECTED_FROM_SM120_UNEXECUTED`).

---

## 3. Frontier Batch 3 Exact Status (`PAUSED_ON_FLASHNEXT_PIVOT`)

- **Packaging & Raw Artifacts (`results/frontier_batch3_survivors.{json,md}`, `results/frontier_batch3_all50.md`, `results/frontier_batch3_raw.json`, `results/frontier_b3_raw.json`):**
  - **Stage-1 Math:** `50/50 PASS`.
  - **Stage-2 Verified PASS:** **`0/50`** (Iteration-2 GPU re-runs were cancelled/not started upon the `flashnext` + `DFlash2` pivot).
  - **`PAUSED_ON_FLASHNEXT_PIVOT` (`13` Stage-2 candidates + `2` Stage-3 stacks):** All 13 Wave-1 `PASS` items (`FR-B3-01, 03, 05, 08, 12, 16, 23, 25, 28, 31, 38, 42, 43`) and `B3-ZOMBIE-1`, `B3-ZOMBIE-2_SM121_Spark_UMA` are explicitly marked **`PAUSED_ON_FLASHNEXT_PIVOT`** (never reported as verified `PASS`).
  - **Honest Deferred & Negatives Preserved:** `4` `DEFERRED_TO_TENSORFOLD` (`FR-B3-18, 21, 24, 40`) + `33` honest Stage-2 `KILL`s + Stage-3 `KILL`s (`B3-ZOMBIE-3, 4, 6`) + `B3-ZOMBIE-5_CONTROL`.
- **Wave-1 Audit & Challenger Falsifications Resolved in Remediated Scripts (Ready on Disk, Unrun):**
  - `FR-B3-31` (`HERMITIAN-A`): Wave-1 `4*round(...)` quotient cheat removed; Challenger showed strict 4-level $\mathbb{F}_{16}$ Hermitian code is ~`3.111x` worse than scalar on `1.504 bpw`.
  - `FR-B3-23` (`PREFIX-RESUME-SPEC`): Wave-1 hooked un-normed hidden state (`p_acc=0.7719`); Challenger showed true `model.modules[-1]` post-norm state drops `p_acc` to `~0.0061` without trained cross-layer adapter.
  - `FR-B3-05` (`TOGGLE-TSP`): Wave-1 had NVML polling inside the hot loop + no `uint8` toggle minimization; Challenger ABBA showed `dW ~ 0.11%` (`< 2%`).
  - `FR-B3-01` (`LAYER-MAJOR-CASCADE`): Wave-1 dropped GDN/QSA and leaked VRAM via `X_sorted`/`Y_sorted`; remediated to full `3xGDN + 1xQSA + HC + shared_expert` with `<= 512 MiB` VRAM cap (Challenger 40L projection ~`1610.2 tok/s`).
  - `FR-B3-16` (`Batched Tier-0 + ABFT`): Wave-1 batched parallel instead of dependency-respecting sequential `220->150` and ignored weight bit-flips (`Challenger` seq=9.88ms, slower than 220 launches).
  - `FR-B3-28` (`GOLAY-LEECH-24`), `FR-B3-08` (`RENT-TILE`), `FR-B3-12` (`KRONE-QTIP-PACKET` `.sum()` proxy replaced with real Triton `3ptr` vs `256B_pkt`), `FR-B3-43` (`SGEA-SURPRISE-VAULT` 1/10 -> 10/10 QSA), `B3-ZOMBIE-1` (`K=4 -> K=3`, dynamic VRAM, measured `eval40_tok_s`), `B3-ZOMBIE-2` (`PROJECTED_FROM_SM120`), plus unchallenged-caveat fixes on `FR-B3-03`, `25`, `38`, `42` are all cleanly implemented in `scripts/frontier_b3_2a..2d`, `frontier_b3_zombie.py`, and `frontier_b3_package_results.py`.

---

## 4. `flashnext` + `DFlash2` Ready Wave 1–5 Top-Survivor Triage (`272` Ideas, Zero GPU Runs)

Once Tracks A/B/C lock the native `ashhart/TensorFold` `flashnext` + `RadixArk/Qwen4-35B-A3B-Dflash2` 4-GPU baselines, prioritize Phase-2 `flashnext`-native screening over these highest-leverage multi-model convergences from `docs/hourly_frontier/wave_01..05_*.md` (`272` total ideas):

### Tier 1 — Immediate `flashnext` + `DFlash2` Integrators (Proven Foundations + Unrun Remediations)
1. **`FR-B2-26` (`BFP15-64B`) + `FR-B2-07` (`Top-64 Exact-Rerank lm_head`) + `FR-B2-39` (`Async PLE Lookahead`) + `B2-ZOMBIE-6` (`17.493 GiB` GPU / `20.48 GiB` Host PLE):** Direct Phase-1 verified foundations for low-VRAM / high-throughput `flashnext` decode + `DFlash2` host-PLE overlap.
2. **`W2-C02` (`FR-B3-42`, DP Coalesced QSA Span Gather):** Directly optimizes non-contiguous QSA KV/sparse-page gathers using empirical `captured_qsa` span distributions; clean `flashnext_attn.cu` target after native baseline lock.
3. **`W5-Z1` / `W5-NEON-07` / `W5-ASSOC-LOCK` / `W5-Z01` (Wave-5 4-Way Row-Count-Invariant EXL3, `rows=1 ≡ rows>=16`):** Unanimous 4-model convergence (`ORDER-LOCK`, `KULISCH-INVARIANT-QTIP`, `W5-ASSOC-LOCK`, `Row-Arithmetic Compiler`) guaranteeing identical reduction trees between `B=1` decode and `rows>=16` `DFlash2` tree verification / prefill (`0` drift divergence under speculation!).

### Tier 2 — Wave 4 & Wave 5 High-Convergence Phase-2 Candidates
4. **`W4` Decode Lossless Compression (`W4-D1 CHAN-TANS` + `W4-NEON-09 WARP-MANTISSA-XOR-RANS`):** Context-conditioned tANS/rANS exploiting exponent/mantissa structure (`-18%` KV / `~5.6 bpw` FP8 weight traffic) inside `flashnext` cold-weight / KV streaming.
5. **`W5-PARAREAL-GDN` / `W5-NEON-11` (`PARAREAL-MULTIGRID-GDN-PREFILL`):** Dual-model Lions-Maday-Turinici parareal correction turning sequential GDN prefill scans into `O(1)`-depth parallel chunk sweeps inside `flashnext`.
6. **`W5-NEON-10` (`DSM-PINNED-GDN-RING`):** Keeps `30`-layer `BFP15`/FP8 GDN recurrent state permanently resident in Blackwell SMEM/Cluster DSM (`~7.68–15.36 MiB`), eliminating `100%` of GDN state DRAM traffic during decode + `DFlash2` draft verification.
7. **`W4` 3-Way CBF (`W4-01 CBF-BUDGET` / `W4-NEON-01 CBF-VIABILITY-FILTER` / `W4-U2 CBF-LOGIT`) & `W4` EIG Probing (`W4-NEON-03 EIG-PROBE-SPEC` / `W4-U3 EIG-ORACLE`):** Zero-extra-MoE-byte logit/reasoning guardrails and optimal speculative branch selection for `DFlash2` multi-branch trees.
8. **`W5` 3-Way Stability Certificate (`W5-FIBER-SMOOTH` / `W5-NEON-03 COHEN-SMOOTH-CERT` / `W5-U1 SMOOTH-CERT`):** Argmax invariance certificates over QTIP codeword fibers / routing-frozen suffixes (`KLD=0` on certified steps).

### Tier 3 — Wave-3 Specialized Silicon & Sub-2-bpw Candidates
9. **`W3-NEON-05` (`SUBBAND-KLT-QTIP`):** Full-rank activation-Hessian KLT eigen-subband partitioning + intra-Hadamard QTIP coding targeting sub-`1.5 bpw` MoE quality where uniform `HERMITIAN-A` / `GOLAY-LEECH-24` failed.
10. **`W3-NEON-09` (`DARK-SILICON-TMA`):** Power-cap-aware active-SM CTA-capping to reclaim `300 W` TDP clock boost headroom on `sm_120` during bandwidth-bound decode.
11. **`W3-NEON-11` (`RESIDUAL-NVFP4-2X`):** Asymmetric 2-slice microscaled residual `NVFP4` tensor-core path for dense / non-routed projections under `flashnext`.
