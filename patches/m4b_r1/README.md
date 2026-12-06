# `patches/m4b_r1/`

M4B Round 1 patch series (including Iteration 2 `cuda_qmmf` remediation) for **Qwen4-35B-A3B-FP8** on `sm_121` (`spark-2`, NVIDIA GB10, 48 SMs).

- **Base commit**: `20cf98c026e8b692bb06ce5c2c873e5f524b5df3` + `patches/m2_baseline/0001..0003.patch` (HEAD `33b1ff294`).
- **Branch**: `qwen4-blackwell-m4b-r1` (`bf009aa2f` -> `a801362be`).
- **Apply**:
  ```bash
  git am ../patches/m2_baseline/000*.patch
  git am ../patches/m4b_r1/000*.patch
  ```
- **Contents**:
  - `0001-qwen4-M4B-R1-sm_121-qmmf-EXP-054-fp8g-1-warp-q4_rout.patch` (`bf009aa2f`):
    - `qmmf` dense Tensor Core path (`cuda_qmmf.zig`, `qmmf` + `qmmf_group`), plus `EXP-054` 4-tier asymmetric block-128 `.fp8g` dense quantization (`dense_fp8.zig`, `TF_QWEN4_DENSE_FP8=0|1|2`, `TF_QWEN4_LMHEAD_FP8=0|1`).
    - `q4_route` 1-warp (`32`-lane) parallel softmax (`qwen4_moe_route.cuh`).
    - Decoupled `window=16` verify and `prefill_rows=2048` (`max 4096`) with `head_last_only=true`, plus `hc_layout.zig` / `core/hc_*` / `weight_only.zig` `128 -> 4096` row cap parity fix.
    - `EXP-061a` adaptive Chunk-WY GDN prefill (`qwen4_gdn_wy.{cu,cuh}`, `BT=32 <= 18.125 KiB` on `sms < 96`, `BT=64 <= 43.75 KiB` on `sms >= 96`, `TF_QWEN4_GDN_WY_TILE=0|32|64`).
    - `native_host.zig` `.hf_fp8` policy string fix (`"Qwen4 MoE, HF block-FP8 routed weights with bf16 activations"` instead of `"TFQ5"`).
  - `0002-qwen4-M4B-R1-It2-TF_QWEN4_QMMF_SAFE-small-N-router-g.patch` (`a801362be`):
    - **`TF_QWEN4_QMMF_SAFE`** (`bool`, default `true`): keeps small-N (`n < 64`: `shared_expert_gate`, `block_inject_weight`, `in_proj_a/b`) and `.mlp.gate` (`n=256` router) on exact FP32-accumulated `weight_only` instead of BF16 `qmmf`, restoring `Math=10/10, Code=5/5, Hard-20=18/20 (90.0%)` (`P02=212, P07=299, P10=26, C2=PASS`) at both `max_tokens=2048` and `4096`, and `6/6` drafted-vs-undrafted greedy exactness.
    - **`TF_QWEN4_QMMF_PIN_SK1`** (`bool`, default `false`): optional A/B toggle pinning `splitK=1` on `qmmf` matrices with `n <= 256` (verified inferior to `QMMF_SAFE=1` at `17/20` Hard-20 due to `P05_binom_mod`).
    - Fixed latent pre-Hopper `part = 0` (`MissingLanePart`) bug in `cuda_qmmf.zig` (`launchRuns` now allocates scratch `part_addr` via shared `matmulWeight` helper).
    - Registered env vars in `environment.zig`, `environment_valid_cases.zig`, `docs/environment-names.md`, `docs/environment.md` and added `qmmfSafeExcluded` unit tests in `dense_fp8.zig`.
