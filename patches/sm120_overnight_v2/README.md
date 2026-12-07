# `sm_120` Overnight Speed Climb v2 Patch Series (`d92575efe896..6ced92bbf60d`)

Four clean, pure-LF `git format-patch` commits layered atop certified `M5 Tier-5` (`d92575efe896c1f743a061de1e40ad54fdd7ba83`), built and certified in `tensorfold-qwen4:sm120-v2-overnight` across BOTH `RTX PRO 6000 Blackwell Max-Q` (`sm_120`, strictly `<= 300.00 W`) GPUs for Official FP8 (`Qwen4-35B-A3B-FP8`) and `<= 24 GiB` `EXL3-3090-v1` (`2.633 bpw`, `sealkv3 + KV_FP8_MASK=1 + PLE_GPU=0`).

## Patches

1. **`0001-flashnext-verified-SAM-multi-drafter-48-row-copy-win.patch`** (`868010941c`)
   - Pure-Zig online Suffix Automaton (`sam_drafter.zig`, Blumer 1985) wired into `json_copy.zig` (65K token cap, `O(1)` amortized insert/query, `last_pos`/`prev_pos` recency).
   - Extended `sm_120`/`sm_121` copy-pricing table in `cuda_lanes_dflash.zig` from `width = 1..16` to **`width = 1..48`** (`TF_FLASHNEXT_COPY_WINDOW_48=1` default, `TF_FLASHNEXT_FIRST_COPY_ROWS=16`, `TF_FLASHNEXT_COPY_MIN_MATCH=4`, opt-in `TF_FLASHNEXT_RELAY_DRAFT=0`).
   - Auto-enabled `8192`-row solo prefill chunk on `tp=1` (dynamically drops back to `busy_chunk` whenever a second stream decodes concurrently).
   - **0 flips** (`Plain == DFlash2` exact SHA); lifts `1x` Agentic `GEO_JSON` **`721.8 -> 826.2 tok/s`** (`+14.5%`, FP8) and **`734.8 -> 828.0 tok/s`** (`+12.7%`, EXL3; `edit_file_json_py = 1,030.0 tok/s 1x`).
2. **`0002-flashnext-C-64-Chunk-WY-FP16-Tensor-Core-GDN-prefill.patch`** (`3c008ae6bc`)
   - Added `flashnext_gdn_wy64.cuh` (`fn_gdn_wy64_stage1` + `fn_gdn_wy64_stage2`): `C=64` Chunk-WY FP16 Tensor-Core GDN prefill using 4-warp block-recursive `16->32->64` Neumann inversion, `grid=(32, 8)` 256-CTA SM saturation on 188-SM `sm_120`, and strict lower-triangular `kt <= warp` MMA skip (`-37.5%` MMA FLOPs on `U`, `W`, `P @ Delta`).
   - Zero extra VRAM (reuses dead `s.gv` & `s.ys` buffers), gated by `TF_FLASHNEXT_GDN_WY64=1` for `rows >= 128` only (decode rows `< 128` stay 0-ULP bit-identical).
   - `0/0/0 B` register spills across all 7 architectures (`sm_80..sm_121`).
   - Cuts GDN prefill `2.3x+` and lifts FP8 cold prefill `16K` A-B-B-A **`13,100.5 -> 15,305.3 tok/s`** (`+16.8%`; `8K = 15,426.1`, `128K = 13,749.6`), preserving `Hard-20 = 19/20` and `980K` Needle PASS (`87.46 tok/s` dec!).
3. **`0003-flashnext-bit-exact-sm_120-decode-kernels-reduce_act.patch`** (`63548dfbc6`)
   - `fn_hc_reduce_act_sk1_clean` (`17` regs, `0` SMEM, `0` barriers, `0/0/0 B` spills) replacing bloated 1024-thread `part[32]` + `XS` serial reduction on native `SK=1` readouts.
   - `tf_route_topk_warp` (1-warp 32-thread, `0` SMEM, `0` `__syncthreads()`, `34` regs, `0/0/0 B` spills) for `NE <= 256, TOPK <= 32`.
   - Adaptive `sm_120` defaults: `qmmf` `half_below = 256` on `sms >= 128` (keeps `96` on smaller GPUs), `TF_FLASHNEXT_GRAPH_TAIL=1`, `TF_FLASHNEXT_GDN_CHAIN_TPR=1`.
   - **0-ULP bit-identical** on both FP8 (`1x C1@1024 = 339.84 tok/s`, `340.41` peak, exact `sha=a3db978785ba`) and EXL3 (`1x C1@1024 = 297.97 tok/s`, `299.53` peak, exact `sha=d752db695dc2`).
4. **`0004-flashnext-EXL3-coalesced-sealkv3-skip-y-down_combine.patch`** (`6ced92bbf6`)
   - Half-warp coalesced `uint64_t` (`13 x 8 B = 104 B`) + divergence-free `__shfl_sync` `fetch_a2` for `sealkv3` (`0-ULP` bit-exact, `0/0/0 B` spills across `sm_80..sm_121`).
   - Skips dead per-slot `a.y` FP32 stores in `tf_exl3_down_combine` when `a.wts != nullptr` (`1.73x` faster `down_combine`, `0-ULP` bit-exact).
   - Adds `TF_FLASHNEXT_EXL3_PREFILL_MXFP8` (default `1` on `sm >= 120`): routes `sub >= 128` prefill chunks to Blackwell `exl3_mxfp8` while keeping decode (`sub < 128`) 100% bit-exact -> lifts EXL3 cold prefill `16K` A-B-B-A **`7,876.8 -> 10,265.0 tok/s`** (`+30.3%`; `8K = 10,534.5`), preserving `Hard-20 = 18/20` and `255K` Needle PASS at `22.40 GiB <= 24 GiB` (`291.84 W` peak, `0` samples `> 300 W`).

## Verification Summary (`tensorfold-qwen4:sm120-v2-overnight`)

- **7-SM `0/0/0 B` Spill Audit:** `49/49` PASS across `sm_80, sm_86, sm_89, sm_90, sm_100, sm_120, sm_121`.
- **`compute-sanitizer --tool memcheck`:** `0 errors` (`exit_code=0`) on BOTH Official FP8 and `EXL3-3090-v1`.
- **NVML Strict `<= 300.00 W`:** `-pl 285` verified `max_power = 285.23 W` (FP8) / `291.84 W` (EXL3), `0` samples `> 300.00 W`.
- **Exactness (`0` Flips):** `Plain == DFlash2` (`True`) on BOTH FP8 (`efed6c0bdc46`) and EXL3 (`a89a6b31d0ba`); `Hard-20` `19/20` (FP8) / `18/20` (EXL3); `980K` FP8 Needle PASS & `255K <= 24 GiB` EXL3 Needle PASS.
