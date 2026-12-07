# `patches/m5_tier5/` — Tier-5 Adversarial Hardening Fixes & CPU Tests

Pure-LF `git format-patch` series (`86f911d076de79a27afec591342014279ef9241f..d92575efe896c1f743a061de1e40ad54fdd7ba83`) layered directly on top of frozen `M4C` (`86f911d076de79a27afec591342014279ef9241f`).

## Patch Series (`86f911d076de..d92575efe896`)
1. `0001-fix-flashnext-server-Tier-5-adversarial-hardening-fi.patch` (`d92575efe896c1f743a061de1e40ad54fdd7ba83`):
   - **Fix 1 (`V65K` Unpopulated Ring Slots + `n == 0` `last_pos`)**: Adds `df_v65k_mask` in `flashnext_dflash_v65k.cuh` and invokes `V65k.maskLogits()` in `cuda_dflash_block.zig` before `df_top16_part` so unpopulated ring slots (`v65k_map[local_id] < 0`) are masked to `-INFINITY` instead of `0.0f` evicting negative static logits (preserving `p = 0.1451` vs `3.96x` inflation). Fixes `select()` `n == 0` fallback in `cuda_dflash_select.zig` to break and update `sp.last_pos` cleanly.
   - **Fix 2 (`tool_xml.zig` + `tool_parse.zig` + `tool_stream.zig`)**: Parses sequential `<function=...>` calls inside `<tool_call>` consistently across `max_calls=null`, `max_calls=1`, and streaming (`Streamer` `.closing`), decodes standard XML entities (`&lt;`, `&gt;`, `&amp;`, `&quot;`, `&apos;`) in a single left-to-right pass (with split-entity holdback in `.value`), and skips embedded literal `</parameter>` substrings followed by non-tag payload.
   - **Fix 3 (`DRAFTER_BIAS=1` + Gittins Truncation `L < 7`)**: Adds `Drafter.noteDraftLen()` in `cuda_dflash.zig` and records actual `L = l.chain.n` after `gittinsChain()` in `cuda_lanes_dflash.zig` / `cuda_lanes_draft.zig` so all-accepted truncated rounds (`d_acc == L < 7`) do not falsely apply `-0.55` to unsubmitted `last_drafts[L]`.
   - **Tier-5 Zig Unit Tests**: Covers all 6 Zig targets (`cuda_dflash_v65k.zig`, `cuda_dflash_select.zig`, `cuda_dflash_draw.zig`, `cuda_sealkv_snap_test.zig`, `tool_xml_test.zig` + `tool_stream_test.zig`, and non-skipped `cuda_ple_ahead.zig` `warmIf(true)`/`deinit()`), plus `test-flashnext-tier5-host` and `test-tool-xml-host` build steps.

## Apply & Build
```bash
git checkout 86f911d076de79a27afec591342014279ef9241f
git am /path/to/patches/m5_tier5/000*.patch
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dsm=120,121 -Dnative-fp-decode=true fatbins native
```

## CPU & Compiler Verification Gates (`d92575efe896c1f743a061de1e40ad54fdd7ba83`)
- Docker image: `tensorfold-qwen4:m5-final-sm120-121` (`sha256:9c3125ae7b17c7a06692c787913305a1bacfb3ef234526295a07e3045260a39d`, `tf.sm="120,121"`, `tensorfold-native 1.3.8`)
- `python3 tools/zig/lean_check.py`: `0` new violations (`148` baseline across `9822` files, all modified/added files `<= 594` lines)
- `python3 tools/pr_check.py --base 86f911d076de79a27afec591342014279ef9241f`: `0 error(s)` (`0` new lean findings, `0` new import cycle/cross-family edges)
- `python3 tools/zig/env_names.py`: `889 variables read, 0 problems`
- 7-SM `nvcc --ptxas-options=-v` (`sm_80, sm_86, sm_90, sm_100, sm_120, sm_121, sm_121a`): `0 B` spills across all 7 FlashNext CUDA files; `0/0/0 B` stack/spills on `df_v65k_mask`, `df_v65k_rerank`, `df_v65k_pack_rows`, `df_v65k_amax`, `df_top16_part`, `df_top16_merge`
- Uncached Zig host suites: `test-flashnext-tier5-host` (`60/60`), `test-tool-xml-host` (`7/7`), `test-tool-stream-regressions-host` (`81/81`), 20-step FlashNext + tool sweep (`959/963`, `4` skipped), `test-flashnext-mtp-prefill-host` (`43/43`)
- Local Python suite (`tests/`): `133 passed, 4 skipped` (`tests/test_tier5_adversarial_cpu.py`) and `python scripts/privacy_check.py`: `OK: 0 CRLF files, 0 privacy leaks.`

See [`CREDITS.md`](CREDITS.md) for full open-source and community attributions.
