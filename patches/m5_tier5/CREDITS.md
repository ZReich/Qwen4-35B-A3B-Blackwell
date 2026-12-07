# Credits and Attributions (`patches/m5_tier5/`)

The `m5-tier5` Tier-5 Adversarial Hardening patch series (`d92575efe896c1f743a061de1e40ad54fdd7ba83`, layered directly over frozen `M4C` `86f911d076de79a27afec591342014279ef9241f`) builds on:

- **ashhart/TensorFold** (`@ashxhart` on X, `https://github.com/ashhart/TensorFold`, base commit `3d0b1b5043a04b595c9ec5241af0f731054613df` + fixes up to `831997cab`): Apache-2.0 (`LICENSE`; pre-0.6.0 code retains `LICENSES/MIT.txt`; see `NOTICE` and `THIRD_PARTY_NOTICES.md`). Core `tensorfold-native` runtime, `flashnext` CUDA/Zig architecture, `tool_parse.zig`/`tool_stream.zig`, and `DFlash2` engine infrastructure.
- **SSHdotCodes** (`https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000`): Apache-2.0. `TF_FLASHNEXT_DFLASH_V65K` (`65K+512` `NVFP4` DFlash2 draft vocabulary with `top16` BF16 rerank against resident `head_slots`), hardened in `m5-tier5` via `df_v65k_mask` pre-`top16` unpopulated ring-slot masking and `n==0` `sp.last_pos` updates.
- **tonyd2wild** (`https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark`): MIT. `TF_FLASHNEXT_TABLE_WARM=1` PLE page-cache warm-up flag, covered in `m5-tier5` by a non-skipped `warmIf(true)` / `deinit()` host test in `cuda_ple_ahead.zig`.
- **SealKV & HybridQuant** (Lijie Yang, Tri Dao et al., `https://arxiv.org/abs/2612.02036`, CC BY 4.0; Minseok Shin, `https://arxiv.org/abs/2611.38968`, arXiv Non-exclusive 1.0 / `https://github.com/skytinstone/hybridquant`, MIT): FWHT-16 `sealkv3` + `16k ikc ring` and `TF_FLASHNEXT_KV_FP8_MASK`, covered by boundary tests across `{0,1,63,64,65,16384,16385,1048576}` in `cuda_sealkv_snap_test.zig`.
- **ZReich/local-ai-lab** (Zach Reichert, `https://github.com/ZReich/local-ai-lab`): Apache-2.0. `W6-Z01` `slot_tilt` + `gittinsAlpha` (`sms < 96`) and `DRAFTER_BIAS=1` speculative feedback hardening (`noteDraftLen` for Gittins-truncated rounds `L < 7`).
- **Multi-Family Frontier Research**: Universal & Qwen4 breakthroughs from `Astra 6.2`, `Gemini 4 Neon`, `Opus 5.5`, and `Grok 4.7` (`W6-Z01` `SLOT-TILT`, `W6-U04` `GITTINS-BLOCK`, `W10-D02` `DRAFTER_BIAS`).

See `../m4c/CREDITS.md` for the full list of upstream `M4C` community attributions.
