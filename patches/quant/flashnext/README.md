# `patches/quant/flashnext/` — `MQ3B1..MQ3B2` Track C (`EXL3-3090-v1` on `FlashNext + DFlash2`)

Certified `<= 24 GiB` (`24,576 MiB`) anti-drift `EXL3-3090-v1` (`2.633 bpw`) patch series layered onto `flashnext` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`MQ3B1..MQ3B2` on NVIDIA RTX PRO 6000 Blackwell Max-Q `sm_120`, `<= 300.00 W`, with `sm_121` build/7-SM spill parity).

## Exact Base, Head & Immutable Docker Image

- **Base Commit (`qwen4-flashnext-m3`)**: `7eb5b8891675382e039226dce914f67642433e85`
- **Head Commit (`qwen4-flashnext-quant`, `MQ3B2`)**: `a33061edacf9bcf147d18635db04f3f7e60382e3`
- **Verified Docker Image**: `tensorfold-qwen4:fn-quant-sm120` (`sha256:0e139e649919c1e26a3486fdbb6470a1d05bb3a81f57aa3cdc21c0890c442088`, `tf.sm="120,121"`)

## Certified Headline Summary (`1×` `C1` Single-Stream FIRST)

Tested on `server1` GPU 1 (`EXL3-3090-v1` + `DFlash2`, `Opus W9-L01 mask=1`):
- **Explicit Required Runtime Flags**:
  ```bash
  TF_FLASHNEXT_KV_CACHE=sealkv3 TF_FLASHNEXT_KV_FP8_MASK=1
  ```
  *(Repo defaults remain upstream-safe `auto` / `0`; default-on build flags include `DFLASH2_FP8=1`, `HEAD_FP8=1`, `HEAD_RERANK=1` `uint4` mapped host BF16 `lm_head` rerank, `WINDOW_GRAPH_PARITY=1`, `W6-Z01 slot_tilt`, `BF16` GDN projections, `F32` GDN recurrent state, `TF_FLASHNEXT_EXL3_QMMF=0`, `TF_FLASHNEXT_EXL3_DETERMINISTIC=1`.)*
- **`1× C1` Plain (`--no-drafts --parallel 1 --prompt-cache-gib 0`, `-pl 300`)**: **`135.74–135.99 tok/s`** (`135.59–135.99` full Worker/Verifier range; `C2 135.30–135.83`, `C3 135.45–135.82`, `S1 134.30–134.52`, `S2 134.07–134.44`, `DEC_GEO 134.96–135.31`, `C1_SHA=a89a6b31d0ba`).
- **`1× C1` `DFlash2` (`--parallel 1 --prompt-cache-gib 1`, `-pl 300`)**: **`290.45–291.87 tok/s`** (**`2.14–2.15×`** Plain; `C2 283.43–285.22`, `C3 278.41–279.71`, `S1 257.82–259.30`, `S2 221.40–222.34`, `DEC_GEO 265.06–266.38`, `PF16k 8,805.98–8,986.58`, `PF32k 8,685.83–8,845.58`).
- **Exactness, Quality & Long Context**: `EXACT_RESTARTS_MISMATCHES=0` (`Plain == DFlash2`, cold/warm, greedy + `T=0.7`), `Math 10/10`, `Code 5/5`, `Hard-20 18/20 (90.0%)`, `needle_255000 PASS` (`7,048.74–7,114.42 tok/s` PF, `117.96–123.45 tok/s` dec, `<= 22,728 MiB`), `eval-108` (`KLD 0.037504`, `STT 96.2963%`, `eta_0 = 0.002`) & `ALL-468` (`KLD 0.168913`, `STT 86.7521%`, McNemar `p=0.701108`, Router Top-8 Jaccard `0.770385`, GDN Rel-RMS `0.189274 / 0.190044`).
- **Static, Spills & Safety**: `888/888` 7-SM `nvcc` entries (`sm_80..sm_121a`) `0 B` stack/spills, `compute-sanitizer --tool memcheck` `0 errors`, `12+3` uncached Zig host suites (`46/46` `574/577` + `12/12` `92/92`), `pr_check.py` `0` errors, `env_names.py` `879/0`.

## Exact `<= 24,576 MiB` (`24.000 GiB`) Admission Envelope & Post-`PF32k` Caveat

| Mode & Context | Prompt Cache | Peak NVML VRAM | Status (`<= 24,576 MiB`) |
|---|---|---:|---|
| `C1 @ 262K` (`255K` Needle, `--parallel 1`) | `--prompt-cache-gib 1` | `22,728 MiB` (`22.195 GiB`) | **PASS** |
| `C3 @ 262K` (`3 × 262,124+20`, `--parallel 3`, `chunk<=1536`) | `--prompt-cache-gib 1` | `22,518–22,772 MiB` (`21.990–22.238 GiB`) | **PASS** |
| `C4 @ 256K` (`--parallel 4`, `chunk<=1024`) | `--prompt-cache-gib 0` | `23,684 MiB` (`23.129 GiB`) | **PASS** |
| `C4 @ 261.8K` post-`PF32k` (`--parallel 4`) | `--prompt-cache-gib 0` | `23,840–24,412 MiB` (`23.281–23.840 GiB`) | **PASS** |
| `C4 @ 262,072` warm-graph (`--parallel 4`) | `--prompt-cache-gib 0` | `24,196 MiB` (`23.629 GiB`) | **PASS** |
| `C4 @ 262,115+20` (`--only-decode`, no `PF16k/PF32k`) | `--prompt-cache-gib 0` | `24,530 MiB` (`23.955 GiB`) | **PASS** (`46 MiB` margin) |
| **Extreme `4 × 262,124+20` after `PF16k/PF32k` retention** | `--prompt-cache-gib 0` | **`24,660–24,664 MiB` (`24.082–24.086 GiB`)** | **Caveat (`+84–88 MiB`)** |

## Power Cap Guidance (`-pl 300` vs `-pl 285`)

- **`-pl 300` (Hardware Default)**: Permits brief sub-second VBIOS transients up to `~302.5–305.0 W` during heavy prefill (`1× C1 = 290.45–291.87 tok/s`).
- **`-pl 285` (Strict Zero-Overshoot `<= 300.00 W`)**: `286.37–289.86 W` max with **`0` samples > `300.00 W`**, delivering **`1× C1 = 282.65–290.64 tok/s`** (`C2 283.88–287.57`, `C3 278.73–281.52`, `PF32k 8,304.38–8,664.33 tok/s`).

## Patch Series (`0001..0007`)

1. `0001` (`79b81bd8c9`) — `MQ3B1`: port `EXL3-3090-v1` + `FP8G`/`MXFP8` head + unified `sm_120`/`sm_121` silicon laws + P0 `ExLlamaV3` parity & ReleaseFast fixes.
2. `0002` (`a62804ee95`) — `MQ3B1`/`fn-2`: 7-SM `0 B`-spill `flashnext_attn.cu` (`rope_sincosf`) + ReleaseFast `@max`/`@min` clamp fix.
3. `0003` (`4a8a4f36b5`) — `MQ3B2 Step 2`: mapped host rerank, FWHT-16 KV + 16k ring, opt-in `BFP15-64B`, default safety.
4. `0004` (`ce082b1bed`) — `MQ3B2`: `Opus W9-L01 mask=1` (`sealkv3` + `KV_FP8_MASK=1`), `W11-NEON-07` `in_proj_ba` BF16 split, `W6-Z01 slot_tilt`, `DFlash2` FP8, `uint4` rerank, `CREDITS.md`.
5. `0005` (`d14a194ced`) — `MQ3B2`: remediate Wave-1 `C4` 262k VRAM, 7-SM `0`-stack/`0`-spill kernels, Zig host tests, and `Dockerfile` `TARGET_SM` label.
6. `0006` (`366e5aa765`) — `MQ3B2`: scale `DFlash2` scratch by active `o.lanes` and clamp `EXL3` `chunk<=1024` for `lanes>=4`.
7. `0007` (`a33061edac`) — `MQ3B2`: allow dynamic stream growth in `cuda_streams.zig` when `Options.lanes` is present and `free_streams == 0`.

## Apply & Build

```bash
git checkout 7eb5b8891675382e039226dce914f67642433e85
git am /path/to/patches/quant/flashnext/000*.patch
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dsm=120,121 -Dnative-fp-decode=true fatbins native
```

See [`CREDITS.md`](CREDITS.md) for complete upstream attributions.
