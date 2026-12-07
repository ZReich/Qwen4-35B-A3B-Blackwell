# `patches/quant/` — `<= 24 GiB` EXL3 Quantization Patch Index

This directory indexes both EXL3 quantization engine integrations produced for `Qwen4-35B-A3B-EXL3-3090-v1` (`2.633 bpw`, `mcg`, `shared_gu_in=true`):

## 1. Current Production Series: `patches/quant/flashnext/` (`MQ3B1..MQ3B2`, `FlashNext + DFlash2`)

- **Base -> Head**: `7eb5b8891675382e039226dce914f67642433e85` (`qwen4-flashnext-m3`) -> `a33061edacf9bcf147d18635db04f3f7e60382e3` (`qwen4-flashnext-quant`)
- **Docker Image**: `tensorfold-qwen4:fn-quant-sm120` (`sha256:0e139e649919c1e26a3486fdbb6470a1d05bb3a81f57aa3cdc21c0890c442088`, `tf.sm="120,121"`)
- **Explicit Runtime Flags**: `TF_FLASHNEXT_KV_CACHE=sealkv3 TF_FLASHNEXT_KV_FP8_MASK=1`
- **Certified `1× C1` (`sm_120`, `<= 300.00 W`)**: **`290.45–291.87 tok/s`** (`DFlash2`, `2.14–2.15×`) vs **`135.74–135.99 tok/s`** (`Plain`), `PF16k/PF32k` **`8,806–8,987 / 8,686–8,846 tok/s`**, `EXACT_RESTARTS_MISMATCHES=0`, `Hard-20 18/20`, `needle_255000 PASS`, `C3_262K 22,518–22,772 MiB`, `C4_261.8K 23,840–24,412 MiB` (`<= 24,576 MiB`; see [`flashnext/README.md`](flashnext/README.md) for the extreme `4×262,124+20` post-`PF32k` `24,660–24,664 MiB` caveat).
- **Files**: [`flashnext/0001..0007-*.patch`](flashnext/), [`flashnext/README.md`](flashnext/README.md), [`flashnext/CREDITS.md`](flashnext/CREDITS.md).

## 2. Legacy Bring-Up Series: `patches/quant/0001..0010-*.patch` (`MQ2..MQ3A`, `families/qwen4/`)

- **Base -> Head**: `e1e2c1efb` (`qwen4-blackwell-m2`) -> `0fb885a80` (`MQ2`) -> `d628cebd2` (`MQ3A`)
- **Scope**: Legacy `zig/src/families/qwen4/` EXL3 `shared_gu_in` + `exl3_mxfp8.cu` parity fixes (`0001..0008` in `MQ2`, `0009..0010` in `MQ3A`, `1× C1 = 44.39 tok/s` Plain, `0/32` `exact_restarts.py` flips, `135K/262K` Needles `21.41–23.08 GiB`). Preserved untouched for reproducibility against `MQ2`/`MQ3A` receipts.
