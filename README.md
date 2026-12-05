# Qwen4-35B-A3B-Blackwell

Single-GPU (`TP=1`) TensorFold build, profile-first Speed Climb, and unified dual-platform optimization of **`Qwen/Qwen4-35B-A3B-FP8`** across:

- **Discrete Blackwell (`sm_120`)**: NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GiB GDDR7, `1,792 GB/s` peak / `1,523 GB/s` sustained, strictly capped at `<= 300.00 W`).
- **Unified Blackwell (`sm_121`)**: NVIDIA DGX Spark GB10 (128 GiB unified LPDDR5X, `273 GB/s` peak / `235 GB/s` sustained).

## Plain-English Overview

`Qwen4-35B-A3B-FP8` is a **Mixture-of-Experts (MoE) hybrid linear/full-attention** language model. Out of roughly `35 B` backbone parameters (plus a `20.5 B` host-mapped n-gram lookup table), only **`3.323 B` parameters (`3,323,425,920`)** actively compute per generated token:

- **30 Gated DeltaNet (`linear_attention` / GDN) layers**: Fast constant-state recurrent attention (`3` out of every `4` layers).
- **10 Qwen Sparse Attention (`full_attention` / QSA) layers** (`i % 4 == 3`): Full GQA attention (`16` query heads, `2` KV heads, `head_dim=256`, sigmoid output gate) paired with a sparse token indexer (`indexer_budget=2048`), which keeps long-context prefill fast even at `128k+` tokens.
- **80 Hyper-Connection (HC) residual mixers + 1 final mixer**: Low-rank (`256`) multi-stream (`hc_count=4`, width `8192`) residual routing blocks.
- **256 Routed Experts (`top-8`, `I=512`) + 1 Always-On Shared Expert (`I=512`)**: Routed experts are stored in blockwise `128x128` FP8 (`F8_E4M3` weights with `F32` `weight_scale_inv`), while dense GDN, QSA, HC, shared-expert, and `lm_head` weights ship in BF16.
- **Per-Layer Embeddings (PLE)**: `layers.1.ple` GPU-active projections plus a 128-shard FP8 n-gram embedding table suited for host-RAM lookup.

## Roofline Speed-of-Light Summary

Calculated by [`scripts/roofline.py`](scripts/roofline.py) from [`configs/qwen4_35b_a3b_fp8_config.json`](configs/qwen4_35b_a3b_fp8_config.json) (see [`results/roofline_ceilings.md`](results/roofline_ceilings.md) for all 10 scenarios):

| Configuration | Read / tok | `sm120-300w` 85% BW | `sm121` 85% BW | Why It Matters |
|---|---:|---:|---:|---|
| Official FP8 MoE + BF16 Dense | `5.640 GB` | `270.0 tok/s` | `41.7 tok/s` | `4.634 GB` of BF16 dense/head weights bottleneck decode |
| `EXP-054` Dense-FP8 Arm A (Dense -> FP8) | `3.896 GB` | `390.9 tok/s` | `60.3 tok/s` | Quantizing 412 dense projections lifts decode ceiling `+44.8%` |
| `EXP-054` Dense-FP8 Arm B (`+lm_head` FP8) | `3.387 GB` | `449.6 tok/s` | `69.4 tok/s` | Quantizing `lm_head` lifts decode ceiling `+66.5%` |
| `EXP-054` Arm B + Drafted (`accept=3.2`) | `3.387 GB` | `791.4 tok/s` est | `122.1 tok/s` est | Speculative copy/drafting multiplies effective tokens/round |
| Prefill Compute (`16k` / `128k`) | — | `~52.2k` / `~51.1k` | `~17.4k` / `~17.0k` | GDN + `indexer_budget=2048` keeps 128k FLOPs flat |

## Repository Layout

- `configs/` — Sanitized model `config.json` and unified `sm_120`/`sm_121` serving configs.
- `patches/` — Pure-LF `git format-patch` series against `ashhart/TensorFold` `main`.
- `scripts/` — `roofline.py`, `generate_roofline_report.py`, `privacy_check.py`, and benchmark/build helpers.
- `results/` — Checkpoint verification stats, roofline ceiling tables, `A-B-B-A` receipts, and `TF_KPROF` profiles.
- `writeups/` — Plain-English engineering reports and dual-platform optimization notes.
- `tests/` — Reproducible unit and E2E verification tests (`python -m unittest discover -s tests -v`).

## Quick Verification

```bash
python scripts/roofline.py --config configs/qwen4_35b_a3b_fp8_config.json --gpu sm120-300w --moe-bpp 8.002 --attn-bpp 16 --dense-bpp 16 --head-bpp 16 --accept 1.0
python -m unittest discover -s tests -v
python scripts/privacy_check.py
```

See [`CREDITS.md`](CREDITS.md) for open-source attributions and [`LICENSE`](LICENSE) (Apache-2.0).
