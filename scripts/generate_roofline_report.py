#!/usr/bin/env python3
"""Generate Qwen4-35B-A3B-FP8 Speed-of-Light roofline tables in JSON and Markdown."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROOFLINE = ROOT / "scripts" / "roofline.py"
CONFIG = ROOT / "configs" / "qwen4_35b_a3b_fp8_config.json"
OUT_JSON = ROOT / "results" / "roofline_ceilings.json"
OUT_MD = ROOT / "results" / "roofline_ceilings.md"

SCENARIOS = [
    {
        "id": "official_fp8_bf16_weights",
        "label": "Official FP8 MoE + BF16 Dense (Weights Only)",
        "description": "Stock checkpoint format: 8.002 bpp routed MoE, BF16 (16 bpp) QSA/GDN/HC/shared/head.",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "16", "--dense-bpp", "16", "--head-bpp", "16", "--accept", "1.0"],
    },
    {
        "id": "official_fp8_bf16_state_128k",
        "label": "Official FP8 MoE + BF16 Dense + 128k Baseline State",
        "description": "Stock checkpoint plus 128k BF16 QSA KV (2048 indexer budget) & FP32 GDN recurrent state.",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "16", "--dense-bpp", "16", "--head-bpp", "16", "--accept", "1.0", "--kv-bpp", "16", "--gdn-state-bpp", "32", "--ctx", "131072"],
    },
    {
        "id": "exp054_arm_a_weights",
        "label": "EXP-054 Dense-FP8 Arm A (Weights Only)",
        "description": "Quantize 412 large dense projections (QSA/GDN/HC/shared) to 8 bpp FP8; keep lm_head + smalls in BF16.",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "16", "--accept", "1.0"],
    },
    {
        "id": "exp054_arm_a_compressed_state_128k",
        "label": "EXP-054 Dense-FP8 Arm A + 128k Compressed State",
        "description": "EXP-054 Arm A plus ANCHOR2 2.25 bpp QSA KV and INT8 (8 bpp) GDN state at 128k context.",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "16", "--accept", "1.0", "--kv-bpp", "2.25", "--gdn-state-bpp", "8", "--ctx", "131072"],
    },
    {
        "id": "exp054_arm_b_weights",
        "label": "EXP-054 Dense-FP8 Arm B (+FP8 LM Head, Weights Only)",
        "description": "EXP-054 Arm A plus 8 bpp FP8 lm_head (saves 0.509 GB read per decode step).",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "8", "--accept", "1.0"],
    },
    {
        "id": "exp054_nvfp4_gate_up",
        "label": "EXP-054 + NVFP4 gate_up Projection",
        "description": "EXP-054 Arm B dense+head in FP8 with routed MoE gate_up in NVFP4 (~5.167 bpp blended MoE).",
        "args": ["--moe-bpp", "5.167", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "8", "--accept", "1.0"],
    },
    {
        "id": "exl3_350bpw",
        "label": "Sub-FP8 EXL3 3.5 bpw MoE + FP8 Dense/Head",
        "description": "Sensitivity-aware EXL3 3.5 bpw routed MoE with 8 bpp QSA/GDN/HC/shared/head.",
        "args": ["--moe-bpp", "3.5", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "8", "--accept", "1.0"],
    },
    {
        "id": "exl3_250bpw",
        "label": "Sub-FP8 EXL3 2.5 bpw MoE + FP8 Dense/Head",
        "description": "Aggressive EXL3 2.5 bpw routed MoE with 8 bpp QSA/GDN/HC/shared/head.",
        "args": ["--moe-bpp", "2.5", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "8", "--accept", "1.0"],
    },
    {
        "id": "exp054_arm_b_draft_25",
        "label": "EXP-054 Arm B + Drafted Decode (accept=2.5)",
        "description": "EXP-054 Arm B with speculative drafting averaging 2.5 accepted tokens per round.",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "8", "--accept", "2.5"],
    },
    {
        "id": "exp054_arm_b_draft_32",
        "label": "EXP-054 Arm B + Drafted Decode (accept=3.2)",
        "description": "EXP-054 Arm B with speculative drafting averaging 3.2 accepted tokens per round.",
        "args": ["--moe-bpp", "8.002", "--attn-bpp", "8", "--dense-bpp", "8", "--head-bpp", "8", "--accept", "3.2"],
    },
]


def run_case(gpu: str, extra_args: list[str]) -> dict:
    cmd = [sys.executable, str(ROOFLINE), "--config", str(CONFIG), "--gpu", gpu, *extra_args, "--json"]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def main() -> int:
    results = []
    for sc in SCENARIOS:
        entry = {
            "id": sc["id"],
            "label": sc["label"],
            "description": sc["description"],
            "gpus": {},
        }
        for gpu in ("sm120-300w", "sm121"):
            entry["gpus"][gpu] = run_case(gpu, sc["args"])
        results.append(entry)

    payload = {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "config_path": "configs/qwen4_35b_a3b_fp8_config.json",
        "scenarios": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    sample = results[0]["gpus"]["sm120-300w"]
    bp = sample["breakdown_params"]
    lines = [
        "# Qwen4-35B-A3B-FP8 Blackwell Speed-of-Light Roofline Ceilings",
        "",
        "Generated directly from `scripts/roofline.py` against `configs/qwen4_35b_a3b_fp8_config.json`.",
        "",
        "## Plain-English Summary",
        "",
        "- **Why memory bandwidth governs single-stream decode:** Generating one token requires streaming every active weight used for that token out of GPU memory (GDDR7 on `sm_120`, LPDDR5X on `sm_121`). Smaller active byte counts per token translate directly into higher maximum tokens/second.",
        "- **Why dense BF16 dominates the official checkpoint:** Although `Qwen4-35B-A3B-FP8` stores routed MoE experts in 8-bit FP8 (`1.007 B` active params = `1.007 GB`), it keeps `2.317 B` active dense/head/control parameters (30 GDN layers, 10 QSA attention layers, 81 Hyper-Connection mixers, shared experts, and the 248k-vocab `lm_head`) in 16-bit BF16 (`4.634 GB`), totaling **`5.640 GB/tok`** (`3.323 B` compute-active parameters).",
        "- **Why `EXP-054` (Dense-FP8) unlocks huge decode headroom:** Converting the `1.745 B` large dense projections to 8-bit FP8 drops weight traffic to **`3.896 GB/tok`** (Arm A, `+44.8%` ceiling), and also quantizing `lm_head` drops it to **`3.387 GB/tok`** (Arm B, `+66.5%` ceiling).",
        "- **Why prefill stays fast even at 128k context:** Because `30/40` layers use constant-state GDN (`linear_attention`) and the `10/40` full-attention (QSA) layers cap attended tokens via `indexer_budget=2048`, prefill compute rises by only `~2.1%` between `16k` and `128k` context.",
        "",
        "## Compute-Active Parameter Census (`3,323,425,920` = `3.323 B`)",
        "",
        "| Component | Parameters | Share | Notes |",
        "|---|---:|---:|---|",
        f"| GDN Projections (30L) | {bp['gdn_proj']:,} | {100*bp['gdn_proj']/sample['compute_active_params']:.1f}% | `in_proj_qkv`, `in_proj_z`, `out_proj` |",
        f"| QSA Attention Projections (10L) | {bp['qsa_proj']:,} | {100*bp['qsa_proj']/sample['compute_active_params']:.1f}% | `q_proj` (`2x` sigmoid gate), `k_proj`, `v_proj`, `o_proj` |",
        f"| Hyper-Connections (80 blocks + 1 mixer) | {bp['hc_proj']:,} | {100*bp['hc_proj']/sample['compute_active_params']:.1f}% | Low-rank `256` mix projections (`W=8192`) |",
        f"| Shared Expert (40L) | {bp['shared_proj']:,} | {100*bp['shared_proj']/sample['compute_active_params']:.1f}% | Always-on BF16 dense expert (`I=512`) |",
        f"| Routed MoE Top-8 (40L) | {bp['moe_routed']:,} | {100*bp['moe_routed']/sample['compute_active_params']:.1f}% | 8 of 256 experts active per token (`F8_E4M3` + `F32` scale) |",
        f"| Protected Smalls + PLE GPU Dense | {bp['protected']:,} | {100*bp['protected']/sample['compute_active_params']:.1f}% | Routers, QSA indexer, norms, conv1d, `layers.1.ple` dense |",
        f"| LM Head (`vocab=248320`) | {bp['head']:,} | {100*bp['head']/sample['compute_active_params']:.1f}% | Output vocabulary projection |",
        f"| **Total Compute-Active** | **{sample['compute_active_params']:,}** | **100.0%** | Excludes lookup-only `embed_tokens` & host-RAM `ple.ngram_embedding` |",
        "",
        "## Hardware Speed-of-Light Matrix (`sm120-300w` vs `sm121`)",
        "",
        "| Scenario | Read / tok (GB) | `sm120-300w` 85% BW (tok/s) | `sm120-300w` Peak / Drafted (tok/s) | `sm121` 85% BW (tok/s) | `sm121` Peak / Drafted (tok/s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for sc in results:
        s120 = sc["gpus"]["sm120-300w"]
        s121 = sc["gpus"]["sm121"]
        gb = s120["active_bytes_total"] / 1e9
        if s120["accept_per_round"] > 1.0:
            c120 = f"{s120['decode_peak_tok_s']:.1f} / **{s120['decode_drafted_est_tok_s']:.1f}**"
            c121 = f"{s121['decode_peak_tok_s']:.1f} / **{s121['decode_drafted_est_tok_s']:.1f}**"
        else:
            c120 = f"{s120['decode_peak_tok_s']:.1f} peak"
            c121 = f"{s121['decode_peak_tok_s']:.1f} peak"
        lines.append(
            f"| {sc['label']} | {gb:.3f} | **{s120['decode_eff_tok_s']:.1f}** | {c120} | **{s121['decode_eff_tok_s']:.1f}** | {c121} |"
        )

    s120_pf = sample
    s121_pf = results[0]["gpus"]["sm121"]
    lines.extend([
        "",
        "## Prefill Compute Roofline Ceilings",
        "",
        "| Platform | Mixed Tensor Core Envelope | 16k Context Ceiling (tok/s) | 128k Context Ceiling (tok/s) |",
        "|---|---:|---:|---:|",
        f"| RTX PRO 6000 Blackwell Max-Q (`sm120-300w`) | {s120_pf['tflops_mixed_eff']:.0f} TFLOPS | ~{s120_pf['prefill_16k_tok_s']:,.0f} | ~{s120_pf['prefill_128k_tok_s']:,.0f} |",
        f"| DGX Spark GB10 (`sm121`) | {s121_pf['tflops_mixed_eff']:.0f} TFLOPS | ~{s121_pf['prefill_16k_tok_s']:,.0f} | ~{s121_pf['prefill_128k_tok_s']:,.0f} |",
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
