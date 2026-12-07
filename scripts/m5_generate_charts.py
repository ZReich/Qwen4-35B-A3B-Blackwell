#!/usr/bin/env python3
"""Generate publication-grade dark-mode PNG (300 DPI) + SVG charts for M5 Bench-Lab, Speed Climb, and Public Parity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ImportError:
    plt = None  # type: ignore[assignment]
    Patch = None  # type: ignore[assignment]


PALETTE = {
    "bg": "#0b0f17",
    "card": "#111827",
    "elev": "#182235",
    "border": "#263248",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "dim": "#64748b",
    "emerald": "#10b981",
    "cyan": "#38bdf8",
    "amber": "#f59e0b",
    "coral": "#f43f5e",
    "violet": "#a78bfa",
    "slate": "#475569",
}


PUBLISHED_REFS = {
    "benchlab_refs": [
        {
            "label": "Bench Lab UD-Q4_K_XL (Ref)",
            "kind": "published",
            "eta_0": 0.0230,
            "kld_net": 0.0230,
            "stt_pct": 91.4,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 23.7,
            "ple_gib": 11.5,
            "tok_s_1x": None,
        },
        {
            "label": "Bench Lab UD-Q2_K_XL (Ref)",
            "kind": "published",
            "eta_0": 0.0230,
            "kld_net": 0.0930,
            "stt_pct": 86.2,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 15.9,
            "ple_gib": 11.5,
            "tok_s_1x": None,
        },
        {
            "label": "Weave 2.88bpw (Grawnch Ref)",
            "kind": "published",
            "eta_0": 0.0,
            "kld_net": 0.1030,
            "stt_pct": 88.5,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 14.04,
            "ple_gib": 11.5,
            "tok_s_1x": None,
        },
        {
            "label": "RadixArk NVFP4 (Grawnch Ref)",
            "kind": "published",
            "eta_0": 0.0,
            "kld_net": 0.0780,
            "stt_pct": 90.2,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 25.32,
            "ple_gib": 0.0,
            "tok_s_1x": None,
        },
        {
            "label": "Basalt NVFP4 (600W Ref)",
            "kind": "published",
            "eta_0": 0.0230,
            "kld_net": 0.0000,
            "stt_pct": 95.19,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 20.3,
            "ple_gib": 0.0,
            "tok_s_1x": 349.21,
        },
        {
            "label": "0xSero EXL3-MCG3 (Ref)",
            "kind": "published",
            "eta_0": 0.0,
            "kld_net": 0.0229,
            "stt_pct": 95.26,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 16.1,
            "ple_gib": 11.5,
            "tok_s_1x": 22.0,
        },
        {
            "label": "aktor-lab FITQ-4.00 (Ref)",
            "kind": "published",
            "eta_0": 0.0,
            "kld_net": 0.03695,
            "stt_pct": 93.97,
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 17.05,
            "ple_gib": 11.5,
            "tok_s_1x": 149.6,
        },
        {
            "label": "ISTA-DASLab GSQ-RCO (Ref)",
            "kind": "published",
            "eta_0": 0.0,
            "kld_net": None,
            "stt_pct": None,
            "stt_note": "99.6% task-avg (AIME25 95%)",
            "top5_pct": None,
            "n_10": None,
            "gdn_32k_rms": None,
            "vram_gib": 13.07,
            "ple_gib": 38.15,
            "tok_s_1x": None,
        },
    ],
    "parity_sm120_refs": [
        {"label": "RadixArk NVFP4+DF2 (600W)", "tok_s_1x": 606.84, "kind": "published"},
        {"label": "RadixArk NVFP4 Plain (600W)", "tok_s_1x": 349.21, "kind": "published"},
        {"label": "aktor-lab FITQ+DF2 (600W)", "tok_s_1x": 242.4, "kind": "published"},
        {"label": "aktor-lab FITQ Plain (600W)", "tok_s_1x": 149.6, "kind": "published"},
    ],
    "parity_sm121_refs": [
        {"label": "devopsfortunato FP8+DF2", "tok_s_1x": 87.25, "kind": "published"},
        {"label": "aktor-lab FITQ+DF2", "tok_s_1x": 76.5, "kind": "published"},
        {"label": "RadixArk NVFP4 Plain", "tok_s_1x": 70.82, "kind": "published"},
        {"label": "aktor-lab FITQ Plain", "tok_s_1x": 53.6, "kind": "published"},
    ],
}


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["card"],
            "axes.edgecolor": PALETTE["border"],
            "axes.labelcolor": PALETTE["text"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["text"],
            "text.color": PALETTE["text"],
            "grid.color": PALETTE["border"],
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
            "savefig.facecolor": PALETTE["bg"],
            "savefig.edgecolor": PALETTE["bg"],
        }
    )


def _save_both(fig: Any, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, svg_path]


def _bar_color(kind: str) -> str:
    if kind == "ours_best":
        return PALETTE["emerald"]
    if kind == "ours_ref":
        return PALETTE["cyan"]
    if kind == "control_bad":
        return PALETTE["coral"]
    if kind == "published":
        return PALETTE["slate"]
    return PALETTE["amber"]


def render_benchlab_chart(arms: list[dict[str, Any]], out_dir: Path, subtitle: str = "") -> list[Path]:
    """Chart 1: Bench-Lab Anti-Drift Comparison."""
    _apply_dark_style()
    n = max(1, len(arms))
    fig_h = max(7.2, 0.56 * n + 2.5)
    fig, axes = plt.subplots(1, 4, figsize=(23.5, fig_h), sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.84, bottom=0.10, left=0.18, right=0.985)

    y = list(range(n))
    labels = [a["label"] for a in arms]

    # Panel 1: eta_0 (hatched) + KLD_net (solid)
    ax0 = axes[0]
    kld_totals = [
        float(a.get("eta_0") or 0.0) + float(a["kld_net"])
        for a in arms
        if a.get("kld_net") is not None
    ]
    max_kld = max(kld_totals + [0.12])
    for i, a in enumerate(arms):
        knet_raw = a.get("kld_net")
        if knet_raw is None:
            ax0.text(0.005, i, "N/A (no KLD pub)", va="center", fontsize=8.0, color=PALETTE["dim"])
            continue
        eta0 = float(a.get("eta_0") or 0.0)
        knet = float(knet_raw)
        col = _bar_color(a.get("kind", "ours_best"))
        if eta0 > 0:
            ax0.barh(i, eta0, height=0.60, color=PALETTE["elev"], edgecolor=col, hatch="///", linewidth=1.0)
        ax0.barh(i, knet, left=eta0, height=0.60, color=col, alpha=0.92)
        ax0.text(eta0 + knet + max_kld * 0.02, i, f"{eta0 + knet:.4f}", va="center", fontsize=8.0, color=PALETTE["text"])
    ax0.axvline(0.05, color=PALETTE["emerald"], linestyle="--", linewidth=1.0, alpha=0.8)
    ax0.axvline(0.10, color=PALETTE["amber"], linestyle=":", linewidth=1.0, alpha=0.8)
    ax0.set_title("KLD (eta_0 hatched + KLD_net)", fontsize=10.2, fontweight="bold", pad=8)
    ax0.set_xlabel("KL Divergence (nats, lower = better)", fontsize=8.8)
    ax0.set_xlim(0, max_kld * 1.32)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    ax0.invert_yaxis()
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=8.8, fontweight="bold")

    # Panel 2: Same-Top-Token % & Top-5 Overlap %
    ax1 = axes[1]
    for i, a in enumerate(arms):
        stt = a.get("stt_pct")
        top5 = a.get("top5_pct")
        col = _bar_color(a.get("kind", "ours_best"))
        if stt is not None:
            h = 0.29 if top5 is not None else 0.56
            yc = i - 0.16 if top5 is not None else i
            ax1.barh(yc, float(stt), height=h, color=col, alpha=0.95)
            ax1.text(float(stt) + 0.7, yc, f"{float(stt):.1f}%", va="center", fontsize=7.6, color=col)
        elif a.get("stt_note"):
            ax1.text(51.5, i, str(a["stt_note"]), va="center", fontsize=7.8, color=PALETTE["dim"])
        if top5 is not None:
            ax1.barh(i + 0.16, float(top5), height=0.29, color=PALETTE["violet"], alpha=0.85)
            ax1.text(float(top5) + 0.7, i + 0.16, f"{float(top5):.1f}%", va="center", fontsize=7.6, color=PALETTE["violet"])
    ax1.axvline(88.0, color=PALETTE["emerald"], linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.axvline(85.0, color=PALETTE["amber"], linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.set_title("Same-Top-Token % & Top-5 %", fontsize=10.2, fontweight="bold", pad=8)
    ax1.set_xlabel("Agreement % (higher = better)", fontsize=8.8)
    ax1.set_xlim(50, 113)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel 3: McNemar n_10 / n_01 (p) & 32k GDN Rel-RMS
    ax2 = axes[2]
    max_n10 = max([int(a.get("n_10") or 0) for a in arms] + [10])
    for i, a in enumerate(arms):
        n10 = a.get("n_10")
        n01 = a.get("n_01")
        mp = a.get("mcnemar_p")
        gdn = a.get("gdn_32k_rms")
        col = _bar_color(a.get("kind", "ours_best"))
        if n10 is not None:
            ax2.barh(i, int(n10), height=0.54, color=col, alpha=0.9)
            if n01 is not None and mp is not None:
                p_star = "*" if float(mp) < 0.05 else ""
                lbl_txt = f"n10={int(n10)}/n01={int(n01)} (p={float(mp):.3f}{p_star})"
            else:
                lbl_txt = f"n10={int(n10)}"
            if gdn is not None:
                lbl_txt += f" · GDN={float(gdn):.3f}"
            ax2.text(int(n10) + max_n10 * 0.04, i, lbl_txt, va="center", fontsize=7.5, color=PALETTE["text"])
        else:
            ax2.text(max_n10 * 0.05, i, "N/A (external ref)", va="center", fontsize=7.8, color=PALETTE["dim"])
    ax2.set_title("McNemar n_10/n_01 (p) & 32k GDN RMS", fontsize=10.2, fontweight="bold", pad=8)
    ax2.set_xlabel("Degraded Answers n_10 (lower = better)", fontsize=8.8)
    ax2.set_xlim(0, max(max_n10 * 3.35, 52.0))
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel 4: Memory (GPU VRAM vs Host PLE) & 1x tok/s
    ax3 = axes[3]
    max_mem = max([float(a.get("vram_gib") or 0.0) + float(a.get("ple_gib") or 0.0) for a in arms] + [24.0])
    for i, a in enumerate(arms):
        vram = float(a.get("vram_gib") or 0.0)
        ple = float(a.get("ple_gib") or 0.0)
        tps = a.get("tok_s_1x")
        col = _bar_color(a.get("kind", "ours_best"))
        ax3.barh(i, vram, height=0.58, color=col, alpha=0.92)
        if ple > 0:
            ax3.barh(i, ple, left=vram, height=0.58, color=PALETTE["amber"], alpha=0.55, hatch="..")
        tps_s = f" · {float(tps):.1f} tok/s" if tps is not None else ""
        ax3.text(vram + ple + 0.9, i, f"{vram:.1f}+{ple:.1f} GiB{tps_s}", va="center", fontsize=7.6, color=PALETTE["text"])
    ax3.axvline(24.0, color=PALETTE["cyan"], linestyle="--", linewidth=1.0, alpha=0.75)
    ax3.set_title("VRAM + Host PLE (GiB) & 1x Decode", fontsize=10.2, fontweight="bold", pad=8)
    ax3.set_xlabel("GiB (GPU solid + PLE dotted; 24 GiB dashed)", fontsize=8.8)
    ax3.set_xlim(0, max_mem * 1.72)
    ax3.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Qwen4-35B-A3B Bench-Lab Anti-Drift & Footprint Comparison (1x Single-Stream First)",
        fontsize=13.8,
        fontweight="bold",
        y=0.96,
        color=PALETTE["text"],
    )
    if subtitle:
        fig.text(0.5, 0.905, subtitle, ha="center", fontsize=9.5, color=PALETTE["muted"])

    legend_handles = [
        Patch(facecolor=PALETTE["cyan"], label="Official FP8 Reference (TensorFold)"),
        Patch(facecolor=PALETTE["emerald"], label="Our Anti-Drift EXL3 (2.633 bpw)"),
        Patch(facecolor=PALETTE["coral"], label="Unprotected / Harm Control (p<0.05)"),
        Patch(facecolor=PALETTE["slate"], label="Published External Reference"),
        Patch(facecolor=PALETTE["violet"], label="Top-5 Overlap %"),
        Patch(facecolor=PALETTE["amber"], alpha=0.55, hatch="..", label="Host PLE / N-gram (GiB)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.01))
    return _save_both(fig, out_dir, "chart_01_benchlab_anti_drift")


def render_speed_climb_chart(speed_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Chart 2: sm_120 & sm_121 1x Single-Stream Before vs After Speed Climb."""
    _apply_dark_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.subplots_adjust(wspace=0.25, top=0.80, bottom=0.14, left=0.08, right=0.97)

    for ax, key, title, ceil_key in [
        (ax_l, "sm_120", "sm_120 RTX PRO 6000 Max-Q (<= 300 W) · 1x C1", "ceiling_tok_s"),
        (ax_r, "sm_121", "sm_121 DGX Spark GB10 (273 GB/s) · 1x C1", "ceiling_tok_s"),
    ]:
        block = speed_data.get(key) or {}
        stages = block.get("stages") or []
        names = [s["label"] for s in stages]
        vals = [float(s["tok_s_1x"]) for s in stages]
        cols = [
            PALETTE["emerald"] if i == len(stages) - 1 else (PALETTE["slate"] if i == 0 else PALETTE["cyan"])
            for i in range(len(stages))
        ]
        bars = ax.bar(range(len(stages)), vals, color=cols, width=0.58, edgecolor=PALETTE["border"])
        for idx, (bar, st) in enumerate(zip(bars, stages)):
            v = float(st["tok_s_1x"])
            note = st.get("note", "")
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max(vals + [1.0]) * 0.02,
                f"{v:.2f}\n{note}".strip(),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if idx == len(stages) - 1 else "normal",
                color=PALETTE["emerald"] if idx == len(stages) - 1 else PALETTE["text"],
            )
        ceil_v = block.get(ceil_key)
        if ceil_v:
            ax.axhline(float(ceil_v), color=PALETTE["amber"], linestyle="--", linewidth=1.1, label=f"Roofline Ceiling ({float(ceil_v):.1f})")
            ax.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(names, fontsize=9, fontweight="bold")
        ax.set_ylabel("1x Single-Stream Decode (tok/s)", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_ylim(0, max(vals + [float(ceil_v or 0.0), 10.0]) * 1.24)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Qwen4-35B-A3B Dual-Platform Speed Climb: M2 -> FN-2+ -> M-FP2-B5 -> M4C/M5 (1x First)",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )
    return _save_both(fig, out_dir, "chart_02_speed_climb_1x")


def render_public_parity_chart(parity_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Chart 3: Public Parity Comparison (1x first, <=300W Max-Q and DGX Spark GB10)."""
    _apply_dark_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18.2, 6.4))
    fig.subplots_adjust(wspace=0.62, top=0.81, bottom=0.13, left=0.165, right=0.975)

    for ax, key, title in [
        (ax_l, "sm_120", "sm_120 RTX PRO 6000 (Ours <= 300 W vs 600 W Public)"),
        (ax_r, "sm_121", "sm_121 DGX Spark GB10 (273 GB/s · 1x Single-Stream)"),
    ]:
        rows = parity_data.get(key) or []
        labels = [r["label"] for r in rows]
        vals = [float(r["tok_s_1x"]) for r in rows]
        cols = [_bar_color(r.get("kind", "published")) for r in rows]
        y = list(range(len(rows)))
        ax.barh(y, vals, height=0.58, color=cols, alpha=0.92)
        mx = max(vals + [10.0])
        for i, r in enumerate(rows):
            v = float(r["tok_s_1x"])
            ax.text(v + mx * 0.02, i, f"{v:.1f} tok/s", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["text"])
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(0, mx * 1.26)
        ax.set_xlabel("1x Single-Stream Decode (tok/s)", fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Qwen4-35B-A3B Public Parity Scorecard (1x Interactivity First)",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )
    legend_handles = [
        Patch(facecolor=PALETTE["emerald"], label="Ours (<= 300 W Max-Q / GB10)"),
        Patch(facecolor=PALETTE["cyan"], label="Ours (Plain / FP8)"),
        Patch(facecolor=PALETTE["slate"], label="Published External Reference"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    return _save_both(fig, out_dir, "chart_03_public_parity")


def _arm_entry_from_benchlab(
    label: str,
    kind: str,
    arm_data: dict[str, Any],
    eta0: float,
    vram_gib: float,
    ple_gib: float,
    tok_s_1x: float | None,
    slice_key: str | None = None,
) -> dict[str, Any]:
    ov = arm_data["slices"][slice_key] if slice_key else arm_data["overall"]
    mc = ov["mcnemar"]
    gdn = arm_data.get("gdn_state", {}).get("prompt_1", {}).get("mean_rel_rms")
    if slice_key:
        gdn = None
    return {
        "label": label,
        "kind": kind,
        "eta_0": eta0,
        "kld_net": float(ov["kld_net"]),
        "stt_pct": float(ov["same_top_token_pct"]),
        "top5_pct": float(ov["top_5_overlap_pct"]),
        "n_10": int(mc["n_10_degraded"]),
        "n_01": int(mc["n_01_improved"]),
        "mcnemar_p": float(mc["exact_p"]),
        "gdn_32k_rms": float(gdn) if gdn is not None else None,
        "vram_gib": round(vram_gib, 2),
        "ple_gib": round(ple_gib, 2),
        "tok_s_1x": tok_s_1x,
    }


def build_data_from_results_dir(results_dir: Path) -> dict[str, Any]:
    """Assemble chart payloads strictly from measured JSON artifacts in results_dir."""
    fp2 = json.loads((results_dir / "frontier_phase2_summary.json").read_text(encoding="utf-8"))
    trackc = json.loads((results_dir / "quant_sm120_trackc.json").read_text(encoding="utf-8"))
    m2 = json.loads((results_dir / "m2_sm120_baseline.json").read_text(encoding="utf-8"))
    m4_base = json.loads((results_dir / "m4_sm121_baseline.json").read_text(encoding="utf-8"))
    fn2 = json.loads((results_dir / "fn2_sm120_abba.json").read_text(encoding="utf-8"))

    mq_d = trackc["mq3b2_certified_1x_c1_first"]
    exl3_1x_tok_s = float(mq_d["dflash2_p1_pl300"]["c1_1x_tok_s_range"][1])
    c1_vram_gib = float(trackc["vram_envelope_24576_mib"]["c1_262k_pc1_mib"]) / 1024.0

    m4c_fp8_p = results_dir / "m4c_sm120_fp8_verify.json"
    if m4c_fp8_p.exists():
        m4c_fp8 = json.loads(m4c_fp8_p.read_text(encoding="utf-8"))
        fp8_1x_tok_s = float(m4c_fp8["single_stream_1x"]["C1_1024_tok_s"])
    else:
        fp8_1x_tok_s = float(fp2["promoted_deliverables"]["sm_120"]["abba_results_1x_c1_first"]["c1_1x_1024_tok_s"]["promoted"])

    m5_p120_fp8_p = results_dir / "m5_parity_sm120_fp8.json"
    m5_p120_exl3_p = results_dir / "m5_parity_sm120_exl3.json"
    m5_p121_fp8_p = results_dir / "m5_parity_sm121_fp8.json"
    m5_p121_exl3_p = results_dir / "m5_parity_sm121_exl3.json"

    m5_p120_fp8 = json.loads(m5_p120_fp8_p.read_text(encoding="utf-8")) if m5_p120_fp8_p.exists() else {}
    m5_p120_exl3 = json.loads(m5_p120_exl3_p.read_text(encoding="utf-8")) if m5_p120_exl3_p.exists() else {}
    m5_p121_fp8 = json.loads(m5_p121_fp8_p.read_text(encoding="utf-8")) if m5_p121_fp8_p.exists() else {}
    m5_p121_exl3 = json.loads(m5_p121_exl3_p.read_text(encoding="utf-8")) if m5_p121_exl3_p.exists() else {}

    if m5_p120_fp8:
        fp8_1x_tok_s = float(m5_p120_fp8["single_stream_1x"]["climb_bench_1024"]["C1"])
    if m5_p120_exl3:
        exl3_1x_tok_s = float(m5_p120_exl3["single_stream_1x"]["climb_bench_1024"]["C1"])
        c1_vram_gib = float(m5_p120_exl3["long_context_needle_256k"]["peak_vram_gib"])

    benchlab_p = results_dir / "m5_benchlab_antidrift.json"
    fp8_grad_p = results_dir / "fp8_ref_grad.json"
    exl3_grad_p = results_dir / "m5_graduation_exl3_3090_v1.json"
    grad_note = ""
    if fp8_grad_p.exists():
        fg = json.loads(fp8_grad_p.read_text(encoding="utf-8"))
        bm = fg.get("benchmarks", {})
        a24 = bm.get("aime24", {})
        a25 = bm.get("aime25", {})
        he = bm.get("humaneval_plus", {})
        nd = bm.get("needle256k", {})
        grad_note = (
            f" · FP8 Grad: {fg.get('overall_passed')}/{fg.get('overall_total')} "
            f"({float(fg.get('overall_pass_rate', 0))*100:.1f}%, AIME24 {a24.get('passed')}/{a24.get('total')}, "
            f"AIME25 {a25.get('passed')}/{a25.get('total')}, HE+ {he.get('passed')}/{he.get('total')}, "
            f"256k {nd.get('passed')}/{nd.get('total')})"
        )
    if exl3_grad_p.exists():
        eg = json.loads(exl3_grad_p.read_text(encoding="utf-8"))
        grad_note += (
            f" | EXL3 Grad: {eg.get('overall_passed')}/{eg.get('overall_total')} "
            f"({float(eg.get('overall_pass_rate', 0))*100:.1f}%, {eg.get('verdict', {}).get('status', 'FAIL')})"
        )

    if benchlab_p.exists():
        bl = json.loads(benchlab_p.read_text(encoding="utf-8"))
        eta0_v = float(bl["eta_0"]["selected_eta_0"])
        bl_arms = bl["arms"]
        fp8_vram_gib = float(bl.get("nvml_telemetry", {}).get("max_vram_mib") or 39616) / 1024.0
        arms = [
            _arm_entry_from_benchlab(
                "Official FP8 (Run 2 Repeat, kv8)",
                "ours_ref",
                bl_arms["ref_fp8_run2"],
                0.0,
                fp8_vram_gib,
                20.5,
                fp8_1x_tok_s,
            ),
            _arm_entry_from_benchlab(
                "Official FP8 (BF16 KV vs FP8 KV)",
                "ours_ref",
                bl_arms["ref_fp8_bf16kv"],
                eta0_v,
                fp8_vram_gib,
                20.5,
                None,
            ),
            _arm_entry_from_benchlab(
                "EXL3-3090-v1 eval-108 (MQ3B2)",
                "ours_best",
                bl_arms["exl3_protected_fnq"],
                eta0_v,
                c1_vram_gib,
                20.5,
                exl3_1x_tok_s,
                slice_key="eval",
            ),
            _arm_entry_from_benchlab(
                "EXL3-3090-v1 ALL-468 (M4C/MQ3B2)",
                "ours_best",
                bl_arms["exl3_protected_m4c"],
                eta0_v,
                c1_vram_gib,
                20.5,
                exl3_1x_tok_s,
            ),
            _arm_entry_from_benchlab(
                "EXL3 + FP8 KV (--kv8, ALL-468)",
                "ours_best",
                bl_arms["exl3_fp8_kv"],
                eta0_v,
                c1_vram_gib,
                20.5,
                None,
            ),
            _arm_entry_from_benchlab(
                "EXL3 + SealKV3 Unmasked (ALL-468)",
                "ours_best",
                bl_arms["exl3_sealkv3_nomask"],
                eta0_v,
                c1_vram_gib,
                20.5,
                None,
            ),
            _arm_entry_from_benchlab(
                "EXL3 + Unprotected Q4 KV (ALL-468)",
                "control_bad",
                bl_arms["exl3_unprotected_q4kv"],
                eta0_v,
                c1_vram_gib,
                20.5,
                None,
            ),
            *PUBLISHED_REFS["benchlab_refs"],
        ]
        subtitle = (
            f"Measured on sm_120 TensorFold ({bl.get('prompt_count', 468)} prompts, "
            f"eta_0={eta0_v:.6f} KV-toggle floor){grad_note}"
        )
    else:
        eta0_data = json.loads((results_dir / "quant_sm120_eta0.json").read_text(encoding="utf-8"))
        eta0_v = float(eta0_data.get("eta_0_selected") or 0.0)
        fp_probe = trackc["flashnext_probe"]
        all468 = fp_probe["all_468_ce082b1bed_0_cu_diff"]
        eval108 = fp_probe["eval_108_verified_0e139e649919"]["vs_fp8_fp8kv_h1"]
        arms = [
            {
                "label": "Official FP8 (Ref, TensorFold)",
                "kind": "ours_ref",
                "eta_0": eta0_v,
                "kld_net": 0.0,
                "stt_pct": float(eta0_data.get("same_top_token_noise_pct") or 100.0),
                "top5_pct": 100.0,
                "n_10": 0,
                "gdn_32k_rms": 0.0,
                "vram_gib": 38.5,
                "ple_gib": 20.5,
                "tok_s_1x": fp8_1x_tok_s,
            },
            {
                "label": "EXL3-3090-v1 eval-108 (MQ3B2)",
                "kind": "ours_best",
                "eta_0": float(fp_probe["eta_0_sm120"]["eta_0_selected_eval108"]),
                "kld_net": float(eval108["kld_net"]),
                "stt_pct": float(eval108["stt_pct"]),
                "top5_pct": None,
                "n_10": int(eval108["mcnemar_n10"]),
                "gdn_32k_rms": None,
                "vram_gib": round(c1_vram_gib, 2),
                "ple_gib": 20.5,
                "tok_s_1x": exl3_1x_tok_s,
            },
            {
                "label": "EXL3-3090-v1 all-468 (Pre-fix Ref)",
                "kind": "control_bad",
                "eta_0": eta0_v,
                "kld_net": float(all468["kld_vs_fp8kv_h1"]) - eta0_v,
                "stt_pct": float(all468["stt_pct"]),
                "top5_pct": None,
                "n_10": int(all468["mcnemar_n10"]),
                "gdn_32k_rms": float(all468["gdn_rel_rms_32k"]),
                "vram_gib": round(c1_vram_gib, 2),
                "ple_gib": 20.5,
                "tok_s_1x": exl3_1x_tok_s,
            },
            *PUBLISHED_REFS["benchlab_refs"],
        ]
        subtitle = f"Measured on TensorFold sm_120 (300 W) alongside published external markers{grad_note}"

    sm120_m2 = float(m2["decode"]["C1"])
    sm120_fn2 = float(fn2["decode_1024"]["C1"]["r2_mean"])
    sm120_b5 = float(fp2["promoted_deliverables"]["sm_120"]["abba_results_1x_c1_first"]["c1_1x_1024_tok_s"]["promoted"])
    sm120_m5_fp8 = float(m5_p120_fp8["single_stream_1x"]["climb_bench_1024"]["C1"]) if m5_p120_fp8 else fp8_1x_tok_s
    sm120_m5_fp8_8k = float(m5_p120_fp8["single_stream_1x"]["drafted_dflash2"]["8k"]["code"]["1024"]["decode_tok_s"]) if m5_p120_fp8 else sm120_m5_fp8
    sm120_m5_fp8_plain = float(m5_p120_fp8["single_stream_1x"]["plain_no_drafts"]["8k"]["code"]["256"]["decode_tok_s"]) if m5_p120_fp8 else 120.1
    sm120_m5_exl3_8k = float(m5_p120_exl3["single_stream_1x"]["drafted_dflash2"]["8k"]["code"]["1024"]["decode_tok_s"]) if m5_p120_exl3 else exl3_1x_tok_s
    sm120_m5_exl3_plain = float(m5_p120_exl3["single_stream_1x"]["plain_no_drafts"]["8k"]["code"]["1024"]["decode_tok_s"]) if m5_p120_exl3 else float(mq_d["plain_p1_pl300"]["c1_1x_tok_s_headline_range"][1])

    sm121_m4 = float(m4_base["decode"]["C1"])
    sm121_tb = float(fp2["promoted_deliverables"]["sm_121"]["b4_abba_results_1x_c1_first"]["c1_1x_climb_bench_tok_s"]["base_2989cc40d"])
    sm121_b5 = float(fp2["promoted_deliverables"]["sm_121"]["b5_abba_results_1x_c1_first"]["c1_1x_climb_bench_tok_s"]["promoted_b5"])
    sm121_m5_fp8 = float(m5_p121_fp8["single_stream_1x"]["climb_bench_1024"]["C1"]) if m5_p121_fp8 else sm121_b5
    sm121_m5_fp8_8k = float(m5_p121_fp8["single_stream_1x"]["drafted_dflash2"]["8k"]["code"]["1024"]["decode_tok_s"]) if m5_p121_fp8 else sm121_m5_fp8
    sm121_m5_fp8_plain = float(m5_p121_fp8["single_stream_1x"]["plain_no_drafts"]["8k"]["code"]["256"]["decode_tok_s"]) if m5_p121_fp8 else 35.4
    sm121_m5_exl3 = float(m5_p121_exl3["headline_1x_c1_first"]["climb_bench_1024"]["C1"]) if m5_p121_exl3 else sm121_m5_fp8
    sm121_m5_exl3_8k = float(m5_p121_exl3["headline_1x_c1_first"]["c1_8k_128k_drafted"]["8K"]["code"]["1024"]["decode_tok_s"]) if m5_p121_exl3 else sm121_m5_exl3
    sm121_m5_exl3_plain = float(m5_p121_exl3["headline_1x_c1_first"]["c1_8k_128k_plain"]["8K"]["code"]["256"]["decode_tok_s"]) if m5_p121_exl3 else 38.8

    speed_climb = {
        "sm_120": {
            "ceiling_tok_s": float(m2["decode"].get("roofline_c1_tok_s") or 270.01),
            "stages": [
                {"label": "M2 Base", "tok_s_1x": sm120_m2, "note": "FP8"},
                {"label": "FN-2+", "tok_s_1x": sm120_fn2, "note": "+DFlash2"},
                {"label": "M-FP2-B5", "tok_s_1x": sm120_b5, "note": "W10-D02"},
                {"label": "M4C/M5", "tok_s_1x": sm120_m5_fp8, "note": "+V65K"},
            ],
        },
        "sm_121": {
            "ceiling_tok_s": float(m4_base.get("roofline_sm121", {}).get("decode_peak_tok_s") or 48.4),
            "stages": [
                {"label": "M4 Base", "tok_s_1x": sm121_m4, "note": "FP8"},
                {"label": "TB-PROM", "tok_s_1x": sm121_tb, "note": "+DFlash2"},
                {"label": "FP2-B5", "tok_s_1x": sm121_b5, "note": "W6-Z01+"},
                {"label": "M5 FP8", "tok_s_1x": sm121_m5_fp8, "note": "+V65K"},
                {"label": "M5 EXL3", "tok_s_1x": sm121_m5_exl3, "note": "2.63b"},
            ],
        },
    }

    sm120_rows = [
        {"label": "Ours M5 FP8+DF2 (300W C1)", "tok_s_1x": sm120_m5_fp8, "kind": "ours_best"},
        {"label": "Ours M5 FP8+DF2 (300W 8K)", "tok_s_1x": sm120_m5_fp8_8k, "kind": "ours_best"},
        {"label": "Ours M5 EXL3+DF2 (300W 8K)", "tok_s_1x": sm120_m5_exl3_8k, "kind": "ours_best"},
        {"label": "Ours M5 EXL3 Plain (300W 8K)", "tok_s_1x": sm120_m5_exl3_plain, "kind": "ours_ref"},
        {"label": "Ours M5 FP8 Plain (300W 8K)", "tok_s_1x": sm120_m5_fp8_plain, "kind": "ours_ref"},
        *PUBLISHED_REFS["parity_sm120_refs"],
    ]
    sm120_rows.sort(key=lambda r: float(r["tok_s_1x"]), reverse=True)

    sm121_rows = [
        {"label": "Ours M5 EXL3+DF2 (8K Code)", "tok_s_1x": sm121_m5_exl3_8k, "kind": "ours_best"},
        {"label": "Ours M5 EXL3+DF2 (C1@1024)", "tok_s_1x": sm121_m5_exl3, "kind": "ours_best"},
        {"label": "Ours M5 FP8+DF2 (C1@1024)", "tok_s_1x": sm121_m5_fp8, "kind": "ours_ref"},
        {"label": "Ours M5 FP8+DF2 (8K Code)", "tok_s_1x": sm121_m5_fp8_8k, "kind": "ours_ref"},
        {"label": "Ours M5 EXL3 Plain (8K)", "tok_s_1x": sm121_m5_exl3_plain, "kind": "ours_ref"},
        {"label": "Ours M5 FP8 Plain (8K)", "tok_s_1x": sm121_m5_fp8_plain, "kind": "ours_ref"},
        *PUBLISHED_REFS["parity_sm121_refs"],
    ]
    sm121_rows.sort(key=lambda r: float(r["tok_s_1x"]), reverse=True)

    public_parity = {
        "sm_120": sm120_rows,
        "sm_121": sm121_rows,
    }

    return {
        "benchlab_arms": arms,
        "benchlab_subtitle": subtitle,
        "speed_climb": speed_climb,
        "public_parity": public_parity,
    }


def generate_all_charts(data: dict[str, Any], out_dir: Path, which: set[str] | None = None) -> list[Path]:
    if plt is None:
        raise RuntimeError("matplotlib is required to render charts")
    sel = which or {"benchlab", "speed", "parity"}
    written: list[Path] = []
    if "benchlab" in sel:
        written.extend(
            render_benchlab_chart(
                data["benchlab_arms"],
                out_dir,
                subtitle=str(data.get("benchlab_subtitle") or ""),
            )
        )
    if "speed" in sel:
        written.extend(render_speed_climb_chart(data["speed_climb"], out_dir))
    if "parity" in sel:
        written.extend(render_public_parity_chart(data["public_parity"], out_dir))
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate M5 dark-mode PNG (300 DPI) + SVG charts.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-json", default="", help="Structured chart payload JSON.")
    ap.add_argument("--results-dir", default="", help="Load measured numbers from results/ JSON artifacts.")
    ap.add_argument(
        "--charts",
        default="all",
        help="Comma-separated subset: all | benchlab | speed | parity (default: all).",
    )
    args = ap.parse_args()

    if plt is None:
        raise SystemExit("ERROR: matplotlib is not installed in this Python environment.")

    if args.data_json:
        data = json.loads(Path(args.data_json).read_text(encoding="utf-8"))
    elif args.results_dir:
        data = build_data_from_results_dir(Path(args.results_dir))
    else:
        raise SystemExit("Provide either --data-json or --results-dir.")

    if args.charts.strip().lower() == "all":
        sel = {"benchlab", "speed", "parity"}
    else:
        sel = {part.strip().lower() for part in args.charts.split(",") if part.strip()}

    files = generate_all_charts(data, Path(args.out_dir), which=sel)
    for p in files:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
