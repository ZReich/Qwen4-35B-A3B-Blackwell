#!/usr/bin/env python3
"""Generate publication-grade Chart 04: 805-item Graduation Benchmarks (Official FP8 vs EXL3-3090-v1)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parent.parent
FP8_JSON = REPO / "results" / "fp8_ref_grad.json"
EXL3_JSON = REPO / "results" / "m5_graduation_exl3_3090_v1.json"
OUT_PNG = REPO / "results" / "charts" / "chart_04_graduation_benchmarks.png"
OUT_SVG = REPO / "results" / "charts" / "chart_04_graduation_benchmarks.svg"


def main() -> None:
    fp8 = json.loads(FP8_JSON.read_text(encoding="utf-8"))
    exl3 = json.loads(EXL3_JSON.read_text(encoding="utf-8"))

    fp8_b = fp8["benchmarks"]
    exl3_b = exl3["benchmarks"]
    mcn = exl3["paired_mcnemar_disjoint_805"]["per_benchmark"]

    rows = [
        ("aime24", "AIME 2024 (30)"),
        ("aime25", "AIME 2025 (30)"),
        ("gpqa", "GPQA-Diamond (198)"),
        ("lcb_full", "LiveCodeBench v6 (175)*"),
        ("humaneval_plus", "HumanEval+ (164)"),
        ("bfcl120", "BFCL-120 Tool Call (120)"),
        ("json40", "JSON-40 Schema (40)"),
        ("diff40", "Diff-40 Patching (40)"),
        ("needle256k", "Needle 256K (8)"),
    ]

    labels: list[str] = []
    fp8_pcts: list[float] = []
    exl3_pcts: list[float] = []
    fp8_counts: list[str] = []
    exl3_counts: list[str] = []
    retentions: list[float] = []
    deltas: list[int] = []
    pvals: list[float] = []

    for key, label in rows:
        rb = fp8_b[key]
        cb = exl3_b[key]
        r_pct = 100.0 * rb["passed"] / rb["total"]
        c_pct = 100.0 * cb["passed"] / cb["total"]
        ret = 100.0 * cb["passed"] / rb["passed"]
        labels.append(label)
        fp8_pcts.append(r_pct)
        exl3_pcts.append(c_pct)
        fp8_counts.append(f"{rb['passed']}/{rb['total']}")
        exl3_counts.append(f"{cb['passed']}/{cb['total']}")
        retentions.append(ret)
        deltas.append(cb["passed"] - rb["passed"])
        pvals.append(float(mcn[key]["exact_p"]))

    labels.append("OVERALL (805 Disjoint)")
    fp8_pcts.append(100.0 * fp8["overall_passed"] / fp8["overall_total"])
    exl3_pcts.append(100.0 * exl3["overall_passed"] / exl3["overall_total"])
    fp8_counts.append(f"{fp8['overall_passed']}/{fp8['overall_total']}")
    exl3_counts.append(f"{exl3['overall_passed']}/{exl3['overall_total']}")
    retentions.append(100.0 * exl3["overall_passed"] / fp8["overall_passed"])
    deltas.append(exl3["overall_passed"] - fp8["overall_passed"])
    pvals.append(float(exl3["paired_mcnemar_disjoint_805"]["exact_p"]))

    fp8_lcb_cap = fp8_b["lcb_full"].get("cap_count", 0)
    exl3_lcb_cap = exl3_b["lcb_full"].get("cap_count", 0)
    fp8_lcb_uncap = 100.0 * fp8_b["lcb_full"]["passed"] / max(1, fp8_b["lcb_full"]["total"] - fp8_lcb_cap)
    exl3_lcb_uncap = 100.0 * exl3_b["lcb_full"]["passed"] / max(1, exl3_b["lcb_full"]["total"] - exl3_lcb_cap)

    bg = "#0b0f19"
    panel = "#111827"
    grid = "#1f2937"
    text = "#f3f4f6"
    muted = "#9ca3af"
    blue = "#38bdf8"
    green = "#10b981"
    amber = "#f59e0b"
    teal = "#2dd4bf"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18.5, 9.8), dpi=220,
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.08},
    )
    fig.patch.set_facecolor(bg)
    for ax in (ax1, ax2):
        ax.set_facecolor(panel)

    n = len(labels)
    y = np.arange(n, dtype=float)
    y[-1] += 0.45
    h = 0.36

    ax1.barh(y - h / 2, fp8_pcts, height=h, color=blue, edgecolor="none", label="Official FP8 Reference (38.7–72.7 GiB VRAM)")
    exl3_colors = [amber if ("Diff-40" in lbl) else green for lbl in labels]
    ax1.barh(y + h / 2, exl3_pcts, height=h, color=exl3_colors, edgecolor="none", label="Our EXL3-3090-v1 (2.633 bpw · 21.3 GiB <= 24 GiB)")

    div_y = y[-1] - 0.72
    ax1.axhline(div_y, color="#475569", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.axhline(div_y, color="#475569", linestyle="--", linewidth=1.0, alpha=0.8)

    for i in range(n):
        weight = "bold" if i == n - 1 else "normal"
        ax1.text(
            fp8_pcts[i] + 1.2, y[i] - h / 2,
            f"{fp8_pcts[i]:.1f}% ({fp8_counts[i]})",
            va="center", ha="left", fontsize=9.2, color="#bae6fd", fontweight=weight,
        )
        c_col = "#fde68a" if ("Diff-40" in labels[i]) else "#a7f3d0"
        ax1.text(
            exl3_pcts[i] + 1.2, y[i] + h / 2,
            f"{exl3_pcts[i]:.1f}% ({exl3_counts[i]})",
            va="center", ha="left", fontsize=9.2, color=c_col, fontweight=weight,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.5, color=text, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 126)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], color=muted, fontsize=9.5)
    ax1.set_xlabel("Pass Rate % (higher = better · exact paired greedy pass@1)", color=muted, fontsize=10, labelpad=8)
    ax1.set_title("9-Suite Graduation Accuracy: Official FP8 vs. Our 2.633 bpw EXL3", color=text, fontsize=12.5, fontweight="bold", pad=12)
    ax1.grid(axis="x", color=grid, linestyle="-", linewidth=0.7, alpha=0.85)
    ax1.set_axisbelow(True)
    ax1.axvline(100, color="#334155", linestyle=":", linewidth=1.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ret_colors = []
    for i, r in enumerate(retentions):
        if "Diff-40" in labels[i]:
            ret_colors.append(amber)
        elif r >= 100.0:
            ret_colors.append(teal)
        else:
            ret_colors.append(green)

    ax2.barh(y, retentions, height=0.58, color=ret_colors, edgecolor="none", alpha=0.92)
    ax2.axvline(100.0, color=blue, linestyle="--", linewidth=1.3, alpha=0.85, label="100% Official FP8 Parity")
    ax2.axvline(95.0, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.8)

    for i in range(n):
        d = deltas[i]
        d_str = "TIE" if d == 0 else (f"+{d}" if d > 0 else f"{d}")
        p_val = pvals[i]
        p_str = f"p={p_val:.3f}" if p_val >= 0.001 else "p<0.001"
        if i == n - 1:
            txt = f"{retentions[i]:.1f}% ({d_str}, {p_str})"
            tcol = "#ffffff"
            fw = "bold"
        elif retentions[i] >= 100.0:
            txt = f"{retentions[i]:.1f}% ({d_str}, {p_str})"
            tcol = "#99f6e4"
            fw = "bold"
        elif "Diff-40" in labels[i]:
            txt = f"{retentions[i]:.1f}% ({d_str}, v2 target)"
            tcol = "#fde68a"
            fw = "bold"
        else:
            txt = f"{retentions[i]:.1f}% ({d_str}, {p_str})"
            tcol = "#d1fae5"
            fw = "normal"

        ax2.text(
            retentions[i] + 1.5, y[i], txt,
            va="center", ha="left", fontsize=9.0, color=tcol, fontweight=fw,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 152)
    ax2.set_xticks([0, 25, 50, 75, 100, 125])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%", "125%"], color=muted, fontsize=9.5)
    ax2.set_xlabel("Relative Retention vs. Official FP8 (% · paired McNemar p)", color=muted, fontsize=10, labelpad=8)
    ax2.set_title("Intelligence Retention at 2.633 bpw (<= 24 GiB)", color=text, fontsize=12.5, fontweight="bold", pad=12)
    ax2.grid(axis="x", color=grid, linestyle="-", linewidth=0.7, alpha=0.85)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2, labels1 + labels2,
        loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=3, frameon=False, fontsize=10.2, labelcolor=text,
    )

    fig.suptitle(
        "Qwen4-35B-A3B Full Graduation Benchmarks: Official FP8 vs. Our 2.633 bpw EXL3-3090-v1",
        color="#ffffff", fontsize=16, fontweight="bold", y=0.968,
    )
    fig.text(
        0.5, 0.930,
        "805 Disjoint Problems · Paired Greedy (temp=0, seed=1234) on sm_120 TensorFold · EXL3 retains 95.2% overall (596/805 vs 626/805) in 21.3 GiB <= 24 GiB",
        ha="center", va="center", color=muted, fontsize=10.5,
    )

    fig.text(
        0.055, 0.045,
        f"*LiveCodeBench v6 uses Qwen4 default thinking + 16K output cap + greedy pass@1 ({fp8_lcb_cap}/175 FP8 & {exl3_lcb_cap}/175 EXL3 hit 16K cap; uncapped pass rate: {fp8_lcb_uncap:.1f}% FP8 vs {exl3_lcb_uncap:.1f}% EXL3).",
        ha="left", va="center", color=muted, fontsize=8.8,
    )
    fig.text(
        0.055, 0.020,
        "Speed & Anti-Drift Context (1x Single-Stream First): EXL3-3090-v1 runs 295.1 tok/s (316.5 8K code) on sm_120 <= 293 W & 103.7 tok/s on DGX Spark · 468-prompt Anti-Drift McNemar p=0.701 (unprotected Q4_KV p=0.017*).",
        ha="left", va="center", color="#93c5fd", fontsize=8.8,
    )

    plt.subplots_adjust(left=0.165, right=0.975, top=0.835, bottom=0.125)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, facecolor=bg)
    fig.savefig(OUT_SVG, facecolor=bg)
    plt.close(fig)
    print(f"WROTE {OUT_PNG} ({OUT_PNG.stat().st_size} B) and {OUT_SVG} ({OUT_SVG.stat().st_size} B)")


if __name__ == "__main__":
    main()
