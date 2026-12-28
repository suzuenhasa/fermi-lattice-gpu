#!/usr/bin/env python3
"""
plot_prospective_directional_v2_4k.py — 4-Panel 4K Publication Plate for the Pre-Registered
48-Case Prospective 2-Stage Blind GPU Odd-Harmonic + Directional Holdout Validation (v2).
"""

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def main():
    repo = Path(__file__).resolve().parent.parent
    doc = json.loads((repo / "results/prospective_directional_v2_benchmark.json").read_text())
    cases = doc["cases"]
    out_path = repo / "results/pulsar_prospective_directional_v2_4k.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(19.2, 11.4), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(left=0.07, right=0.975, top=0.875, bottom=0.075, wspace=0.25, hspace=0.34)

    C_BG   = "#f8fafc"
    C_GRID = "#e2e8f0"
    C_TEAL = "#0f766e"
    C_BLUE = "#1d4ed8"
    C_GOLD = "#d97706"
    C_SLAT = "#64748b"
    C_RED  = "#dc2626"
    C_LT   = "#cbd5e1"

    fig.suptitle(
        "Prospective 2-Stage Blind GPU Validation: T²_odd Spin-ID + 1-DOF Directional Holdout Confirmation",
        fontsize=15.5, fontweight="bold", color="#0f172a", y=0.962,
    )
    fig.text(
        0.5, 0.922,
        f"48 brand-new blind GPU injections (45 locks, 0 false locks, max |ΔH| = {doc['max_gpu_cpu_H_diff']:.6f}) · "
        f"Stage 1: pooled1420 T²_odd (22/29 vs 9/29 H₅, 13–0) · Stage 2: untouched confirm_odd500 directional (11/24 vs 5/24, 6–0)",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    # ── Panel A: Stage 1 Blind Spin-ID Accuracy by Arm (Conditional on 45 Locks) ──
    ax = axes[0, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    arm_defs = [
        ("A_1pk_control",      "1-Peak\nControls\n(n=11)"),
        ("B_2pk_asym_045",     "2-Peak\n0.45\n(n=3)"),
        ("C1_2pk_nearsym_047", "2-Peak\n0.47\n(n=4)"),
        ("C2_2pk_nearsym_048", "2-Peak\n0.48\n(n=16)"),
        ("D_2pk_nearsym_049",  "2-Peak\n0.49\n(n=6)"),
        ("E_2pk_exactsym_050", "Exact 0.50\nSpurious\n(n=5)"),
    ]
    xs = np.arange(len(arm_defs))
    wb = 0.25
    m1 = [
        ("H₅ (1420)",               C_SLAT, "h5_1420_resolved_exact", "h5_1420_divisor"),
        ("T²_odd (920)",            C_BLUE, "t2_920_resolved_exact",  "t2_920_divisor"),
        ("Stage 1 T²_odd (1420)",   C_TEAL, "stage1_resolved_exact",  "stage1_divisor"),
    ]
    for mi, (mlbl, col, kok, kdiv) in enumerate(m1):
        vals, txts = [], []
        for aid, _ in arm_defs:
            grp = [r for r in cases if r["locked_on"] and r["arm"] == aid]
            n = len(grp)
            k = sum(1 for r in grp if (r[kdiv] == 2 if aid == "E_2pk_exactsym_050" else r[kok]))
            vals.append(100.0 * k / max(1, n))
            txts.append(f"{k}/{n}")
        xp = xs + (mi - 1.0) * wb
        ax.bar(xp, vals, width=wb * 0.88, color=col, edgecolor="#0f172a", linewidth=0.5, label=mlbl, zorder=3)
        for bx, by, t in zip(xp, vals, txts):
            y_off = 2.0 + (3.6 if (len(t) >= 5 and mi == 1) else 0.0)
            ax.text(bx, by + y_off, t, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e293b")

    ax.axvline(4.5, color=C_RED, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(4.56, 98, "Null\n(0% ideal)", fontsize=7.8, fontweight="bold", color=C_RED, va="top")
    ax.set_xticks(xs)
    ax.set_xticklabels([x[1] for x in arm_defs], fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Correct Spin-ID (A–D) or Spurious Flag (E) (%)", fontsize=9.1, fontweight="bold")
    ax.set_title("A. Stage 1 Primary Spin-ID Across 45 Blind Locks (Asym: 22/29 vs 9/29)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.995), fontsize=7.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", ncol=3)

    # ── Panel B: Stage 2 Holdout Paired Comparison — 1-DOF Directional vs 6-DOF Omnibus (24 Halvings) ──
    ax = axes[0, 1]
    ax.set_facecolor(C_BG)
    ax.grid(True, color=C_GRID, linewidth=0.7, zorder=0)

    halved = [r for r in cases if r["locked_on"] and r["stage1_halve"]]
    x_omni = np.array([-math.log10(r["odd_diagnostics"]["confirm500"]["sign_mc_p"]) for r in halved])
    y_dir  = np.array([-math.log10(r["stage2_directional"]["dir_p"]) for r in halved])
    is_t2_only = np.array([not r["h5_1420_resolved_exact"] for r in halved])

    lim_b = max(float(x_omni.max()), float(y_dir.max())) + 0.45
    ax.plot([0, lim_b], [0, lim_b], color="#94a3b8", linestyle="--", linewidth=1.1, zorder=1, label="Equal evidence (y = x)")
    ax.axhline(3.0, color=C_TEAL, linestyle=":", linewidth=1.2, zorder=2)
    ax.axvline(3.0, color=C_SLAT, linestyle=":", linewidth=1.2, zorder=2)
    ax.fill_between([0, 3.0], 3.0, lim_b, color="#dcfce7", alpha=0.45, zorder=1)
    ax.text(0.12, lim_b - 0.18, "Directional-ONLY confirmed\n(6 cases · 0 Omni-only!)",
            fontsize=8.0, fontweight="bold", color="#166534", va="top")

    ax.scatter(x_omni[~is_t2_only], y_dir[~is_t2_only], s=68, color=C_TEAL, edgecolor="#0f172a", linewidth=0.7,
               label="Both Stage 1 & H₅ halved (11)", zorder=4)
    ax.scatter(x_omni[is_t2_only], y_dir[is_t2_only], s=78, marker="D", color=C_GOLD, edgecolor="#0f172a", linewidth=0.7,
               label="Stage 1 T²_odd-only rescues (13)", zorder=5)

    # Annotate the 6 Directional-only wins cleanly with non-overlapping offsets & leader lines
    offsets = {
        "048_J1639_k25_r3": (-1.05,  0.22),
        "1pk_J1526_k14":    ( 0.22, -0.30),
        "045_J1814_k8":     (-1.05,  0.30),
        "047_J1814_k14":    (-1.05, -0.22),
        "047_J1639_k8":     ( 0.20,  0.04),
        "048_J1639_k14_r1": (-1.15, -0.25),
    }
    for r, xv, yv in zip(halved, x_omni, y_dir):
        if yv >= 3.0 and xv < 3.0:
            lbl = r["case_id"].replace("D2_", "")
            dx, dy = offsets.get(lbl, (0.12, 0.08))
            ax.annotate(
                lbl, (xv, yv), xytext=(xv + dx, yv + dy),
                fontsize=6.9, fontweight="bold", color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.65, shrinkA=1, shrinkB=4),
            )

    ax.set_xlim(0, lim_b)
    ax.set_ylim(0, lim_b)
    ax.set_xlabel("Reserved 500 Omnibus T²_odd  −log₁₀(p)", fontsize=9.1, fontweight="bold")
    ax.set_ylabel("Reserved 500 Directional Z  −log₁₀(p)", fontsize=9.1, fontweight="bold")
    ax.set_title("B. Stage 2 Holdout Evidence on All 24 Primary Halvings (11 vs 5 at p<0.001)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel C: Strict 4-Category Pipeline Outcome Breakdown Across All 48 Blind Cases ──
    ax = axes[1, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    arm_labels_c = [
        ("A_1pk_control",      "1-Peak\n(12)"),
        ("B_2pk_asym_045",     "0.45\n(4)"),
        ("C1_2pk_nearsym_047", "0.47\n(4)"),
        ("C2_2pk_nearsym_048", "0.48\n(16)"),
        ("D_2pk_nearsym_049",  "0.49\n(6)"),
        ("E_2pk_exactsym_050", "Exact 0.50\n(6)"),
    ]
    cat_specs = [
        ("independently_supported_spin", "Independently supported (Dir p < 0.001)", C_TEAL),
        ("primary_halved_unconfirmed",   "Primary halved, holdout unconfirmed",   C_GOLD),
        ("locked_unhalved",              "Locked, unhalved (kept 1× / unresolved)", C_BLUE),
        ("no_lock",                      "No search lock (H₅ < 75)",              C_LT),
    ]
    xc = np.arange(len(arm_labels_c))
    bottom = np.zeros(len(arm_labels_c))
    for cat_key, cat_lbl, col in cat_specs:
        cnts = np.array([sum(1 for r in cases if r["arm"] == aid and r["outcome_category"] == cat_key)
                         for aid, _ in arm_labels_c], dtype=float)
        ax.bar(xc, cnts, bottom=bottom, width=0.58, color=col, edgecolor="#0f172a", linewidth=0.5, label=cat_lbl, zorder=3)
        for xi, c, b0 in zip(xc, cnts, bottom):
            if c >= 1:
                tc = "#ffffff" if col in (C_TEAL, C_BLUE) else "#0f172a"
                ax.text(xi, b0 + c / 2.0, f"{int(c)}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc, zorder=4)
        bottom += cnts

    ax.set_xticks(xc)
    ax.set_xticklabels([x[1] for x in arm_labels_c], fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 19.5)
    ax.set_ylabel("Number of Fresh Blind Injections (Total = 48)", fontsize=9.1, fontweight="bold")
    ax.set_title("C. Strict 4-Category Pipeline Outcomes (No Truth Peeking)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel D: Stage 2 Family-Wise Holm Confirmation & Blind Null Control Calibration ──
    ax = axes[1, 1]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    xd = np.arange(3)
    wd = 0.30
    # Compare Directional vs Omnibus across 3 milestones on all 24 Stage-1 halvings
    m_dir = [
        sum(1 for r in halved if r["stage2_dir_confirmed_001"]),
        sum(1 for r in halved if r["stage2_dir_confirmed_holm01"]),
        sum(1 for r in halved if r["stage2_dir_confirmed_holm05"]),
    ]
    m_omn = [
        sum(1 for r in halved if r["stage2_omni_confirmed_001"]),
        sum(1 for r in halved if r["stage2_omni_p_holm"] < 0.01),
        sum(1 for r in halved if r["stage2_omni_confirmed_holm05"]),
    ]
    b1 = ax.bar(xd - wd / 2, [100.0 * v / len(halved) for v in m_omn], width=wd * 0.90, color=C_SLAT, edgecolor="#0f172a", linewidth=0.5, label="6-DOF Omnibus T²_odd (confirm500)", zorder=3)
    b2 = ax.bar(xd + wd / 2, [100.0 * v / len(halved) for v in m_dir], width=wd * 0.90, color=C_TEAL, edgecolor="#0f172a", linewidth=0.5, label="1-DOF Directional Z (confirm500)", zorder=3)

    for bx, v in zip(xd - wd / 2, m_omn):
        pct = 100.0 * v / len(halved)
        ax.text(bx, pct + 2.0, f"{v}/24\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#334155")
    for bx, v in zip(xd + wd / 2, m_dir):
        pct = 100.0 * v / len(halved)
        ax.text(bx, pct + 2.0, f"{v}/24\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)

    ax.set_xticks(xd)
    ax.set_xticklabels(["Per-candidate\np < 0.001\n(6–0 McNemar)", "Holm-adjusted\np_holm < 0.01\n(8–0 McNemar)", "Holm-adjusted\np_holm < 0.05\n(7–0 McNemar)"],
                       fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 82)
    ax.set_ylabel("Confirmed Share of All 24 Primary Halvings (%)", fontsize=9.0, fontweight="bold")
    ax.set_title("D. Stage 2 Confirmation Power (Paired McNemar: 0 Omnibus-Only Wins)", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    ctrls = [r for r in cases if r["locked_on"] and (r["arm"] == "E_2pk_exactsym_050" or (r["arm"] == "A_1pk_control" and r["fundamental_recovered"]))]
    c_ps = [r["stage2_directional"]["dir_p"] for r in ctrls]
    ax.text(0.985, 0.96,
            f"Blind null controls (9 1-pk + 5 exact 0.50):\n"
            f"• Stage 1 false/spurious halvings: 0 / {len(ctrls)}\n"
            f"• Holdout dir_p < 0.001: 0 / {len(ctrls)}\n"
            f"  (min p = {min(c_ps):.4f}, median = {np.median(c_ps):.3f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.96))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Rendered 4K prospective 2-stage directional plate -> {out_path}")


if __name__ == "__main__":
    main()
