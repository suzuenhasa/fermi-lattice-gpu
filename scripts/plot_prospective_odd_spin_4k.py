#!/usr/bin/env python3
"""
plot_prospective_odd_spin_4k.py — 4-Panel 4K Verification Plate for the Prospective Blind
End-to-End GPU Odd-Harmonic Spin-ID Benchmark (36 fresh cases, 3-way stratified split,
plus 491,520-draw composite-null matched-FPR calibration).
"""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def main():
    repo = Path(__file__).resolve().parent.parent
    doc = json.loads((repo / "results/prospective_odd_spin_benchmark.json").read_text())
    cases = doc["cases"]
    sim_rows = list(csv.DictReader((repo / "results/odd_spin_matched_fpr_sim.csv").open()))
    out_path = repo / "results/pulsar_prospective_odd_spin_4k.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(2, 2, figsize=(19.2, 11.4), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    plt.subplots_adjust(left=0.075, right=0.975, top=0.875, bottom=0.075, wspace=0.25, hspace=0.33)

    C_BG   = "#f8fafc"
    C_GRID = "#e2e8f0"
    C_TEAL = "#0f766e"
    C_BLUE = "#1d4ed8"
    C_GOLD = "#d97706"
    C_SLAT = "#64748b"
    C_RED  = "#dc2626"

    fig.suptitle(
        "Prospective Blind End-to-End Odd-Harmonic Spin-ID Validation (f72 GPU · FP64_OPS = 0)",
        fontsize=16.0, fontweight="bold", color="#0f172a", y=0.962,
    )
    fig.text(
        0.5, 0.922,
        f"36 blind injections (29 on-target locks, max |ΔH| = {doc['max_gpu_cpu_H_diff']:.6f}) · "
        f"920 discovery photons included in 1,420 primary (262,144 Rademacher draws, α=0.001) + 500 reserved",
        ha="center", va="center", fontsize=10.0, color="#475569",
    )

    # ── Panel A: Blind End-to-End GPU Decision Comparison by Morphology Arm ──
    ax = axes[0, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    arm_defs = [
        ("A_1pk_control",      "1-Peak\nControls\n(n=11)"),
        ("B_2pk_asym_045",     "2-Peak\n0.45\n(n=3)"),
        ("C1_2pk_nearsym_047", "2-Peak\n0.47\n(n=2)"),
        ("C2_2pk_nearsym_048", "2-Peak\n0.48\n(n=6)"),
        ("D_2pk_nearsym_049",  "2-Peak\n0.49\n(n=4)"),
        ("E_2pk_exactsym_050", "Exact 0.50\nSpurious\n(n=3)"),
    ]
    xs = np.arange(len(arm_defs))
    w_bar = 0.19
    methods = [
        ("H₅ (920)",          "#64748b", "h5_920_resolved_exact",  "h5_920_divisor"),
        ("H₅ (1420)",         "#94a3b8", "h5_1420_resolved_exact", "h5_1420_divisor"),
        ("T²_odd (920)",      C_BLUE,    "t2_920_resolved_exact",  "t2_920_divisor"),
        ("Primary T² (1420)", C_TEAL,    "primary_resolved_exact", "primary_divisor"),
    ]

    for mi, (mlbl, col, key_ok, key_div) in enumerate(methods):
        vals = []
        txts = []
        for aid, _ in arm_defs:
            grp = [r for r in cases if r["locked_on"] and r["arm"] == aid]
            n = len(grp)
            if aid == "E_2pk_exactsym_050":
                k = sum(1 for r in grp if r[key_div] == 2)
            else:
                k = sum(1 for r in grp if r[key_ok])
            vals.append(100.0 * k / max(1, n))
            txts.append(f"{k}/{n}")
        xpos = xs + (mi - 1.5) * w_bar
        bars = ax.bar(xpos, vals, width=w_bar * 0.88, color=col, edgecolor="#0f172a", linewidth=0.5, label=mlbl, zorder=3)
        for bx, by, t in zip(xpos, vals, txts):
            y_off = 2.0 + (3.8 if (len(t) >= 5 and mi % 2 == 1) else 0.0)
            ax.text(bx, by + y_off, t, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1e293b")

    ax.axvline(4.5, color=C_RED, linestyle="--", linewidth=1.1, alpha=0.75)
    ax.text(4.56, 98, "Null\n(0% ideal)", fontsize=7.8, fontweight="bold", color=C_RED, va="top")
    ax.set_xticks(xs)
    ax.set_xticklabels([x[1] for x in arm_defs], fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 126)
    ax.set_ylabel("Correct Spin-ID (A–D) or Spurious Flag (E) (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("A. Spin accuracy conditional on a lock (29 of 36 cases)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.995), fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", ncol=4)

    # B. Show both aliases and an independent diagnostic of alternating pulses.
    ax = axes[0, 1]
    ax.set_facecolor(C_BG)
    rows = [r for r in cases if r["locked_on"] and r["primary_divisor"] == 2]
    ys = np.arange(len(rows))
    half = np.array([r["confirm500_H5_half"] for r in rows])
    raw = np.array([r["confirm500_H5_rep"] for r in rows])
    ax.grid(axis="x", color=C_GRID, linewidth=0.7)
    ax.hlines(ys, half, raw, color="#94a3b8", lw=1.6, zorder=2)
    ax.scatter(raw, ys, s=34, facecolor="white", edgecolor=C_SLAT, lw=1.5, label="Reported frequency", zorder=3)
    ax.scatter(half, ys, s=18, color=C_TEAL, label="Half frequency", zorder=4)
    lim = max(1., float(max(half.max(initial=0), raw.max(initial=0))))
    ax.set_xlim(0, 1.28 * lim)
    ax.set_ylim(len(rows) + 0.7, -1.1)
    ax.set_yticks(ys, labels=[r["case_id"][2:] for r in rows], fontsize=8.3)
    ax.text(1.245*lim, -0.55, "Odd p", ha="right", fontsize=8.2, fontweight="bold")
    for y, r, tick in zip(ys, rows, ax.get_yticklabels()):
        p = r["confirm500_t2_sign_p"]
        ax.text(1.245*lim, y, f"{p:.3g}", ha="right", va="center",
                fontsize=8.1, color=C_BLUE if p < 0.001 else "#334155")
        if r["h5_1420_divisor"] == 1:
            tick.set_color("#a14f00")
            tick.set_fontweight("bold")
    ax.set_xlabel("Reserved H₅ measures periodicity at either frequency. Odd p tests pulse alternation.", fontsize=8.6)
    ax.set_title("B. Reserved 500 photons for each primary halving", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(mpatches.Patch(color="#a14f00", label="Only the odd test halved"))
    ax.legend(handles=handles, loc="lower left", ncol=3, fontsize=7.4, facecolor="white")

    # ── Panel C: Composite-Null Matched-FPR (0.10%) Power at sep = 0.48 across Widths & Bgs ──
    ax = axes[1, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    c_rows = [r for r in sim_rows if r["condition"] == "sep_0.48_w0.52"]
    c_labels = [f"{r['bg_tag'].split('+')[0].split('-')[0]}\nκ={int(float(r['kappa']))}" for r in c_rows]
    xc = np.arange(len(c_rows))
    wc = 0.24
    m_specs = [
        ("ΔH₅ (1420) target 0.1%", C_SLAT, "comp001_dH5_1420_rate"),
        ("T²_odd (920) target 0.1%", C_BLUE, "comp001_T2_920_rate"),
        ("T²_odd (1420) target 0.1%", C_TEAL, "comp001_T2_1420_rate"),
    ]
    for mi, (mlbl, col, key) in enumerate(m_specs):
        ys_c = [100.0 * float(r[key]) for r in c_rows]
        xp = xc + (mi - 1.0) * wc
        ax.bar(xp, ys_c, width=wc * 0.88, color=col, edgecolor="#0f172a", linewidth=0.5, label=mlbl, zorder=3)
        for bx, by in zip(xp, ys_c):
            y_add = 4.6 if (by >= 99.0 and mi == 2) else 1.8
            ax.text(bx, by + y_add, f"{by:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e293b")

    ax.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Correct spin at a target FPR of 0.10% (%)", fontsize=9.0, fontweight="bold")
    ax.set_title("C. Fixed-timing power at separation 0.48 (16,384 draws per cell)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel D: Null Pivotal Calibration — Nominal ΔH₅ > 0 vs T²_odd (p < 0.001) on BOTH Nulls ──
    ax = axes[1, 1]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    n050_rows = [r for r in sim_rows if r["condition"] == "sep_0.50_w0.50"]
    n1pk_rows = [r for r in sim_rows if r["condition"] == "1pk_null_control"]
    xd = np.arange(len(n050_rows))
    wd = 0.25

    dh5_050 = [100.0 * float(r["nom_dH5_1420_rate"]) for r in n050_rows]
    t2_050  = [100.0 * float(r["nom_T2_1420_rate"])  for r in n050_rows]
    t2_1pk  = [100.0 * float(r["nom_T2_1420_rate"])  for r in n1pk_rows]

    # Plot on log-friendly pseudo-scale or linear with clear annotations
    ax.bar(xd - wd, dh5_050, width=wd * 0.90, color=C_RED,  edgecolor="#0f172a", linewidth=0.5, label="Nominal ΔH₅ > 0 on exact 0.50 null", zorder=3)
    ax.bar(xd,      t2_050,  width=wd * 0.90, color=C_TEAL, edgecolor="#0f172a", linewidth=0.5, label="T²_odd (p<0.001) on exact 0.50 null", zorder=3)
    ax.bar(xd + wd, t2_1pk,  width=wd * 0.90, color=C_BLUE, edgecolor="#0f172a", linewidth=0.5, label="T²_odd (p<0.001) on 1-peak null", zorder=3)

    ax.axhline(0.10, color="#0f172a", linestyle="--", linewidth=1.1, label="Nominal α = 0.10% target", zorder=4)
    for bx, v in zip(xd - wd, dh5_050):
        if v >= 0.05:
            ax.text(bx, v + 0.14, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_RED)
        else:
            ax.text(bx, 0.16, "0%", ha="center", va="bottom", fontsize=6.8, color="#64748b")
    for bx, v in zip(xd, t2_050):
        ax.text(bx + 0.05, max(v, 0.10) + 0.18, f"{v:.2f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_TEAL)

    ax.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.set_xticks(xd)
    ax.set_xticklabels(c_labels, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(dh5_050) * 1.25)
    ax.set_ylabel("False / Spurious Halving Rate on Pooled 1420 (%)", fontsize=9.0, fontweight="bold")
    ax.set_title("D. Fixed-timing null rates for ΔH₅ > 0 and the χ²₆ cutoff", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper right", fontsize=7.7, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    t2_taus = [float(r["tau_T2_comp_1420"]) for r in n1pk_rows]
    dh_taus = [float(r["tau_dH5_comp_1420"]) for r in n1pk_rows]
    ax.text(0.985, 0.50,
            f"Composite-null 99.9% threshold range:\n"
            f"  T²_odd: [{min(t2_taus):.1f}, {max(t2_taus):.1f}] (χ²₆ reference 22.46)\n"
            f"  ΔH₅:   [{min(dh_taus):.1f}, {max(dh_taus):+.1f}]",
            transform=ax.transAxes, ha="right", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.95))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Rendered 4K prospective odd-spin plate -> {out_path}")


if __name__ == "__main__":
    main()
