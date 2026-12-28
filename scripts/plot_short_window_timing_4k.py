#!/usr/bin/env python3
"""
plot_short_window_timing_4k.py — 3-Panel 4K Verification Plate for the Paired Full-Span
vs Short-Window (3.68 yr) Timing-Noise / Glitch / Spin-Down Calibration & Real-Sky Tier 3A
W2 / W4 / ILT J003904.45+625711.4 Search.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def main():
    repo = Path(__file__).resolve().parent.parent
    cal = json.loads((repo / "results/short_window_timing_calibration.json").read_text())
    sky = [json.loads(l) for l in (repo / "results/tier3_short_window_results.jsonl").read_text().splitlines() if l.strip()]
    out_path = repo / "results/pulsar_short_window_timing_4k.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(19.2, 10.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 2, left=0.135, right=0.975, top=0.87, bottom=0.085, wspace=0.25, hspace=0.36)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    C_BG   = "#f8fafc"
    C_GRID = "#e2e8f0"
    C_TEAL = "#0f766e"
    C_BLUE = "#1d4ed8"
    C_GOLD = "#d97706"
    C_RED  = "#dc2626"
    C_SLAT = "#64748b"

    fig.suptitle(
        "Short-Window (3.68 yr) Galactic Plane Calibration & Blind Search (f72 GPU · FP64_OPS = 0)",
        fontsize=15.8, fontweight="bold", color="#0f172a", y=0.96,
    )
    fig.text(
        0.5, 0.918,
        f"16 paired J1704-4030 timing injections (max |ΔH| = {cal['max_gpu_cpu_H_diff']:.6f}, 0 false locks) + "
        f"34 blind real-sky passes (10,200 trials: W2, W4, and radio-pinned ILT J003904.45+625711.4)",
        ha="center", va="center", fontsize=10.0, color="#475569",
    )

    cmap_cases = {(r["arm"], r["variant"]): r for r in cal["cases"]}
    row_defs = [
        ("ctrl_f1_5e-14",   "Baseline F₁ = −5×10⁻¹⁴"),
        ("f1_1.5e-13",      "High F₁ = −1.5×10⁻¹³"),
        ("f1_5.0e-13",      "Extreme F₁ = −5×10⁻¹³"),
        ("f1_1.5e-12_vela", "Vela F₁ = −1.5×10⁻¹²"),
        ("curv_f2_2.4e-25", "Noise F₂ = 2.4×10⁻²⁵"),
        ("curv_f2_6.0e-25", "Strong F₂ = 6.0×10⁻²⁵"),
        ("glitch_1.48e-8",  "Glitch ΔF = 1.48×10⁻⁸"),
    ]
    col_defs = [
        ("full_18yr_sfd5e-14", "Full 18.4 yr\nσ_fdot = 5e−14"),
        ("w2_3p7yr_sfd5e-14",  "W2 3.68 yr\nσ_fdot = 5e−14"),
        ("w2_3p7yr_sfd5e-13",  "W2 3.68 yr\nσ_fdot = 5e−13"),
    ]

    # ── Panel A: Paired 18.4-yr vs 3.68-yr Recovery Matrix ──
    axA.set_facecolor(C_BG)
    for yi, (vkey, _) in enumerate(row_defs):
        for xi, (akey, _) in enumerate(col_defs):
            r = cmap_cases.get((akey, vkey))
            if r is None:
                fc, tc, txt = "#f1f5f9", "#94a3b8", "—"
            elif r["fundamental_recovered"]:
                fc = C_TEAL if r["trials_run"] <= 20 else C_GOLD
                tc = "#ffffff"
                txt = f"HIT t={r['trials_run']}\nH={r['gpu_best_H']:.0f}"
            else:
                fc, tc = "#e2e8f0", "#334155"
                txt = f"MISS (300)\nH={r['gpu_best_H']:.1f}"
            rect = mpatches.FancyBboxPatch(
                (xi - 0.44, yi - 0.39), 0.88, 0.78,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor="#ffffff", linewidth=1.2,
            )
            axA.add_patch(rect)
            axA.text(xi, yi, txt, ha="center", va="center", fontsize=8.1, fontweight="bold", color=tc)

    axA.set_xlim(-0.52, 2.52)
    axA.set_ylim(len(row_defs) - 0.45, -0.55)
    axA.set_xticks(range(3))
    axA.set_xticklabels([c[1] for c in col_defs], fontsize=8.6, fontweight="bold")
    axA.set_yticks(range(len(row_defs)))
    axA.set_yticklabels([r[1] for r in row_defs], fontsize=8.3, fontweight="bold")
    axA.set_title("A. Paired Blind Recovery: 18.4 yr vs 3.68 yr W2 (J1704-4030)", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    # ── Panel B: Blind GPU H5 Rescue Under Spin-Down, Timing Noise & Glitch ──
    axB.set_facecolor(C_BG)
    axB.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    cmp_vars = [
        ("ctrl_f1_5e-14",   "Ctrl\n−5e-14"),
        ("f1_1.5e-13",      "High F₁\n−1.5e-13"),
        ("f1_5.0e-13",      "Ext F₁\n−5e-13"),
        ("curv_f2_2.4e-25", "Noise F₂\n2.4e-25"),
        ("curv_f2_6.0e-25", "Strong F₂\n6.0e-25"),
        ("glitch_1.48e-8",  "Glitch\n1.48e-8"),
    ]
    xb = np.arange(len(cmp_vars))
    wb = 0.34
    h_full = [cmap_cases[("full_18yr_sfd5e-14", v)]["gpu_best_H"] for v, _ in cmp_vars]
    h_w2   = [cmap_cases[("w2_3p7yr_sfd5e-14",  v)]["gpu_best_H"] for v, _ in cmp_vars]
    axB.bar(xb - wb / 2, h_full, width=wb * 0.9, color=C_SLAT, edgecolor="#0f172a", linewidth=0.5, label="Full 18.4 yr (σ_fdot = 5e−14)", zorder=3)
    axB.bar(xb + wb / 2, h_w2,   width=wb * 0.9, color=C_TEAL, edgecolor="#0f172a", linewidth=0.5, label="Short 3.68 yr W2 (σ_fdot = 5e−14)", zorder=3)
    axB.axhline(75.0, color=C_RED, linestyle="--", linewidth=1.2, label="Blind detection cutoff (H₅ = 75)", zorder=4)
    for xi, hf, hw in zip(xb, h_full, h_w2):
        axB.text(xi - wb / 2, hf + 55, f"{hf:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                 color=C_RED if hf < 75 else "#334155")
        axB.text(xi + wb / 2, hw + 55, f"{hw:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL)
    axB.set_xticks(xb)
    axB.set_xticklabels([lbl for _, lbl in cmp_vars], fontsize=8.3, fontweight="bold")
    axB.set_ylim(0, 3250)
    axB.set_ylabel("Blind GPU Held-Out H₅ (920 Scoring Photons)", fontsize=9.2, fontweight="bold")
    axB.set_title("B. Blind Signal Recovery Across Perturbations (3/6 Full vs 6/6 W2)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    axB.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel C: All 34 Real-Sky Short-Window & Radio-Pinned Blind Passes ──
    axC.set_facecolor(C_BG)
    axC.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)

    order_sky = (
        [r for r in sky if r["window"].startswith("radio_")] +
        [r for r in sky if r["window"] == "W2_56026_57370"] +
        [r for r in sky if r["window"] == "W4_58714_60058"]
    )
    xc = np.arange(len(order_sky))
    cols_c = []
    xlbls = []
    for r in order_sky:
        if r["window"].startswith("radio_"):
            cols_c.append(C_GOLD)
            wtag = r["window"].replace("radio_", "R-")
            ptag = "Y" if "young" in r["pass_name"] else "M"
            xlbls.append(f"ILT0039\n{wtag}/{ptag}")
        elif r["window"] == "W2_56026_57370":
            cols_c.append(C_TEAL)
            ptag = "Y" if "young" in r["pass_name"] else "M"
            xlbls.append(f"{r['tag'][:5]}\nW2/{ptag}")
        else:
            cols_c.append(C_BLUE)
            ptag = "Y" if "young" in r["pass_name"] else "M"
            xlbls.append(f"{r['tag'][:5]}\nW4/{ptag}")

    hs_c = [r["best_H"] for r in order_sky]
    axC.bar(xc, hs_c, width=0.68, color=cols_c, edgecolor="#0f172a", linewidth=0.45, zorder=3)
    axC.axhline(75.0, color=C_RED, linestyle="--", linewidth=1.3, label="Blind detection threshold (H₅ = 75)", zorder=4)
    axC.axvline(5.5, color="#475569", linestyle=":", linewidth=1.1)
    axC.axvline(21.5, color="#475569", linestyle=":", linewidth=1.1)

    axC.text(2.5, 67.5, "ILT J003904.45+625711.4\n(Radio σ_pos = 0.003°, 6 jobs)", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color="#92400e",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.95))
    axC.text(13.5, 67.5, "Window W2: Apr 2012 – Dec 2015 [56026, 57370)\n8 Plane Targets × (Young 5e−13 + MSP 1e−14) = 16 jobs",
             ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f766e",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdfa", edgecolor="#14b8a6", alpha=0.95))
    axC.text(27.5, 67.5, "Window W4: Aug 2019 – Apr 2023 [58714, 60058)\n6 Plane Targets × (Young 5e−13 + MSP 1e−14) = 12 jobs",
             ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1e40af",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#3b82f6", alpha=0.95))

    axC.set_xticks(xc)
    axC.set_xticklabels(xlbls, fontsize=6.5, fontweight="bold", rotation=45, ha="right")
    axC.set_xlim(-0.7, len(order_sky) - 0.3)
    axC.set_ylim(0, 84)
    axC.set_ylabel("Best Held-Out H₅ (300 Trials)", fontsize=9.2, fontweight="bold")
    axC.set_title("C. Real-Sky Short-Window & Radio-Pinned Passes (34 Jobs, 10,200 Trials, 0 Locks, Max H₅ = 45.65, Max Unseen = 6.64)",
                  fontsize=10.8, fontweight="bold", loc="left", pad=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Rendered 4K short-window timing plate -> {out_path}")


if __name__ == "__main__":
    main()
