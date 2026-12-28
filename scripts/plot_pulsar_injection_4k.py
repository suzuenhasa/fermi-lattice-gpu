#!/usr/bin/env python3
"""
plot_pulsar_injection_4k.py — Render 4K 6-panel publication figure from
results/injection_recovery_benchmark.json.
"""

import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/injection_recovery_benchmark.json")
    ap.add_argument("--output", default="results/pulsar_injection_benchmark_4k.png")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    in_path = Path(args.input) if Path(args.input).is_absolute() else repo / args.input
    out_path = Path(args.output) if Path(args.output).is_absolute() else repo / args.output
    data = json.loads(in_path.read_text())
    cases = data["cases"]
    cfg = data["config"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "text.color": "#0f172a",
    })

    fig = plt.figure(figsize=(19.2, 10.8), dpi=200, facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 3, left=0.065, right=0.98, top=0.845, bottom=0.085,
                          wspace=0.24, hspace=0.35, width_ratios=[1.0, 1.0, 1.15])
    # Give extra horizontal clearance before Panel F's descriptive y-axis labels
    axes = np.empty((2, 3), dtype=object)
    axes[0, 0] = fig.add_subplot(gs[0, 0])
    axes[0, 1] = fig.add_subplot(gs[0, 1])
    axes[0, 2] = fig.add_subplot(gs[0, 2])
    axes[1, 0] = fig.add_subplot(gs[1, 0])
    axes[1, 1] = fig.add_subplot(gs[1, 1])
    axes[1, 2] = fig.add_subplot(gs[1, 2])
    # Shift column 2 slightly right and tighten col 0-1 slightly to eliminate any Panel E -> Panel F label overlap
    for row in (0, 1):
        p0 = axes[row, 0].get_position()
        p1 = axes[row, 1].get_position()
        p2 = axes[row, 2].get_position()
        axes[row, 0].set_position([p0.x0, p0.y0, p0.width * 0.96, p0.height])
        axes[row, 1].set_position([p1.x0 - 0.015, p1.y0, p1.width * 0.94, p1.height])
        if row == 1:
            axes[row, 2].set_position([p2.x0 + 0.048, p2.y0, p2.width - 0.048, p2.height])
        else:
            axes[row, 2].set_position([p2.x0 + 0.012, p2.y0, p2.width - 0.012, p2.height])

    C_REC  = "#0f766e"  # deep teal (fundamental recovered)
    C_HARM = "#d97706"  # amber (harmonic recovered)
    C_MISS = "#94a3b8"  # cool slate (missed)
    C_FAIL = "#dc2626"  # red (false lock / threshold)
    C_BG   = "#ffffff"
    C_GRID = "#e2e8f0"

    def status_color(r):
        if r["false_lock"]:
            return C_FAIL
        if r["fundamental_recovered"]:
            return C_REC
        if r["harmonic_recovered"]:
            return C_HARM
        return C_MISS

    # Banner
    n_inj = data["injected_cases"]
    n_fund = data["recovered_fundamental"]
    n_harm = data["recovered_harmonic"]
    n_null = data["null_cases"]
    n_null_fl = sum(1 for r in cases if r["pulsed_frac"] == 0.0 and r["false_lock"])
    n_tot_fl = data["false_locks"]
    max_dh = data["max_gpu_cpu_H_diff"]
    gpu_name = cfg.get("gpu", "GPU")
    fig.text(
        0.065, 0.960,
        f"FERMI-LAT BLIND LATTICE PULSAR SEARCH  •  SYNTHETIC INJECTION-AND-RECOVERY CALIBRATION ({gpu_name}, f72 FP64_OPS = 0)",
        fontsize=10.5, fontweight="bold", color="#0f766e",
    )
    fig.text(
        0.065, 0.925,
        f"End-to-End Sensitivity Across 6 Axes ({n_fund + n_harm}/{n_inj} Recovered [{n_fund}+{n_harm}×2F₀], {n_null_fl}/{n_null} Null & {n_tot_fl}/{len(cases)} Total False Locks, Max |ΔH|={max_dh:.5f})",
        fontsize=14.8, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.065, 0.896,
        f"Frozen production settings: {cfg['trials_max']} trials max (early-stop H ≥ {cfg['h_thresh']:.0f}), held-out 920-photon H₅, "
        f"σ_f = {cfg['sigma_f_Hz']:.0f} Hz, σ_fdot = {cfg['sigma_fdot_Hz_s']:.0e} Hz/s, σ_pos = {cfg['sigma_pos_deg']:.2f}° ({cfg['sigma_pos_deg']*60:.1f}'), "
        f"injected into 4 real GTI-clean Tier 2 Fermi-LAT backgrounds.",
        fontsize=9.8, color="#475569",
    )

    # ── Panel A: Sweep A — Pulsed Fraction x Background Weight Heatmap ──
    ax = axes[0, 0]
    ax.set_facecolor(C_BG)
    swA = [r for r in cases if r["sweep"] == "A_fp_weight"]
    bgs = ["bright_midlat", "bright_highlat", "median_highlat", "faint_highlat"]
    bg_labels = ["J1639−5146\nw2=735 (mid)", "J1814+3134\nw2=438 (~J0534)", "J1526−3810\nw2=154 (~J1622)", "J0131−5347\nw2=116 (faint)"]
    fps = sorted({r["pulsed_frac"] for r in swA})
    lookupA = {(r["bg_key"], r["pulsed_frac"]): r for r in swA}

    for yi, bgk in enumerate(bgs):
        for xi, fp in enumerate(fps):
            r = lookupA.get((bgk, fp))
            if not r:
                continue
            if r["fundamental_recovered"]:
                fc, tc = "#0f766e", "#ffffff"
                lbl = f"HIT t={r['trials_run']}\nH₀={r['true_H5_top1k']:.0f}"
            elif r["harmonic_recovered"]:
                fc, tc = "#d97706", "#ffffff"
                lbl = f"{r['harmonic_recovered']} t={r['trials_run']}\nH₀={r['true_H5_top1k']:.0f}"
            else:
                fc, tc = "#e2e8f0", "#334155"
                lbl = f"MISS\nH₀={r['true_H5_top1k']:.0f}"
            rect = mpatches.FancyBboxPatch(
                (xi - 0.45, yi - 0.42), 0.90, 0.84,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor="#ffffff", linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(xi, yi, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)

    ax.set_xlim(-0.55, len(fps) - 0.45)
    ax.set_ylim(len(bgs) - 0.45, -0.55)
    ax.set_xticks(range(len(fps)))
    ax.set_xticklabels([f"{int(round(f*100))}%" for f in fps], fontsize=9)
    ax.set_yticks(range(len(bgs)))
    ax.set_yticklabels(bg_labels, fontsize=8.3)
    ax.set_xlabel("Injected Source Pulsed Fraction (f_p)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. Pulsed Fraction × Background Weight (Sweep A)", fontsize=11, fontweight="bold", loc="left", pad=8)

    # ── Panel B: Trials-to-Lock-On vs Injected H_true (All Injected + Real Pulsars) ──
    ax = axes[0, 1]
    ax.set_facecolor(C_BG)
    ax.grid(True, color=C_GRID, linewidth=0.7, zorder=0)
    swA_inj = [r for r in cases if r["sweep"] in ("A_fp_weight", "E_profile")]
    for r in swA_inj:
        c = status_color(r)
        mk = "o" if r["sweep"] == "A_fp_weight" else "s"
        yval = r["trials_run"] if (r["fundamental_recovered"] or r["harmonic_recovered"]) else cfg["trials_max"] * 1.15
        ax.scatter(r["true_H5_top1k"], yval, s=55, color=c, marker=mk, edgecolors="#0f172a", linewidths=0.5, zorder=3)

    # Overlay our 2 real Prime51 discoveries using exact blind top-1,000 H5 from exported search params
    ax.scatter([313.90], [67], s=140, marker="*", color="#2563eb", edgecolors="#0f172a", linewidths=0.8, zorder=5, label="Real PSR J0534+5945 (blind H₅=314, t=67)")
    ax.scatter([198.18], [107], s=140, marker="*", color="#7c3aed", edgecolors="#0f172a", linewidths=0.8, zorder=5, label="Real PSR J1622−7204 (blind H₅=198, t=107)")
    ax.axhline(cfg["trials_max"], color=C_FAIL, linestyle="--", linewidth=1.0, alpha=0.8, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(30, 4500)
    ax.set_ylim(0.7, cfg["trials_max"] * 2.15)
    ax.text(4000, cfg["trials_max"] * 1.65,
            "300-trial cap (dots above = missed)", ha="right", va="center", fontsize=7.8, color=C_FAIL, fontweight="bold")
    ax.set_xlabel("Injected Ground-Truth Top-1,000 H₅ (log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Trials to First Lock-On (log scale)", fontsize=9.5, fontweight="bold")
    ax.set_title("B. Time-to-Detection vs Signal Strength (w/ Real Pulsars)", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel C: Sweep B — Spin Frequency F0 (7 - 987 Hz) ──
    ax = axes[0, 2]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    swB = sorted([r for r in cases if r["sweep"] == "B_frequency"], key=lambda r: r["F0"])
    xs = np.arange(len(swB))
    hs = [r["gpu_best_H"] for r in swB]
    cols = [status_color(r) for r in swB]
    bars = ax.bar(xs, hs, width=0.62, color=cols, edgecolor="#0f172a", linewidth=0.6, zorder=3)
    ax.axhline(cfg["h_thresh"], color=C_FAIL, linestyle="--", linewidth=1.1, zorder=4)
    # Mark sigma_f = 350 Hz position
    ax.axvline(3.0, color="#2563eb", linestyle=":", linewidth=1.3, zorder=2)
    ymax_c = max(max(hs) * 1.18, 120)
    ax.set_ylim(0, ymax_c)
    ax.text(3.06, ymax_c * 0.93, "σ_f = 350 Hz", fontsize=8.2, color="#2563eb", fontweight="bold")
    for b, r in zip(bars, swB):
        tag = f"t={r['trials_run']}" if r["fundamental_recovered"] else (
              f"2F₀ t={r['trials_run']}" if r["harmonic_recovered"] else "MISS")
        y_txt = max(b.get_height(), cfg["h_thresh"]) + ymax_c * 0.022 if tag == "MISS" else b.get_height() + ymax_c * 0.02
        ax.text(b.get_x() + b.get_width() / 2, y_txt, tag,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                color="#0f172a" if tag != "MISS" else "#64748b")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['F0']:.0f}" for r in swB], fontsize=8.8)
    ax.set_xlabel("Injected Spin Frequency F₀ (Hz)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Best Held-Out GPU H₅", fontsize=9.5, fontweight="bold")
    ax.set_title("C. Spin Frequency Roll-Off (Sweep B, f_p=80%)", fontsize=11, fontweight="bold", loc="left", pad=8)

    # ── Panel D: Sweep C — Spin-Down Rate |F1| ──
    ax = axes[1, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    swC = sorted([r for r in cases if r["sweep"] == "C_spindown"], key=lambda r: abs(r["F1"]))
    xs = np.arange(len(swC))
    hs = [r["gpu_best_H"] for r in swC]
    cols = [status_color(r) for r in swC]
    bars = ax.bar(xs, hs, width=0.62, color=cols, edgecolor="#0f172a", linewidth=0.6, zorder=3)
    ax.axhline(cfg["h_thresh"], color=C_FAIL, linestyle="--", linewidth=1.1, zorder=4)
    ax.axvline(2.0, color="#2563eb", linestyle=":", linewidth=1.3, zorder=2)
    ymax_d = max(max(hs) * 1.18, 120)
    ax.set_ylim(0, ymax_d)
    ax.text(2.08, ymax_d * 0.92, "σ_fdot = 1e−14", fontsize=8.2, color="#2563eb", fontweight="bold")
    for b, r in zip(bars, swC):
        tag = f"t={r['trials_run']}" if r["fundamental_recovered"] else (
              f"2F₀ t={r['trials_run']}" if r["harmonic_recovered"] else "MISS")
        y_txt = max(b.get_height(), cfg["h_thresh"]) + ymax_d * 0.022 if tag == "MISS" else b.get_height() + ymax_d * 0.02
        ax.text(b.get_x() + b.get_width() / 2, y_txt, tag,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                color="#0f172a" if tag != "MISS" else "#64748b")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["case_id"].replace("C_f1_", "") for r in swC], fontsize=8.3)
    ax.set_xlabel("Injected Spin-Down Rate |F₁| (Hz/s)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Best Held-Out GPU H₅", fontsize=9.5, fontweight="bold")
    ax.set_title("D. Spin-Down Horizon (Sweep C, f_p=80%)", fontsize=11, fontweight="bold", loc="left", pad=8)

    # ── Panel E: Sweep D — Sky Localization Offset ──
    ax = axes[1, 1]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, zorder=0)
    swD = sorted([r for r in cases if r["sweep"] == "D_sky_offset"], key=lambda r: r["offset_arcmin"])
    xs = np.arange(len(swD))
    hs = [r["gpu_best_H"] for r in swD]
    cols = [status_color(r) for r in swD]
    bars = ax.bar(xs, hs, width=0.62, color=cols, edgecolor="#0f172a", linewidth=0.6, zorder=3)
    ax.axhline(cfg["h_thresh"], color=C_FAIL, linestyle="--", linewidth=1.1, zorder=4)
    ax.axvline(3.0, color="#2563eb", linestyle=":", linewidth=1.3, zorder=2)
    ymax_e = max(max(hs) * 1.18, 120)
    ax.set_ylim(0, ymax_e)
    ax.text(3.08, ymax_e * 0.92, "σ_pos = 3.6'", fontsize=8.2, color="#2563eb", fontweight="bold")
    for b, r in zip(bars, swD):
        tag = f"t={r['trials_run']}" if r["fundamental_recovered"] else (
              f"2F₀ t={r['trials_run']}" if r["harmonic_recovered"] else "MISS")
        y_txt = max(b.get_height(), cfg["h_thresh"]) + ymax_e * 0.022 if tag == "MISS" else b.get_height() + ymax_e * 0.02
        ax.text(b.get_x() + b.get_width() / 2, y_txt, tag,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                color="#0f172a" if tag != "MISS" else "#64748b")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['offset_arcmin']:.1f}'" for r in swD], fontsize=8.8)
    ax.set_xlabel("Injected Sky Offset from Search Center (arcmin)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Best Held-Out GPU H₅", fontsize=9.5, fontweight="bold")
    ax.set_title("E. Sky Offset Sensitivity (Sweep D, F₀ ≈ 218 Hz)", fontsize=11, fontweight="bold", loc="left", pad=8)

    # ── Panel F: Sweep E (Pulse Morphology) + Sweep F (Null Controls) ──
    ax = axes[1, 2]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    swEF = [r for r in cases if r["sweep"] in ("E_profile", "F_null_control")]
    name_map = {
        "E_single_very_sharp_fp80": "1-Pk V.Sharp (κ=18, 80%)",
        "E_single_sharp_fp80":      "1-Pk Sharp (κ=12, 80%)",
        "E_single_medium_fp80":     "1-Pk Med (κ=8, 80%)",
        "E_single_broad_fp80":      "1-Pk Broad (κ=3, 80%)",
        "E_double_sharp_fp65":      "2-Pk Sharp (65%)",
        "E_double_sharp_fp85":      "2-Pk Sharp (85%)",
        "E_double_broad_fp85":      "2-Pk Broad (85%)",
        "F_null_bright_midlat":     "Null: J1639−5146",
        "F_null_bright_highlat":    "Null: J1814+3134",
        "F_null_median_highlat":    "Null: J1526−3810",
        "F_null_faint_highlat":     "Null: J0131−5347",
    }
    ys = np.arange(len(swEF))
    hs = [r["gpu_best_H"] for r in swEF]
    cols = [status_color(r) for r in swEF]
    bars = ax.barh(ys, hs, height=0.68, color=cols, edgecolor="#0f172a", linewidth=0.5, zorder=3)
    ax.axvline(cfg["h_thresh"], color=C_FAIL, linestyle="--", linewidth=1.1, zorder=4)
    ax.axhline(6.5, color="#64748b", linestyle="-", linewidth=0.8, alpha=0.6)
    xmax_f = max(max(hs) * 1.44, 150)
    ax.set_xlim(0, xmax_f)
    for b, r in zip(bars, swEF):
        if r["sweep"] == "F_null_control":
            lbl = f"{r['gpu_best_H']:.1f} (OK)" if not r["false_lock"] else "FALSE!"
        elif r["fundamental_recovered"]:
            lbl = f"HIT t={r['trials_run']} (H={r['gpu_best_H']:.0f})"
        elif r["harmonic_recovered"]:
            lbl = f"2F₀ t={r['trials_run']} (H={r['gpu_best_H']:.0f})"
        else:
            lbl = f"MISS (H={r['gpu_best_H']:.1f}, H₀={r['true_H5_top1k']:.0f})"
        x_txt = max(b.get_width(), cfg["h_thresh"] + 15) + xmax_f * 0.015 if r["sweep"] == "F_null_control" or not (r["fundamental_recovered"] or r["harmonic_recovered"]) else b.get_width() + xmax_f * 0.015
        ax.text(x_txt, b.get_y() + b.get_height() / 2, lbl,
                va="center", ha="left", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax.set_yticks(ys)
    ax.set_yticklabels([name_map.get(r["case_id"], r["case_id"]) for r in swEF], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Best Held-Out GPU H₅", fontsize=9.5, fontweight="bold")
    ax.set_title("F. Pulse Morphology (E) & Null Controls (F)", fontsize=11, fontweight="bold", loc="left", pad=8)

    # Shared Legend in footer
    handles = [
        mpatches.Patch(facecolor=C_REC, edgecolor="#0f172a", label="Fundamental Recovered (|ΔF₀| < 10⁻⁴ Hz, H ≥ 75)"),
        mpatches.Patch(facecolor=C_HARM, edgecolor="#0f172a", label="Harmonic Lock-On (e.g. 2·F₀ on 2-peak profile)"),
        mpatches.Patch(facecolor=C_MISS, edgecolor="#0f172a", label="Missed / Unmodified Null (H < 75)"),
        plt.Line2D([0], [0], color=C_FAIL, linestyle="--", linewidth=1.2, label=f"Detection Threshold (H = {cfg['h_thresh']:.0f})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.8, frameon=True,
               facecolor="#ffffff", edgecolor="#cbd5e1", bbox_to_anchor=(0.515, 0.008))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Rendered 4K benchmark plate -> {out_path}")


if __name__ == "__main__":
    main()
