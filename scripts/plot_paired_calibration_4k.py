#!/usr/bin/env python3
"""
plot_paired_calibration_4k.py — Render 4K 4-panel publication figure from
results/paired_calibration_benchmark.json.
"""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/paired_calibration_benchmark.json")
    ap.add_argument("--output", default="results/pulsar_paired_calibration_4k.png")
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
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.975, top=0.845, bottom=0.085,
                          wspace=0.25, hspace=0.36)
    axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                     [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]])

    C_REC  = "#0f766e"
    C_HARM = "#d97706"
    C_MISS = "#94a3b8"
    C_FAIL = "#dc2626"
    C_BG   = "#ffffff"
    C_GRID = "#e2e8f0"

    exp1 = [r for r in cases if r["experiment"] == "Exp1_gap_69_79"]
    exp2 = [r for r in cases if r["experiment"] == "Exp2_paired_spindown"]
    exp3 = [r for r in cases if r["experiment"] == "Exp3_prospective_half"]
    exp4 = [r for r in cases if r["experiment"] == "Exp4_rescue_ablation"]

    tot_rec = sum(1 for r in cases if r["fundamental_recovered"] or r["harmonic_recovered"])
    tot_fl = data["false_locks"]
    max_dh = data["max_gpu_cpu_H_diff"]
    gpu_name = cfg.get("gpu", "GPU")
    n_gap = sum(1 for r in exp1 if 69 <= r["n_pulsed_pool120"] <= 79)

    fig.text(
        0.105, 0.960,
        f"FERMI-LAT BLIND LATTICE PULSAR SEARCH  •  PAIRED CONTROLLED CALIBRATION & RESCUE ABLATION ({gpu_name}, f72 FP64_OPS = 0)",
        fontsize=10.5, fontweight="bold", color="#0f766e",
    )
    fig.text(
        0.105, 0.925,
        f"Filling the 69–79 Photon Gap, Paired Spin-Down Blocks, Prospective F₀/2 Test & Miss Rescues ({tot_rec}/{len(cases)} Recovered, {tot_fl} Off-Target, Max |ΔH|={max_dh:.5f})",
        fontsize=13.8, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.105, 0.896,
        f"All {len(cases)} injected cases run at exact production threshold H ≥ {cfg['h_thresh']:.0f}, {cfg['trials_max']} trials max, held-out 920-photon f72 scoring, "
        f"including weaker Tier 2 tail field J1254−4517 (w₂ = 80, mean w₁₂₀ = 0.662).",
        fontsize=9.8, color="#475569",
    )

    # ── Panel A: Exp 1 — Filling the 69-79 Pulsed-Photon Gap vs Estimated Lattice Norm ||v_true|| ──
    ax = axes[0, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, color=C_GRID, linewidth=0.7, zorder=0)
    ax.axhspan(69, 79, color="#fef3c7", alpha=0.45, zorder=1, label="Previously unsampled 69–79 gap")
    ax.axvline(1.22, color=C_FAIL, linestyle="--", linewidth=1.2, zorder=2, label="Est. DB=65k sieve guide (||v|| ≈ 1.22)")

    mk_map = {"bright_highlat": "o", "median_highlat": "s", "weak_tier2": "D"}
    for r in exp1:
        v_eff = min(r["est_min_v_1x"], r["est_min_v_2x"])
        p120 = r["n_pulsed_pool120"]
        c = C_REC if r["fundamental_recovered"] else (C_HARM if r["harmonic_recovered"] else C_MISS)
        ax.scatter(v_eff, p120, s=75, color=c, marker=mk_map.get(r["bg_key"], "o"),
                   edgecolors="#0f172a", linewidths=0.7, zorder=4)
        if r["bg_key"] == "weak_tier2":
            ax.annotate(f"J1254 ({int(round(r['pulsed_frac']*100))}%)", (v_eff, p120),
                        xytext=(6, 4), textcoords="offset points", fontsize=7.5, color="#334155", fontweight="bold")

    ax.set_xlim(0.98, 1.62)
    ax.set_ylim(54, 92)
    ax.set_xlabel("Estimated Min Lattice Norm ||v_true|| (300 draws)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Realized Pulsed Photons in Top-120 Pool (p120)", fontsize=9.8, fontweight="bold")
    ax.set_title(f"A. Filling the 69–79 Gap & Est. Sieve Guide (Exp 1, {len(exp1)} cases)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    leg_a = [
        mpatches.Patch(facecolor="#fef3c7", edgecolor="#d97706", alpha=0.7, label=f"69–79 gap ({n_gap} new draws)"),
        plt.Line2D([0], [0], color=C_FAIL, linestyle="--", linewidth=1.2, label="Est. sieve guide ||v|| ≈ 1.22"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=7, label="J1814 (w₂=438)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=7, label="J1526 (w₂=154)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=7, label="J1254 (w₂=80, weak)"),
    ]
    ax.legend(handles=leg_a, loc="lower left", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel B: Exp 2 — Strictly Paired Fixed-Realization Spin-Down Blocks ──
    ax = axes[0, 1]
    ax.set_facecolor(C_BG)
    bnames = ["slow_J0534_fp95", "slow_J0534_fp86", "fast_MSP_fp86"]
    blabels = [
        "Slow J0534-like\nF₀=5.2 Hz, 95%\n(p120=102)",
        "Slow J0534-like\nF₀=5.2 Hz, 86%\n(p120=93)",
        "Fast MSP (paired)\nF₀=214 Hz, 86%\n(p120=93)",
    ]
    f1_labels = ["1e-15", "1e-14", "2e-14", "3e-14", "5e-14", "1e-13"]
    lookup2 = {(r["block"], r["case_id"].split("_f1_")[-1]): r for r in exp2}

    for yi, bn in enumerate(bnames):
        for xi, fl in enumerate(f1_labels):
            r = lookup2.get((bn, fl))
            if not r:
                continue
            v_eff = min(r["est_min_v_1x"], r["est_min_v_2x"])
            if r["fundamental_recovered"]:
                fc, tc = C_REC, "#ffffff"
                lbl = f"HIT t={r['trials_run']}\n||v||={v_eff:.2f}"
            elif r["harmonic_recovered"]:
                fc, tc = C_HARM, "#ffffff"
                lbl = f"2F₀ t={r['trials_run']}\n||v||={v_eff:.2f}"
            else:
                fc, tc = "#e2e8f0", "#334155"
                lbl = f"MISS\n||v||={v_eff:.2f}"
            rect = mpatches.FancyBboxPatch(
                (xi - 0.45, yi - 0.40), 0.90, 0.80,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor="#ffffff", linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(xi, yi, lbl, ha="center", va="center", fontsize=8.2, fontweight="bold", color=tc)

    ax.set_xlim(-0.55, len(f1_labels) - 0.45)
    ax.set_ylim(len(bnames) - 0.45, -0.55)
    ax.set_xticks(range(len(f1_labels)))
    ax.set_xticklabels(f1_labels, fontsize=9)
    ax.set_yticks(range(len(bnames)))
    ax.set_yticklabels(blabels, fontsize=8.5)
    ax.set_xlabel("Injected Spin-Down Rate |F₁| (Hz/s; σ_fdot = 1e−14)", fontsize=9.8, fontweight="bold")
    ax.set_title("B. Paired Fixed-Realization Spin-Down Blocks (Exp 2, 18 cases)", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # ── Panel C: Exp 3 — Prospective Pre-Registered F0/2 Spin-ID Validation ──
    ax = axes[1, 0]
    ax.set_facecolor(C_BG)
    ax.grid(True, axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    lbl3 = {
        "E3_prosp_1pk_A":           "1-Pk Sharp A (173 Hz)",
        "E3_prosp_1pk_B":           "1-Pk Sharp B (313 Hz)",
        "E3_prosp_2pk_asym_043":    "2-Pk 0.43 (60/40)",
        "E3_prosp_2pk_asym_045":    "2-Pk 0.45 (55/45)",
        "E3_prosp_2pk_nearsym_048": "2-Pk 0.48 (52/48)",
        "E3_prosp_2pk_exactsym_050":"2-Pk 0.50 (50/50)",
    }
    ys = np.arange(len(exp3))
    h_rep = [r["cpu_best_H"] for r in exp3]
    h_hlf = [r["half_winner_H5_same920"] for r in exp3]
    bar_h = 0.34
    ax.barh(ys - bar_h / 2, h_rep, height=bar_h, color="#0f766e", edgecolor="#0f172a", linewidth=0.5, label="H₅ at Reported Spin (1×)", zorder=3)
    ax.barh(ys + bar_h / 2, h_hlf, height=bar_h, color="#d97706", edgecolor="#0f172a", linewidth=0.5, label="H₅ at Half Spin (F₀/2)", zorder=3)
    xmax_c = max(max(h_rep + h_hlf) * 1.50, 150)
    ax.set_xlim(0, xmax_c)
    for y, r in zip(ys, exp3):
        x_end = max(r["cpu_best_H"], r["half_winner_H5_same920"]) + xmax_c * 0.015
        if not r["locked_on"]:
            txt = "MISSED"
            tc = "#64748b"
        elif r["resolved_fundamental_exact"]:
            tag = "kept F₀" if r["preferred_divisor_same920"] == 1 else "fixed 2F₀→F₀"
            u_ok = "✓unseen" if r["unseen_agrees_with_divisor"] else "≠unseen"
            txt = f"EXACT ({tag}, {u_ok})"
            tc = "#0f766e"
        else:
            sym_note = "exact 0.50 sym" if "050" in r["case_id"] else "near-sym 0.48 limit"
            txt = f"STILL 2F₀ ({sym_note})"
            tc = "#b45309"
        ax.text(x_end, y, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color=tc)
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl3.get(r["case_id"], r["case_id"]) for r in exp3], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Same-920 Scoring-Set Weighted H₅", fontsize=9.8, fontweight="bold")
    ax.set_title("C. Prospective F₀/2 Spin-ID Validation (Exp 3, 6 fresh cases)", fontsize=11.2, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ── Panel D: Exp 4 — Full 2x2 Matched-Seed Crossover Matrix (Setting vs Seed) ──
    ax = axes[1, 1]
    ax.set_facecolor(C_BG)
    prev = json.loads((repo / "results/injection_recovery_benchmark.json").read_text())
    prev_map = {c["case_id"]: c for c in prev["cases"]}
    xover_path = repo / "results/exp4_controls_crossover.json"
    xover_map = {}
    if xover_path.exists():
        xover = json.loads(xover_path.read_text())
        for c in xover["cases"]:
            xover_map[(c["reference_case_id"], c["arm"])] = c

    row_order = [
        ("E4_rescue_f1_6e-14_sfd5e-14", "|F₁|=6e−14\n→ σ_fdot=5e−14\n(CAUSAL WIN)"),
        ("E4_rescue_broad80_db262k",    "Broad κ=3\n→ DB=262k\n(SEED EFFECT)"),
        ("E4_rescue_f1_3e-14_sfd5e-14", "|F₁|=3e−14\n→ σ_fdot=5e−14\n(0/4 miss)"),
        ("E4_rescue_midlat60_db262k",   "Mid-Lat 60%\n→ DB=262k\n(0/4 miss)"),
    ]
    exp4_map = {r["case_id"]: r for r in exp4}
    col_labels = ["Baseline\n(old seed)", "Baseline\n(new seed)", "Changed\n(old seed)", "Changed\n(new seed)"]

    for yi, (cid, rlbl) in enumerate(row_order):
        r_after = exp4_map[cid]
        r_orig = prev_map[r_after["block"]]
        r_base_new = xover_map.get((cid, "baseline_new_seed"))
        r_chg_old  = xover_map.get((cid, "changed_old_seed"))
        cells = [r_orig, r_base_new, r_chg_old, r_after]
        for xi, cell in enumerate(cells):
            if cell is None:
                continue
            hit = bool(cell["fundamental_recovered"])
            harm = bool(cell["harmonic_recovered"])
            if hit:
                fc, tc = C_REC, "#ffffff"
                lbl = f"HIT t={cell['trials_run']}\nH={cell['gpu_best_H']:.0f}"
            elif harm:
                fc, tc = C_HARM, "#ffffff"
                lbl = f"2F₀ t={cell['trials_run']}\nH={cell['gpu_best_H']:.0f}"
            else:
                fc, tc = "#e2e8f0", "#334155"
                lbl = f"MISS\nH={cell['gpu_best_H']:.1f}"
            rect = mpatches.FancyBboxPatch(
                (xi - 0.44, yi - 0.40), 0.88, 0.80,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc, edgecolor="#ffffff", linewidth=1.2,
            )
            ax.add_patch(rect)
            ax.text(xi, yi, lbl, ha="center", va="center", fontsize=8.3, fontweight="bold", color=tc)

    ax.axvline(1.5, color="#334155", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(len(row_order) - 0.45, -0.55)
    ax.set_xticks(range(4))
    ax.set_xticklabels(col_labels, fontsize=8.8, fontweight="bold")
    ax.set_yticks(range(len(row_order)))
    ax.set_yticklabels([x[1] for x in row_order], fontsize=8.1)
    ax.set_xlabel("Matched-Seed 2×2 Crossover Arm (300 trials, H ≥ 75)", fontsize=9.8, fontweight="bold")
    ax.set_title("D. Exp 4 Matched-Seed 2×2 Crossover: Causal vs Seed Effect", fontsize=11.0, fontweight="bold", loc="left", pad=8)

    handles = [
        mpatches.Patch(facecolor=C_REC, edgecolor="#0f172a", label="Fundamental Recovered (H ≥ 75)"),
        mpatches.Patch(facecolor=C_HARM, edgecolor="#0f172a", label="2·F₀ Harmonic Lock-On"),
        mpatches.Patch(facecolor=C_MISS, edgecolor="#0f172a", label="Missed (H < 75)"),
        plt.Line2D([0], [0], color=C_FAIL, linestyle="--", linewidth=1.2, label="Threshold / Sieve-Ball Boundary"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.8, frameon=True,
               facecolor="#ffffff", edgecolor="#cbd5e1", bbox_to_anchor=(0.525, 0.008))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Rendered 4K paired calibration plate -> {out_path}")


if __name__ == "__main__":
    main()
