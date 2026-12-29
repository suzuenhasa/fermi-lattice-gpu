#!/usr/bin/env python3
"""
plot_v3_paper_figures.py — Generate vector PDF publication figures (matching spin-pairs.pdf
typography and palette) for the expanded methods paper:
  1. paper/figs/v3-unseen-pairs.pdf   (Figure 2: v3 unseen-background Stage-2 holdout pairs)
  2. paper/figs/stress-diagnostics.pdf (Figure 3: S2 exposure, S3 correlated pairs, S4 timing drift)
  3. results/pulsar_v3_unseen_validation_4k.png (4K repository summary plate)
"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
})

BLUE = "#172F51"
TEAL = "#00776e"
RUST = "#ae481a"
SLATE = "#425973"
GRAY = "#8095a6"
SHADE = "#edf8f5"
AMBER = "#c47d15"


def plot_v3_pairs(v3_data: dict, out_pdf: Path):
    """Plot Stage-2 holdout p-values (Directional vs Omnibus) for all Stage-1 T^2_odd halvings in v3."""
    arm_order = {
        "U1_1pk_control": 0,
        "U3_2pk_asym_046": 1,
        "U4_2pk_nearsym_048": 2,
        "U5_2pk_nearsym_049": 3,
        "U6_2pk_widthasym_050": 4,
        "U2_2pk_exactsym_050": 5,
    }
    rows = [r for r in v3_data["cases"] if r["locked_on"] and r["stage1_halve"]]
    rows.sort(key=lambda r: (arm_order.get(r["arm"], 9), r["bg_key"], r["kappa_tag"] or 0, r["case_id"]))
    n = len(rows)
    if n == 0:
        raise RuntimeError("No Stage-1 halvings found in v3 data")

    fig_h = max(4.2, 0.21 * n + 1.05)
    fig, ax = plt.subplots(figsize=(7.1, fig_h))
    fig.subplots_adjust(left=0.29, right=0.97, top=1.0 - 0.52 / fig_h, bottom=0.42 / fig_h)

    ax.set_xscale("log")
    min_p = 1.0 / (v3_data["config"]["sign_draws"] + 1)
    ax.set_xlim(min_p * 0.55, 1.15)
    ax.set_ylim(-0.65, n - 0.35)
    ax.axvspan(min_p * 0.55, 1e-3, color=SHADE, zorder=0)
    ax.axvline(1e-3, color=RUST, lw=1.0, ls="--", zorder=1)

    # Group separator lines between arms
    prev_arm = rows[0]["arm"]
    for j, r in enumerate(rows):
        if r["arm"] != prev_arm:
            ax.axhline(n - j - 0.5, color="#cedae1", lw=0.75)
            prev_arm = r["arm"]

    labels = []
    for j, r in enumerate(rows):
        z = n - 1 - j
        arm = r["arm"]
        if arm == "U1_1pk_control":
            shp = "Single"
        elif arm == "U3_2pk_asym_046":
            shp = "0.46"
        elif arm == "U4_2pk_nearsym_048":
            shp = "0.48"
        elif arm == "U5_2pk_nearsym_049":
            shp = "0.49"
        elif arm == "U6_2pk_widthasym_050":
            shp = "w-0.50"
        else:
            shp = "0.50*"
        sh = r["bg_short"][1:] if r["bg_short"].startswith("J") else r["bg_short"]
        kap_str = "10/25" if arm == "U6_2pk_widthasym_050" else f"{int(r['kappa_tag']):>2d}"
        mod_tag = "m" if r["case_id"].endswith("r2mod") else " "
        d_tag = "+" if r["stage1_D_halve"] else " "
        labels.append(f"{shp:>6}  {sh:>4} {kap_str:>5}{mod_tag} {d_tag}")

        dp = r["stage2_directional"]["dir_p"]
        op = r["odd_diagnostics"]["confirm500"]["sign_mc_p"]
        ax.plot([dp, op], [z, z], lw=1.0, color=GRAY, zorder=2)
        ax.plot(op, z, "o", markersize=5.2, color=BLUE, mfc="white", mew=1.05,
                label="Omnibus" if j == 0 else None, zorder=3)
        ax.plot(dp, z, "D", markersize=3.9, color=TEAL, mec="white", mew=0.35,
                label="Directional" if j == 0 else None, zorder=4)

    ax.set_yticks(np.arange(n - 1, -1, -1), labels, fontfamily="DejaVu Sans Mono", fontsize=7.6, color=BLUE)
    ax.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", length=0, pad=4.5)
    ax.xaxis.grid(True, alpha=0.24)
    ax.spines[:].set_visible(False)

    ax.text(-0.012, 1.028, "  Shape  Field  κ  D", transform=ax.transAxes,
            ha="right", fontweight="bold", fontsize=7.8, color=BLUE, fontfamily="DejaVu Sans Mono")
    ax.text(0.004, 1.028, "Holdout p", transform=ax.transAxes,
            color=BLUE, fontweight="bold", fontsize=8.1)
    ax.text(1e-3, n + 0.08, "0.001", color=RUST, ha="center", weight="bold", fontsize=8.1)
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.015), borderaxespad=0,
              handlelength=1.1, columnspacing=1.0, frameon=False, fontsize=8.0, borderpad=0)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Saved {out_pdf} ({n} selected cases)")


def plot_stress_diagnostics(st_data: dict, out_pdf: Path):
    """Three-panel figure: S2 exposure modulation, S3 correlated pairs, S4 timing-drift split."""
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.68))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.20, wspace=0.39)

    # Panel A: Exposure modulation (S2)
    ax = axes[0]
    s2_rows = st_data["S2_exposure_modulation"]["rows"]
    ax.axvspan(0.087, 0.176, color="#fdf3e3", zorder=0)
    ax.text(0.153, 0.03, "LAT\n53d", fontsize=5.8, color="#8a5a10", ha="center", va="bottom")
    for bg_key, lbl, col, ls in [
        ("u1_J1823", "J1823 S1", TEAL, "-"),
        ("u3_J0039", "J0039 S1", BLUE, "--"),
    ]:
        sub = [r for r in s2_rows if r["bg_key"] == bg_key]
        eps = [r["eps"] for r in sub]
        s1 = [r["s1_t2_rate"] for r in sub]
        jt = [r["joint_dir_rate"] for r in sub]
        ax.plot(eps, s1, marker="o", ms=3.4, lw=1.3, color=col, ls=ls, label=lbl)
        ax.plot(eps, jt, marker="D", ms=3.2, lw=1.3, color=col, ls=":" if ls == "-" else "-.",
                mfc="white", label=lbl.replace("S1", "S1+S2"))
    ax.axhline(0.001, color=RUST, lw=0.85, ls="--")
    ax.set_title("A. Coherent exposure bias", fontsize=8.3, fontweight="bold", color=BLUE, pad=7)
    ax.set_xlabel(r"Half-spin modulation $\varepsilon$", fontsize=7.9, color=BLUE)
    ax.set_ylabel(r"False rate ($p \leq 10^{-3}$)", fontsize=7.9, color=BLUE)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlim(-0.01, 0.365)
    ax.grid(True, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              loc="upper left", handlelength=1.4, labelspacing=0.22, borderpad=0.2)

    # Panel B: Correlated / paired photons (S3)
    ax = axes[1]
    s3_rows = st_data["S3_correlated_events"]["rows"]
    sub = [r for r in s3_rows if r["bg_key"] == "u1_J1823"]
    rhos = [r["rho_paired"] for r in sub]
    ax.plot(rhos, [r["s1_t2_rate"] for r in sub], "o-", ms=3.7, lw=1.35, color=TEAL, label=r"Stage 1 $T^2_{\mathrm{odd}}$")
    ax.plot(rhos, [r["s1_d_rate"] for r in sub], "s--", ms=3.4, lw=1.2, color=BLUE, label=r"Stage 1 cal. $D$")
    ax.plot(rhos, [r["uncond_dir_rate"] for r in sub], "D:", ms=3.4, lw=1.25, color=AMBER, label="Stage 2 Dir. (uncond.)")
    ax.plot(rhos, [r["joint_dir_rate"] for r in sub], "^-.", ms=3.4, lw=1.2, color=RUST, label="Joint S1+S2")
    ax.axhline(0.001, color=RUST, lw=0.85, ls="--", alpha=0.7)
    ax.set_title("B. Same-parity event pairs", fontsize=8.3, fontweight="bold", color=BLUE, pad=7)
    ax.set_xlabel(r"Paired-event fraction $\rho$", fontsize=7.9, color=BLUE)
    ax.set_ylabel("Null exceedance rate", fontsize=7.9, color=BLUE)
    ax.set_xlim(-0.02, 0.52)
    ax.set_ylim(-0.0012, 0.0285)
    ax.grid(True, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              loc="upper left", handlelength=1.4, labelspacing=0.22, borderpad=0.2)

    # Panel C: Timing drift rank-interleaved vs chronological (S4)
    ax = axes[2]
    s4_rows = st_data["S4_timing_drift_splits"]["rows"]
    sub_a = [r for r in s4_rows if r["bg_key"] == "u1_J1823" and r["profile"] == "asym_048_k25"]
    sub_n = [r for r in s4_rows if r["bg_key"] == "u1_J1823" and r["profile"] == "null_050_k14"]
    dr = [r["drift_cycles"] for r in sub_a]
    ax.plot(dr, [r["interleaved_mean_Z"] for r in sub_a], "D-", ms=3.7, lw=1.4, color=TEAL, label="Interleaved (0.48)")
    ax.plot(dr, [r["chronological_mean_Z"] for r in sub_a], "o--", ms=3.7, lw=1.4, color=RUST, mfc="white", label="Chronological (0.48)")
    ax.plot(dr, [r["interleaved_mean_Z"] for r in sub_n], "s:", ms=2.9, lw=1.0, color=GRAY, label="Null 0.50 (both)")
    ax.axhline(0.0, color=SLATE, lw=0.8)
    ax.set_title("C. Timing drift vs split", fontsize=8.3, fontweight="bold", color=BLUE, pad=7)
    ax.set_xlabel(r"Linear drift $\delta F\,T_{\mathrm{span}}$ (cyc)", fontsize=7.9, color=BLUE)
    ax.set_ylabel(r"Mean directional $\mathbb{E}[Z]$", fontsize=7.9, color=BLUE)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-1.15, 4.45)
    ax.grid(True, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
              loc="upper right", handlelength=1.4, labelspacing=0.22, borderpad=0.2)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main():
    repo = Path(__file__).resolve().parent.parent
    v3_path = repo / "results/prospective_v3_unseen_benchmark.json"
    st_path = repo / "results/spin_id_stress_tests.json"
    if v3_path.exists():
        v3_data = json.loads(v3_path.read_text())
        plot_v3_pairs(v3_data, repo / "paper/figs/v3-unseen-pairs.pdf")
    if st_path.exists():
        st_data = json.loads(st_path.read_text())
        plot_stress_diagnostics(st_data, repo / "paper/figs/stress-diagnostics.pdf")


if __name__ == "__main__":
    main()
