#!/usr/bin/env python3
"""
benchmark_prospective_odd_spin.py — Prospective End-to-End Blind GPU Validation of
Pre-Registered Pooled Conditional Sign-Flip Spin-ID (T^2_odd) with Disjoint Confirmation.

Pre-registered protocol (frozen prior to execution):
  1. Disjoint 3-way photon split fixed a priori from photon weight rank alone:
       - scoring920     : ranks #1..#1,000 minus the 80 lattice-excluded pool photons
                          (standard held-out GPU blind discovery split, H_5 >= 75).
       - lower_even500  : even-indexed lower ranks (#1001, #1003, ..., #1999 in 1-based rank;
                          0-based indices 1000, 1002, ..., 1998 of descending weight).
       - confirm_odd500 : odd-indexed lower ranks (#1002, #1004, ..., #2000 in 1-based rank;
                          0-based indices 1001, 1003, ..., 1999) — STRICTLY RESERVED independent
                          confirmation split, NEVER used in discovery or primary spin-ID.
  2. Primary frozen spin-ID decision rule:
       - Evaluate exact rank-aware conditional covariance-whitened T^2_odd (m = 1, 3, 5)
         on pooled1420 = scoring920 U lower_even500 at half the unwrapped 3-limb f72 timing model.
       - Estimate the conditional sign-flip tail probability `sign_mc_p` using 262,144
         deterministic Rademacher parity draws (via scripts/check_odd_spin.py).
       - Halve spin (F0_resolved = F0_rec / 2) IF AND ONLY IF sign_mc_p < 0.001.
  3. Independent confirmation on strictly untouched confirm_odd500:
       - Verify pulsation significance H_5(confirm_odd500) at F0_resolved and cross-check
         T^2_odd(confirm_odd500) and H_5(F0/2) vs H_5(F0) without touching discovery/spin-ID.
  4. Secondary diagnostics (recorded for reference only, NOT used for primary decisions):
       - scoring920-only T^2_odd and H_5(F0/2) > H_5(F0)
       - pooled1420 H_5(F0/2) > H_5(F0)
       - exploratory pooled1920 = scoring920 U lower1000 (labeled exploratory)
       - Real blind timing errors (|dF0|, |dF1|, sky arcsec, circular phase RMS at the true harmonic).

Also includes `--matched-fpr-only` for fixed-timing target-FPR
operating-curve comparisons across backgrounds (J1639, J1814) and pulse widths (kappa = 8, 14, 25).
"""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi
import benchmark_paired_calibration as bpc
import check_odd_spin as cos_diag


BACKGROUNDS = bpi.BACKGROUNDS
PRIMARY_ALPHA = 0.001
PRIMARY_DRAWS = 262144
PRIMARY_BASE_SEED = 202612300


def build_cases():
    """
    36 fresh, brand-new end-to-end blind GPU injection cases spanning:
      - 4 real Fermi-LAT Tier 2 null backgrounds (J1639-5146, J1814+3134, J1526-3810, J0131-5347)
      - 3 pulse widths (kappa = 6/8 broad-medium, 14 standard, 25 very sharp)
      - 5 morphology arms:
          Arm A (12 cases): Single-peak true-fundamental blind false-halving controls (4 bg x 3 widths)
          Arm B ( 4 cases): Asymmetric two-pole (sep = 0.45, 55/45) across 3 bgs & 2 widths
          Arm C (12 cases): Near-symmetric transition zone — sep = 0.47 (4) & sep = 0.48 (8) (52/48)
          Arm D ( 4 cases): Extreme near-symmetric (sep = 0.49, 52/48) on strong bgs
          Arm E ( 4 cases): Exact-symmetric null controls (sep = 0.50, 50/50) across 3 bgs & 2 widths
    All realization seeds and search seeds (>= 300,000) are strictly disjoint from prior suites.
    """
    rng = np.random.default_rng(20261230)
    cases = []
    s_counter = 0

    def next_seed():
        nonlocal s_counter
        s_counter += 1
        return 300000 + s_counter * 1000

    def add(arm, cid, bg_key, fp, plbl, pspec, kappa_tag, sep_tag):
        f0 = float(rng.uniform(45.0, 315.0))
        f1 = -float(10.0 ** rng.uniform(-15.5, -14.15))
        off_arcmin = float(rng.uniform(0.8, 2.4))
        az_rad = float(rng.uniform(0.0, 2.0 * math.pi))
        phi0 = float(rng.uniform(-0.5, 0.5))
        cases.append({
            "arm": arm,
            "case_id": cid,
            "bg_key": bg_key,
            "bg_tag": BACKGROUNDS[bg_key]["tag"],
            "pulsed_frac": float(fp),
            "F0": round(f0, 6),
            "F1": float(f"{f1:.6e}"),
            "offset_arcmin": round(off_arcmin, 4),
            "azimuth_rad": round(az_rad, 6),
            "phi0": round(phi0, 6),
            "profile": plbl,
            "profile_spec": pspec,
            "kappa_tag": float(kappa_tag),
            "sep_tag": sep_tag,
            "realization_seed": int(rng.integers(20000000, 99999999)),
            "search_seed": next_seed(),
            "sigma_f": 350.0,
            "sigma_fdot": 1.0e-14,
            "sigma_pos": 0.06,
            "db_size": 65536,
        })

    # Arm A: 12 single-peak blind false-halving controls (4 backgrounds x 3 widths)
    fp_by_bg_1pk = {
        "bright_midlat":  0.88,
        "bright_highlat": 0.90,
        "median_highlat": 0.94,
        "faint_highlat":  0.96,
    }
    short_bg = {
        "bright_midlat":  "J1639",
        "bright_highlat": "J1814",
        "median_highlat": "J1526",
        "faint_highlat":  "J0131",
    }
    for bg_key in ("bright_midlat", "bright_highlat", "median_highlat", "faint_highlat"):
        for kap in (6.0, 14.0, 25.0):
            # Broad kappa=6 gets a uniform +0.04 fp bump across all backgrounds to stay inside sieve ball
            fp = min(0.98, fp_by_bg_1pk[bg_key] + (0.04 if kap == 6.0 else 0.0))
            add("A_1pk_control", f"P_1pk_{short_bg[bg_key]}_k{int(kap)}",
                bg_key, fp, f"single_k{int(kap)}", {"kind": "single", "kappa": kap}, kap, None)

    # Arm B: 4 asymmetric two-pole (sep = 0.45, 55/45)
    for bg_key, kap, fp in [
        ("bright_midlat",  14.0, 0.90),
        ("bright_highlat",  8.0, 0.94),
        ("bright_highlat", 14.0, 0.92),
        ("median_highlat", 14.0, 0.96),
    ]:
        add("B_2pk_asym_045", f"P_045_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_045_55_k{int(kap)}",
            {"kind": "double", "sep": 0.45, "w1": 0.55, "k1": kap, "k2": kap}, kap, 0.45)

    # Arm C1: 4 near-symmetric two-pole (sep = 0.47, 52/48)
    for bg_key, kap, fp in [
        ("bright_midlat",  14.0, 0.90),
        ("bright_highlat",  8.0, 0.94),
        ("bright_highlat", 14.0, 0.92),
        ("median_highlat", 14.0, 0.96),
    ]:
        add("C1_2pk_nearsym_047", f"P_047_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_047_52_k{int(kap)}",
            {"kind": "double", "sep": 0.47, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.47)

    # Arm C2: 8 near-symmetric two-pole (sep = 0.48, 52/48) across 3 bgs & 3 widths
    for bg_key, kap, fp in [
        ("bright_midlat",   8.0, 0.92),
        ("bright_midlat",  14.0, 0.90),
        ("bright_midlat",  25.0, 0.90),
        ("bright_highlat",  8.0, 0.94),
        ("bright_highlat", 14.0, 0.92),
        ("bright_highlat", 25.0, 0.92),
        ("median_highlat", 14.0, 0.96),
        ("median_highlat", 25.0, 0.96),
    ]:
        add("C2_2pk_nearsym_048", f"P_048_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_048_52_k{int(kap)}",
            {"kind": "double", "sep": 0.48, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.48)

    # Arm D: 4 extreme near-symmetric (sep = 0.49, 52/48) on strong backgrounds
    for bg_key, kap, fp in [
        ("bright_midlat",  14.0, 0.92),
        ("bright_midlat",  25.0, 0.92),
        ("bright_highlat", 14.0, 0.94),
        ("bright_highlat", 25.0, 0.94),
    ]:
        add("D_2pk_nearsym_049", f"P_049_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_049_52_k{int(kap)}",
            {"kind": "double", "sep": 0.49, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.49)

    # Arm E: 4 exact-symmetric null controls (sep = 0.50, 50/50)
    for bg_key, kap, fp in [
        ("bright_midlat",  14.0, 0.90),
        ("bright_midlat",  25.0, 0.90),
        ("bright_highlat", 14.0, 0.92),
        ("median_highlat", 14.0, 0.96),
    ]:
        add("E_2pk_exactsym_050", f"P_050_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_050_50_k{int(kap)}",
            {"kind": "double", "sep": 0.50, "w1": 0.50, "k1": kap, "k2": kap}, kap, 0.50)

    return cases


def circular_phase_rms(ph_a: np.ndarray, ph_b: np.ndarray) -> float:
    """Best-aligned circular phase RMS (in cycles) between two phase arrays."""
    d = (ph_a - ph_b) % 1.0
    z = np.mean(np.exp(2j * math.pi * d))
    mean_ang = math.atan2(z.imag, z.real) / (2.0 * math.pi)
    res = ((d - mean_ang + 0.5) % 1.0) - 0.5
    return float(np.sqrt(np.mean(res * res)))


def run_matched_fpr_calibration(repo: Path, n_draws: int = 16384):
    """
    Fixed-timing matched-FPR comparison across 2 backgrounds (J1639, J1814) x 3 widths (k=8,14,25),
    comparing H5(F0/2)-H5(F0) and T^2_odd on scoring920 and pooled1420 at BOTH:
      - Nominal operating points (dH5 > 0 vs T^2_odd chi2 p < 0.001)
      - Per-cell composite thresholds targeting 0.001, the larger 99.9th percentile
        of the two simulated nulls. The same draws supply in-sample null rates.
        The fixed-timing 920 exclude the top 80 weights, unlike the blind trials.
    Also tests whether dH5 null quantiles are pivotal across width kappa and background strength.
    """
    out_csv = repo / "results/odd_spin_matched_fpr_sim.csv"
    rows = []

    def eval_pair(ph_half, w_vec, n_split=920):
        """
        Single-pass complex-recurrence evaluator returning (dH5_920, T2_920, dH5_1420, T2_1420).
        Uses ONE cos/sin per photon (m=1) + complex multiplication for m=2..10, and computes
        920 and 1420 splits simultaneously from disjoint [:920] and [920:] accumulations!
        """
        M, N = ph_half.shape
        w_a = w_vec[:n_split]
        w_b = w_vec[n_split:]
        w2_a = w_a * w_a
        w2_b = w_b * w_b
        w2s_a = float(np.sum(w2_a))
        w2s_all = w2s_a + float(np.sum(w2_b))

        dH5_a = np.empty(M, dtype=np.float64)
        T2_a = np.empty(M, dtype=np.float64)
        dH5_all = np.empty(M, dtype=np.float64)
        T2_all = np.empty(M, dtype=np.float64)
        pen = np.array([0.0, 4.0, 8.0, 12.0, 16.0])
        eye6 = np.eye(6, dtype=np.float64)[None, :, :] * 1e-12

        def h5_from_z2(arr5):
            return np.max(np.cumsum(arr5, axis=1) - pen[None, :], axis=1)

        chunk = 1024
        for i0 in range(0, M, chunk):
            i1 = min(M, i0 + chunk)
            B = i1 - i0
            ang1 = (2.0 * math.pi) * ph_half[i0:i1]
            c1 = np.cos(ang1)
            s1 = np.sin(ang1)
            cm, sm = c1, s1

            z2_a = np.empty((B, 10), dtype=np.float64)
            z2_all = np.empty((B, 10), dtype=np.float64)
            Ga = np.empty((B, n_split, 6), dtype=np.float64)
            Gb = np.empty((B, N - n_split, 6), dtype=np.float64)
            odd_idx = {1: 0, 3: 2, 5: 4}

            for m in range(1, 11):
                if m > 1:
                    cm, sm = cm * c1 - sm * s1, sm * c1 + cm * s1
                rc_a = cm[:, :n_split] @ w_a
                rs_a = sm[:, :n_split] @ w_a
                rc_b = cm[:, n_split:] @ w_b
                rs_b = sm[:, n_split:] @ w_b
                z2_a[:, m - 1] = 2.0 * (rc_a * rc_a + rs_a * rs_a) / w2s_a
                rc_t = rc_a + rc_b
                rs_t = rs_a + rs_b
                z2_all[:, m - 1] = 2.0 * (rc_t * rc_t + rs_t * rs_t) / w2s_all
                if m in odd_idx:
                    k = odd_idx[m]
                    Ga[:, :, k] = cm[:, :n_split]
                    Ga[:, :, k + 1] = sm[:, :n_split]
                    Gb[:, :, k] = cm[:, n_split:]
                    Gb[:, :, k + 1] = sm[:, n_split:]

            dH5_a[i0:i1] = h5_from_z2(z2_a[:, :5]) - h5_from_z2(z2_a[:, 1::2])
            dH5_all[i0:i1] = h5_from_z2(z2_all[:, :5]) - h5_from_z2(z2_all[:, 1::2])

            sv_a = np.einsum("n,bni->bi", w_a, Ga)
            sv_b = np.einsum("n,bni->bi", w_b, Gb)
            sig_a = np.matmul((Ga * w2_a[None, :, None]).transpose(0, 2, 1), Ga)
            sig_b = np.matmul((Gb * w2_b[None, :, None]).transpose(0, 2, 1), Gb)

            sol_a = np.linalg.solve(sig_a + eye6, sv_a[:, :, None])[:, :, 0]
            T2_a[i0:i1] = np.einsum("bi,bi->b", sv_a, sol_a)

            sv_t = sv_a + sv_b
            sol_t = np.linalg.solve(sig_a + sig_b + eye6, sv_t[:, :, None])[:, :, 0]
            T2_all[i0:i1] = np.einsum("bi,bi->b", sv_t, sol_t)

        return dH5_a, T2_a, dH5_all, T2_all

    def sim_phases(rng, w_vec, fp, kind, kappa, sep=0.0, w1=0.5, M=16384):
        N = len(w_vec)
        pulsed = rng.random((M, N)) < (fp * w_vec[None, :])
        ph = rng.random((M, N))
        n_p = int(pulsed.sum())
        if kind == "single_true_fund":
            # True fundamental at F0 -> half-frequency phase flips randomly by 0 or 0.5
            p0 = rng.vonmises(0.0, kappa, size=n_p) / (2.0 * math.pi)
            flips = rng.integers(0, 2, size=n_p) * 0.5
            ph[pulsed] = (0.5 * p0 + flips) % 1.0
        elif kind == "double_true_half":
            choose = rng.random(n_p) < w1
            n1 = int(choose.sum())
            p_true = np.empty(n_p, dtype=np.float64)
            p_true[choose] = rng.vonmises(0.0, kappa, size=n1) / (2.0 * math.pi)
            p_true[~choose] = sep + rng.vonmises(0.0, kappa, size=n_p - n1) / (2.0 * math.pi)
            ph[pulsed] = p_true % 1.0
        return ph

    chi2_001 = float(chi2.isf(0.001, 6))
    grid = [
        (bg_key, fp, kap, 202612310 + gi)
        for gi, (bg_key, fp, kap) in enumerate([
            (bk, fpv, kp)
            for bk, fpv in [("bright_highlat", 0.92), ("bright_midlat", 0.90)]
            for kp in (8.0, 14.0, 25.0)
        ])
    ]

    def run_one_block(item):
        bg_key, fp, kap, seed = item
        rng = np.random.default_rng(seed)
        bg_path = repo / BACKGROUNDS[bg_key]["file"]
        bg_tag = BACKGROUNDS[bg_key]["tag"]
        _, _, _, _, w, _, _, _ = bpi.load_bary_bin(bg_path)
        w_ord = np.argsort(-w, kind="stable")
        idx920 = np.sort(w_ord[80:1000])
        idx_even500 = np.sort(w_ord[1000::2])
        idx1420 = np.r_[idx920, idx_even500]
        w1420 = w[idx1420]

        # Simulate both null members (1pk true fundamental AND exact symmetric 0.50) + asymmetric alts
        specs = [
            ("1pk_null_control", "single_true_fund", 0.0, 0.5),
            ("sep_0.50_w0.50",   "double_true_half", 0.50, 0.50),
            ("sep_0.47_w0.52",   "double_true_half", 0.47, 0.52),
            ("sep_0.48_w0.52",   "double_true_half", 0.48, 0.52),
            ("sep_0.49_w0.52",   "double_true_half", 0.49, 0.52),
        ]
        res_map = {}
        for cond, kind, sep, w1 in specs:
            ph = sim_phases(rng, w1420, fp, kind, kap, sep=sep, w1=w1, M=n_draws)
            res_map[cond] = eval_pair(ph, w1420)

        # Single-peak null 99.9% quantiles & composite null max(q99.9(1pk), q99.9(0.50))
        dH_1pk_920, T2_1pk_920, dH_1pk_1420, T2_1pk_1420 = res_map["1pk_null_control"]
        dH_050_920, T2_050_920, dH_050_1420, T2_050_1420 = res_map["sep_0.50_w0.50"]

        tau_dH_1pk_1420 = float(np.quantile(dH_1pk_1420, 0.999))
        tau_dH_comp_920 = max(float(np.quantile(dH_1pk_920, 0.999)), float(np.quantile(dH_050_920, 0.999)))
        tau_dH_comp_1420 = max(tau_dH_1pk_1420, float(np.quantile(dH_050_1420, 0.999)))
        tau_T2_comp_920 = max(float(np.quantile(T2_1pk_920, 0.999)), float(np.quantile(T2_050_920, 0.999)))
        tau_T2_comp_1420 = max(float(np.quantile(T2_1pk_1420, 0.999)), float(np.quantile(T2_050_1420, 0.999)))

        out_rows = []
        for cond in ("1pk_null_control", "sep_0.47_w0.52", "sep_0.48_w0.52", "sep_0.49_w0.52", "sep_0.50_w0.50"):
            dH_920, T2_920, dH_1420, T2_1420 = res_map[cond]
            out_rows.append({
                "bg_tag": bg_tag, "kappa": kap, "condition": cond,
                "n_draws": n_draws,
                "nom_dH5_920_rate": float(np.mean(dH_920 > 0.0)),
                "nom_dH5_1420_rate": float(np.mean(dH_1420 > 0.0)),
                "nom_T2_920_rate": float(np.mean(T2_920 > chi2_001)),
                "nom_T2_1420_rate": float(np.mean(T2_1420 > chi2_001)),
                "tau_dH5_1pk_1420": round(tau_dH_1pk_1420, 4),
                "tau_dH5_comp_920": round(tau_dH_comp_920, 4),
                "tau_dH5_comp_1420": round(tau_dH_comp_1420, 4),
                "tau_T2_comp_920": round(tau_T2_comp_920, 4),
                "tau_T2_comp_1420": round(tau_T2_comp_1420, 4),
                "comp001_dH5_920_rate": float(np.mean(dH_920 > tau_dH_comp_920)),
                "comp001_dH5_1420_rate": float(np.mean(dH_1420 > tau_dH_comp_1420)),
                "comp001_T2_920_rate": float(np.mean(T2_920 > tau_T2_comp_920)),
                "comp001_T2_1420_rate": float(np.mean(T2_1420 > tau_T2_comp_1420)),
            })
        return out_rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for blk in ex.map(run_one_block, grid):
            rows.extend(blk)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"Saved matched-FPR calibration ({len(rows)} rows x {n_draws} draws) -> {out_csv}", flush=True)
    return rows


def summarize(records, args, bin_sha, elapsed_s):
    by_arm = {}
    for r in records:
        a = r["arm"]
        d = by_arm.setdefault(a, {
            "total": 0, "locked": 0, "raw_fundamental": 0, "raw_2F0": 0, "false_locks": 0,
            "h5_920_exact": 0, "h5_1420_exact": 0,
            "t2_920_exact": 0, "primary_t2_1420_exact": 0,
            "primary_false_halvings": 0, "confirm500_H_gt_15": 0,
        })
        d["total"] += 1
        if r["locked_on"]:
            d["locked"] += 1
        if r["fundamental_recovered"]:
            d["raw_fundamental"] += 1
        if r["harmonic_recovered"] == "2/1":
            d["raw_2F0"] += 1
        if r["false_lock"]:
            d["false_locks"] += 1
        if r.get("h5_920_resolved_exact"):
            d["h5_920_exact"] += 1
        if r.get("h5_1420_resolved_exact"):
            d["h5_1420_exact"] += 1
        if r.get("t2_920_resolved_exact"):
            d["t2_920_exact"] += 1
        if r.get("primary_resolved_exact"):
            d["primary_t2_1420_exact"] += 1
        if r.get("primary_false_halving"):
            d["primary_false_halvings"] += 1
        if r.get("confirm500_H5_at_primary", 0.0) >= 15.0:
            d["confirm500_H_gt_15"] += 1

    return {
        "benchmark": "fermi_prospective_odd_spin_v1",
        "protocol": {
            "primary_split": "pooled1420 = scoring920 U lower_even500 (0-based ranks 1000,1002,...,1998)",
            "reserved_confirmation_split": "confirm_odd500 (0-based ranks 1001,1003,...,1999; NEVER touched by discovery or primary spin-ID)",
            "primary_statistic": "rank-aware SVD conditional covariance-whitened T^2_odd (m=1,3,5) via check_odd_spin.odd_probability",
            "primary_decision_rule": f"halve spin iff conditional sign_mc_p < {PRIMARY_ALPHA} ({args.sign_draws} Rademacher draws)",
            "secondary_splits_note": "scoring920 and pooled1920 are logged for diagnostic reference only and never used in primary decisions.",
        },
        "config": {
            "trials_max": args.trials,
            "h_thresh": args.h_thresh,
            "heldout": True,
            "sign_draws": args.sign_draws,
            "primary_alpha": PRIMARY_ALPHA,
            "binary_sha256": bin_sha,
            "numpy_version": np.__version__,
            "gpu_count": max(1, args.gpus),
            "prefetch": args.prefetch,
            "gpu": records[0]["gpu"] if records else "",
        },
        "total_cases": len(records),
        "locked_cases": sum(1 for r in records if r["locked_on"]),
        "false_locks": sum(1 for r in records if r["false_lock"]),
        "max_gpu_cpu_H_diff": max((r["gpu_cpu_H_diff"] for r in records), default=0.0),
        "elapsed_s": round(elapsed_s, 1),
        "by_arm": by_arm,
        "cases": records,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="./fermi-lattice-gpu")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--h-thresh", type=float, default=75.0)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--sign-draws", type=int, default=PRIMARY_DRAWS)
    ap.add_argument("--out-json", default="results/prospective_odd_spin_benchmark.json")
    ap.add_argument("--matched-fpr-only", action="store_true",
                    help="Run only the fixed-timing matched-FPR calibration CSV (CPU only)")
    ap.add_argument("--fpr-draws", type=int, default=16384)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    if args.matched_fpr_only:
        run_matched_fpr_calibration(repo, n_draws=args.fpr_draws)
        return

    bin_exe = Path(args.binary)
    if not bin_exe.is_absolute():
        bin_exe = repo / bin_exe
    bin_sha = hashlib.sha256(bin_exe.read_bytes()).hexdigest()

    cases = build_cases()
    n_gpus = max(1, args.gpus)
    print(f"=== fermi-lattice-gpu Prospective Blind Odd-Harmonic Spin-ID Suite ({len(cases)} cases, {args.trials} trials max, {n_gpus} GPUs) ===", flush=True)

    t_all0 = time.monotonic()
    records = [None] * len(cases)
    lock = threading.Lock()
    done_cnt = [0]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        prepared = []
        for idx, case in enumerate(cases, 1):
            bg_path = repo / BACKGROUNDS[case["bg_key"]]["file"]
            inj_bin = td_path / f"{case['case_id']}.bin"
            truth = bpc.inject_case(bg_path, case, inj_bin)
            prepared.append((idx, case, inj_bin, truth))

        q_idx = [0]

        def worker(gpu_id: int):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            while True:
                with lock:
                    if q_idx[0] >= len(prepared):
                        return
                    idx, case, inj_bin, truth = prepared[q_idx[0]]
                    q_idx[0] += 1

                out_j = td_path / f"{case['case_id']}.json"
                cmd = [
                    str(bin_exe),
                    "--input", str(inj_bin),
                    "--trials", str(args.trials),
                    "--seed", str(case["search_seed"]),
                    "--db-size", str(case["db_size"]),
                    "--heldout",
                    "--sigma-f", str(case["sigma_f"]),
                    "--sigma-fdot", f"{case['sigma_fdot']:.6e}",
                    "--sigma-pos", str(case["sigma_pos"]),
                    "--h-thresh", str(args.h_thresh),
                    "--prefetch", str(args.prefetch),
                    "--out-json", str(out_j),
                ]
                t0 = time.monotonic()
                subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                wall_s = time.monotonic() - t0
                res = json.loads(out_j.read_text())

                n, a0, d0, ep, w, mjd, S, inj_sha = bpi.load_bary_bin(inj_bin)
                w_ord = np.argsort(-w, kind="stable")
                top1k = np.sort(w_ord[:1000])
                lower1k_ranked = w_ord[1000:]
                # Disjoint stratified even/odd lower splits (fixed a priori by rank alone)
                lower_even500 = np.sort(lower1k_ranked[0::2])
                confirm_odd500 = np.sort(lower1k_ranked[1::2])
                assert len(set(lower_even500) & set(confirm_odd500)) == 0
                assert len(set(top1k) & set(lower_even500)) == 0
                assert len(set(top1k) & set(confirm_odd500)) == 0

                sub = res["best_subset"]
                excl = set(sub)
                if (not res.get("heldout") or res.get("hstat_n") != 1000 or
                        res.get("pool_n") != 120 or len(sub) != 80 or len(excl) != 80 or
                        min(sub) < 0 or max(sub) >= 1000 or
                        not set(top1k[sub]).issubset(set(w_ord[:120]))):
                    raise ValueError(f"Invalid photon subset for {case['case_id']}")
                use920 = np.array([top1k[i] for i in range(1000) if i not in excl], dtype=np.int64)
                pooled1420 = np.r_[use920, lower_even500]
                pooled1920 = np.r_[use920, np.sort(lower1k_ranked)]

                p_gpu = res["p_vec"]
                p_f72 = res["p_f72"]
                ph_rep = bpi.eval_phases_decimal(p_gpu, S, p_f72=p_f72, divisor=1)
                ph_half = bpi.eval_phases_decimal(p_gpu, S, p_f72=p_f72, divisor=2)
                ph_true = bpi.eval_phases_decimal(truth["p_true"], S)

                cpu_h920 = bpi.eval_h5(ph_rep[use920], w[use920])[0]
                half_h920 = bpi.eval_h5(ph_half[use920], w[use920])[0]
                rep_h1420 = bpi.eval_h5(ph_rep[pooled1420], w[pooled1420])[0]
                half_h1420 = bpi.eval_h5(ph_half[pooled1420], w[pooled1420])[0]
                rep_h_conf500 = bpi.eval_h5(ph_rep[confirm_odd500], w[confirm_odd500])[0]
                half_h_conf500 = bpi.eval_h5(ph_half[confirm_odd500], w[confirm_odd500])[0]
                true_h920 = bpi.eval_h5(ph_true[use920], w[use920])[0]
                true_h_conf500 = bpi.eval_h5(ph_true[confirm_odd500], w[confirm_odd500])[0]

                locked = bool(res["locked_on"])
                f0_rec = res["F0"]
                f0_true = case["F0"]
                df0_raw = abs(f0_rec - f0_true)
                fundamental_match = locked and (df0_raw < 1e-4)
                harmonic_ratio = None
                if locked and not fundamental_match:
                    for num, den in [(2, 1), (3, 1), (1, 2), (1, 3)]:
                        if abs(f0_rec - f0_true * num / den) < 2e-4:
                            harmonic_ratio = f"{num}/{den}"
                            break
                false_lock = locked and (not fundamental_match and harmonic_ratio is None)

                # Estimate conditional sign-flip tails for T^2_odd across all 4 regions on locked detections
                odd_diag = {}
                if locked:
                    seed_base = PRIMARY_BASE_SEED + idx * 10
                    for j, (rname, rids) in enumerate([
                        ("scoring920", use920),
                        ("pooled1420", pooled1420),
                        ("confirm500", confirm_odd500),
                        ("pooled1920_exploratory", pooled1920),
                    ]):
                        odd_diag[rname] = cos_diag.odd_probability(
                            ph_half[rids], w[rids], draws=args.sign_draws, seed=seed_base + j
                        )

                # Decisions (strictly pre-registered primary = pooled1420 sign_mc_p < 0.001)
                if locked:
                    prim_halve = bool(odd_diag["pooled1420"]["sign_mc_p"] < PRIMARY_ALPHA)
                    prim_div = 2 if prim_halve else 1
                    prim_f0 = f0_rec / prim_div
                    prim_exact = bool(abs(prim_f0 - f0_true) < 1e-4)
                    prim_false_halve = bool(fundamental_match and prim_halve)

                    t2_920_div = 2 if (odd_diag["scoring920"]["sign_mc_p"] < PRIMARY_ALPHA) else 1
                    t2_920_exact = bool(abs(f0_rec / t2_920_div - f0_true) < 1e-4)

                    h5_920_div = 2 if (half_h920 > cpu_h920) else 1
                    h5_920_exact = bool(abs(f0_rec / h5_920_div - f0_true) < 1e-4)

                    h5_1420_div = 2 if (half_h1420 > rep_h1420) else 1
                    h5_1420_exact = bool(abs(f0_rec / h5_1420_div - f0_true) < 1e-4)

                    conf_h5_at_prim = half_h_conf500 if prim_div == 2 else rep_h_conf500
                    conf_t2_p = odd_diag["confirm500"]["sign_mc_p"]
                    conf_h5_pref_div = 2 if (half_h_conf500 > rep_h_conf500) else 1

                    # Real blind timing error measured at the true harmonic branch
                    div_true = 2 if (harmonic_ratio == "2/1") else 1
                    f0_err_hz = abs(f0_rec / div_true - f0_true)
                    f1_err_hz_s = abs(res["F1"] / div_true - case["F1"])
                    d_ra_arcsec = (res["RA_hr"] - truth["ra_true_hr"]) * 15.0 * 3600.0 * math.cos(math.radians(truth["dec_true_deg"]))
                    d_dec_arcsec = (res["DEC_deg"] - truth["dec_true_deg"]) * 3600.0
                    sky_err_arcsec = math.hypot(d_ra_arcsec, d_dec_arcsec)
                    ph_cmp = ph_half[pooled1420] if div_true == 2 else ph_rep[pooled1420]
                    phase_rms_err = circular_phase_rms(ph_cmp, ph_true[pooled1420])
                else:
                    prim_halve = False; prim_div = None; prim_f0 = None
                    prim_exact = False; prim_false_halve = False
                    t2_920_div = None; t2_920_exact = False
                    h5_920_div = None; h5_920_exact = False
                    h5_1420_div = None; h5_1420_exact = False
                    conf_h5_at_prim = 0.0; conf_t2_p = None; conf_h5_pref_div = None
                    f0_err_hz = None; f1_err_hz_s = None; sky_err_arcsec = None; phase_rms_err = None

                rec = {
                    **case,
                    **truth,
                    "w2_lower_even500": round(float(np.sum(w[lower_even500] ** 2)), 4),
                    "w2_confirm_odd500": round(float(np.sum(w[confirm_odd500] ** 2)), 4),
                    "best_seed": res["best_seed"],
                    "injected_sha256": inj_sha,
                    "gpu": res["gpu"],
                    "trials_max": args.trials,
                    "trials_run": res["trials_run"],
                    "wall_s": round(wall_s, 2),
                    "avg_sieve_ms": res["avg_sieve_ms"],
                    "locked_on": locked,
                    "fundamental_recovered": fundamental_match,
                    "harmonic_recovered": harmonic_ratio,
                    "false_lock": false_lock,
                    "gpu_best_H": res["best_H"],
                    "cpu_best_H": round(cpu_h920, 6),
                    "gpu_cpu_H_diff": round(abs(res["best_H"] - cpu_h920), 6),
                    "true_H5_same920": round(true_h920, 4),
                    "true_H5_confirm500": round(true_h_conf500, 4),
                    "half_H5_same920": round(half_h920, 4),
                    "rep_H5_pooled1420": round(rep_h1420, 4),
                    "half_H5_pooled1420": round(half_h1420, 4),
                    "confirm500_H5_rep": round(rep_h_conf500, 4),
                    "confirm500_H5_half": round(half_h_conf500, 4),
                    "confirm500_H5_at_primary": round(conf_h5_at_prim, 4),
                    "confirm500_t2_sign_p": conf_t2_p,
                    "confirm500_h5_pref_div": conf_h5_pref_div,
                    "primary_t2_1420_halve": prim_halve,
                    "primary_divisor": prim_div,
                    "primary_resolved_F0": prim_f0,
                    "primary_resolved_exact": prim_exact,
                    "primary_false_halving": prim_false_halve,
                    "t2_920_divisor": t2_920_div,
                    "t2_920_resolved_exact": t2_920_exact,
                    "h5_920_divisor": h5_920_div,
                    "h5_920_resolved_exact": h5_920_exact,
                    "h5_1420_divisor": h5_1420_div,
                    "h5_1420_resolved_exact": h5_1420_exact,
                    "blind_F0_err_hz": f0_err_hz,
                    "blind_F1_err_hz_s": f1_err_hz_s,
                    "blind_sky_err_arcsec": sky_err_arcsec,
                    "blind_phase_rms_err_cycles": round(phase_rms_err, 6) if phase_rms_err is not None else None,
                    "odd_diagnostics": odd_diag,
                    "best_m": res["best_m"],
                    "best_norm": res["best_norm"],
                    "rec_F0": f0_rec,
                    "rec_F1": res["F1"],
                    "rec_RA_hr": res["RA_hr"],
                    "rec_DEC_deg": res["DEC_deg"],
                    "p_vec": p_gpu,
                    "p_f72": p_f72,
                    "H_branches": res["H_branches"],
                    "harmonics_re": res["harmonics_re"],
                    "harmonics_im": res["harmonics_im"],
                    "best_subset": sub,
                }

                if not locked:
                    st = "MISS"
                elif false_lock:
                    st = "FALSE"
                elif case["arm"] == "E_2pk_exactsym_050":
                    st = "SYM_FLAG" if prim_halve else "SYM_OK"
                elif prim_false_halve:
                    st = "FALSE_HLV"
                elif prim_exact:
                    st = "2F0->EXACT" if harmonic_ratio == "2/1" else "F0_OK"
                else:
                    st = f"UNRES({harmonic_ratio or '1x'})"

                p1420_str = f"p1420={odd_diag['pooled1420']['sign_mc_p']:.5f}" if locked else "p1420=---"
                with lock:
                    records[idx - 1] = rec
                    done_cnt[0] += 1
                    print(f"[{done_cnt[0]:2d}/{len(cases)} GPU{gpu_id}] {case['case_id']:22s} | tr={res['trials_run']:3d} | "
                          f"H={res['best_H']:6.1f} conf500={conf_h5_at_prim:5.1f} | {p1420_str} | {st:10s} ({wall_s:4.1f}s)",
                          flush=True)
                    comp = [r for r in records if r is not None]
                    out_file = repo / args.out_json
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_text(json.dumps(summarize(comp, args, bin_sha, time.monotonic() - t_all0), indent=2) + "\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(worker, g) for g in range(n_gpus)]
            for f in futs:
                f.result()

    elapsed = time.monotonic() - t_all0
    out_file = repo / args.out_json
    out_file.write_text(json.dumps(summarize(records, args, bin_sha, elapsed), indent=2) + "\n")
    print(f"\nSaved prospective blind spin-ID benchmark -> {out_file} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
