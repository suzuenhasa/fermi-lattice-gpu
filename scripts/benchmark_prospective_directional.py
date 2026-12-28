#!/usr/bin/env python3
"""
benchmark_prospective_directional.py — Pre-Registered Prospective End-to-End Blind GPU
Validation of the Frozen 2-Stage Spin-Identification & Directional Holdout Pipeline (v2).

Protocol frozen PRIOR to executing any blind search:
  1. Disjoint 4-way photon partition fixed a priori from photon weight rank (2,000 photons):
       - pool_excl80    : 80 photons chosen by the winning lattice trial from top 120.
       - scoring920     : remaining 920 of top 1,000 -> blind discovery score (H_5 >= 75).
       - lower_even500  : 1-based ranks 1001, 1003, ..., 1999 (0-based 1000, 1002, ..., 1998).
       - confirm_odd500 : 1-based ranks 1002, 1004, ..., 2000 (0-based 1001, 1003, ..., 1999).
                          STRICTLY RESERVED: never enters discovery, Stage 1, or timing fit.
  2. Stage 1 — Frozen Primary Spin-ID Rule (unchanged from v1):
       - Compute rank-aware T^2_odd (m = 1, 3, 5) on pooled1420 = scoring920 U lower_even500
         using unwrapped half-frequency phases from the winning 3-limb f72 solution (divisor = 2).
       - Halve reported spin iff conditional Rademacher sign_mc_p < 0.001 (262,144 draws).
  3. Stage 2 — Frozen Independent Directional Confirmation (applied blindly to EVERY Stage-1
     primary halving without reference to injection truth):
       - Using the EXACT SAME frozen 3-limb f72 timing model and shared phase origin, fit
         beta = (X_train^T X_train)^+ X_train^T 1 on pooled1420 (train), project confirm_odd500
         onto v = X_holdout @ beta / ||X_holdout @ beta||_2, and test Z = sum(v) one-sided
         via 262,144 Rademacher sign flips (scripts/check_directional_spin.py).
       - Report BOTH per-candidate confirmation (dir_p < 0.001) AND family-wise Holm-Bonferroni
         correction across ALL Stage-1 primary halvings (dir_p_holm < 0.05 and < 0.01).
       - Also record paired 6-DOF omnibus T^2_odd on the exact same confirm_odd500 (omni_p and
         omni_p_holm) for direct head-to-head comparison, plus exploratory control diagnostics on
         locked non-halved controls (excluded from the Stage-2 Holm family).
  4. Outcome Reporting (4 strictly data-defined categories, then scored against truth):
       - no_lock                       : gpu_best_H < 75
       - locked_unhalved               : locked, Stage 1 sign_mc_p >= 0.001
       - primary_halved_unconfirmed    : locked, Stage 1 sign_mc_p < 0.001, Stage 2 dir_p >= 0.001
       - independently_supported_spin  : locked, Stage 1 sign_mc_p < 0.001, Stage 2 dir_p < 0.001

48 fresh blind GPU injections (RNG seed 20261231, search seeds >= 500,000, strictly disjoint
from all prior suites):
  - Arm A  (12): 1-Peak true-fundamental controls (4 real backgrounds x kappa = 8, 14, 25)
  - Arm B  ( 4): Asymmetric two-pole (sep = 0.45, 55/45) across 3 bgs & 2 widths
  - Arm C1 ( 4): Transition two-pole (sep = 0.47, 52/48) across 2 bgs & 3 widths
  - Arm C2 (16): Near-symmetric two-pole (sep = 0.48, 52/48) on J1639 & J1814 x kappa = 8, 14, 25
  - Arm D  ( 6): Extreme near-symmetric (sep = 0.49, 52/48) on J1639 & J1814 x kappa = 14, 25
  - Arm E  ( 6): Exact-symmetric null controls (sep = 0.50, 50/50) on J1639 & J1814 x kappa = 8, 14, 25
"""

import argparse
import concurrent.futures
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi
import benchmark_paired_calibration as bpc
import benchmark_prospective_odd_spin as bpo
import check_odd_spin as cos_diag
import check_directional_spin as cds_diag


BACKGROUNDS = bpi.BACKGROUNDS
STAGE1_ALPHA = 0.001
STAGE2_ALPHA = 0.001
SIGN_DRAWS = 262144
BASE_SEED = 202612310


def build_cases():
    rng = np.random.default_rng(20261231)
    cases = []
    s_counter = 0

    def next_seed():
        nonlocal s_counter
        s_counter += 1
        return 500000 + s_counter * 1000

    short_bg = {
        "bright_midlat":  "J1639",
        "bright_highlat": "J1814",
        "median_highlat": "J1526",
        "faint_highlat":  "J0131",
    }

    def add(arm, cid, bg_key, fp, plbl, pspec, kappa_tag, sep_tag):
        f0 = float(rng.uniform(42.0, 318.0))
        f1 = -float(10.0 ** rng.uniform(-15.5, -14.2))
        off_arcmin = float(rng.uniform(0.6, 2.3))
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
            "realization_seed": int(rng.integers(100000000, 999999999)),
            "search_seed": next_seed(),
            "sigma_f": 350.0,
            "sigma_fdot": 1.0e-14,
            "sigma_pos": 0.06,
            "db_size": 65536,
        })

    # Arm A (12): Single-peak true-fundamental controls across 4 real bgs x 3 widths (k=8, 14, 25)
    fp_1pk = {
        "bright_midlat":  0.90,
        "bright_highlat": 0.92,
        "median_highlat": 0.95,
        "faint_highlat":  0.97,
    }
    for bg_key in ("bright_midlat", "bright_highlat", "median_highlat", "faint_highlat"):
        for kap in (8.0, 14.0, 25.0):
            fp = min(0.98, fp_1pk[bg_key] + (0.02 if kap == 8.0 else 0.0))
            add("A_1pk_control", f"D2_1pk_{short_bg[bg_key]}_k{int(kap)}",
                bg_key, fp, f"single_k{int(kap)}", {"kind": "single", "kappa": kap}, kap, None)

    # Arm B (4): Asymmetric two-pole (sep = 0.45, 55/45)
    for bg_key, kap, fp in [
        ("bright_midlat",  14.0, 0.92),
        ("bright_highlat",  8.0, 0.95),
        ("bright_highlat", 14.0, 0.94),
        ("median_highlat", 14.0, 0.97),
    ]:
        add("B_2pk_asym_045", f"D2_045_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_045_55_k{int(kap)}",
            {"kind": "double", "sep": 0.45, "w1": 0.55, "k1": kap, "k2": kap}, kap, 0.45)

    # Arm C1 (4): Transition two-pole (sep = 0.47, 52/48)
    for bg_key, kap, fp in [
        ("bright_midlat",   8.0, 0.93),
        ("bright_midlat",  14.0, 0.92),
        ("bright_highlat", 14.0, 0.94),
        ("bright_highlat", 25.0, 0.94),
    ]:
        add("C1_2pk_nearsym_047", f"D2_047_{short_bg[bg_key]}_k{int(kap)}",
            bg_key, fp, f"double_047_52_k{int(kap)}",
            {"kind": "double", "sep": 0.47, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.47)

    # Arm C2 (16): Near-symmetric two-pole (sep = 0.48, 52/48) — 8 on J1639 + 8 on J1814
    for bg_key, fp_base in [("bright_midlat", 0.92), ("bright_highlat", 0.94)]:
        for kap, reps in [(8.0, 2), (14.0, 3), (25.0, 3)]:
            for rep in range(1, reps + 1):
                fp = min(0.96, fp_base + (0.01 if kap == 8.0 else 0.0))
                add("C2_2pk_nearsym_048", f"D2_048_{short_bg[bg_key]}_k{int(kap)}_r{rep}",
                    bg_key, fp, f"double_048_52_k{int(kap)}",
                    {"kind": "double", "sep": 0.48, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.48)

    # Arm D (6): Extreme near-symmetric (sep = 0.49, 52/48)
    for bg_key, kap, reps, fp in [
        ("bright_midlat",  14.0, 2, 0.92),
        ("bright_midlat",  25.0, 2, 0.92),
        ("bright_highlat", 14.0, 1, 0.94),
        ("bright_highlat", 25.0, 1, 0.94),
    ]:
        for rep in range(1, reps + 1):
            add("D_2pk_nearsym_049", f"D2_049_{short_bg[bg_key]}_k{int(kap)}_r{rep}",
                bg_key, fp, f"double_049_52_k{int(kap)}",
                {"kind": "double", "sep": 0.49, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.49)

    # Arm E (6): Exact-symmetric null controls (sep = 0.50, 50/50)
    for bg_key, fp in [("bright_midlat", 0.92), ("bright_highlat", 0.94)]:
        for kap in (8.0, 14.0, 25.0):
            add("E_2pk_exactsym_050", f"D2_050_{short_bg[bg_key]}_k{int(kap)}",
                bg_key, fp, f"double_050_50_k{int(kap)}",
                {"kind": "double", "sep": 0.50, "w1": 0.50, "k1": kap, "k2": kap}, kap, 0.50)

    assert len(cases) == 48
    return cases


def apply_stage2_family_correction(records: list):
    """
    Apply Holm-Bonferroni correction strictly across ALL Stage-1 primary halvings
    (without peeking at truth) and assign each case its 4-category outcome label.
    """
    halved_idxs = [i for i, r in enumerate(records) if r is not None and r["locked_on"] and r["stage1_halve"]]
    dir_ps = [records[i]["stage2_directional"]["dir_p"] for i in halved_idxs]
    omni_ps = [records[i]["odd_diagnostics"]["confirm500"]["sign_mc_p"] for i in halved_idxs]
    dir_holm = cds_diag.holm_bonferroni(dir_ps)
    omni_holm = cds_diag.holm_bonferroni(omni_ps)

    holm_map = {idx: (dh, oh) for idx, dh, oh in zip(halved_idxs, dir_holm, omni_holm)}

    for i, r in enumerate(records):
        if r is None:
            continue
        if not r["locked_on"]:
            r["stage2_applied"] = False
            r["stage2_dir_p_holm"] = None
            r["stage2_omni_p_holm"] = None
            r["stage2_dir_confirmed_001"] = False
            r["stage2_dir_confirmed_holm05"] = False
            r["stage2_dir_confirmed_holm01"] = False
            r["stage2_omni_confirmed_001"] = False
            r["stage2_omni_confirmed_holm05"] = False
            r["outcome_category"] = "no_lock"
        elif not r["stage1_halve"]:
            r["stage2_applied"] = False
            r["stage2_dir_p_holm"] = None
            r["stage2_omni_p_holm"] = None
            r["stage2_dir_confirmed_001"] = False
            r["stage2_dir_confirmed_holm05"] = False
            r["stage2_dir_confirmed_holm01"] = False
            r["stage2_omni_confirmed_001"] = False
            r["stage2_omni_confirmed_holm05"] = False
            r["outcome_category"] = "locked_unhalved"
        else:
            dh, oh = holm_map[i]
            dp = r["stage2_directional"]["dir_p"]
            op = r["odd_diagnostics"]["confirm500"]["sign_mc_p"]
            r["stage2_applied"] = True
            r["stage2_dir_p_holm"] = dh
            r["stage2_omni_p_holm"] = oh
            r["stage2_dir_confirmed_001"] = bool(dp < STAGE2_ALPHA)
            r["stage2_dir_confirmed_holm05"] = bool(dh < 0.05)
            r["stage2_dir_confirmed_holm01"] = bool(dh < 0.01)
            r["stage2_omni_confirmed_001"] = bool(op < STAGE2_ALPHA)
            r["stage2_omni_confirmed_holm05"] = bool(oh < 0.05)
            r["outcome_category"] = (
                "independently_supported_spin" if dp < STAGE2_ALPHA else "primary_halved_unconfirmed"
            )


def summarize(records, args, bin_sha, elapsed_s):
    comp = [r for r in records if r is not None]
    apply_stage2_family_correction(comp)

    by_arm = {}
    for r in comp:
        a = r["arm"]
        d = by_arm.setdefault(a, {
            "total": 0, "no_lock": 0, "locked": 0,
            "raw_fundamental": 0, "raw_2F0": 0, "false_locks": 0,
            "h5_1420_exact": 0, "stage1_exact": 0, "stage1_halved": 0,
            "stage1_false_halvings": 0,
            "stage2_dir_001": 0, "stage2_dir_holm05": 0, "stage2_dir_holm01": 0,
            "stage2_omni_001": 0, "stage2_omni_holm05": 0,
        })
        d["total"] += 1
        if not r["locked_on"]:
            d["no_lock"] += 1
            continue
        d["locked"] += 1
        if r["fundamental_recovered"]:
            d["raw_fundamental"] += 1
        if r["harmonic_recovered"] == "2/1":
            d["raw_2F0"] += 1
        if r["false_lock"]:
            d["false_locks"] += 1
        if r["h5_1420_resolved_exact"]:
            d["h5_1420_exact"] += 1
        if r["stage1_resolved_exact"]:
            d["stage1_exact"] += 1
        if r["stage1_halve"]:
            d["stage1_halved"] += 1
        if r["stage1_false_halving"]:
            d["stage1_false_halvings"] += 1
        if r["stage2_dir_confirmed_001"]:
            d["stage2_dir_001"] += 1
        if r["stage2_dir_confirmed_holm05"]:
            d["stage2_dir_holm05"] += 1
        if r["stage2_dir_confirmed_holm01"]:
            d["stage2_dir_holm01"] += 1
        if r["stage2_omni_confirmed_001"]:
            d["stage2_omni_001"] += 1
        if r["stage2_omni_confirmed_holm05"]:
            d["stage2_omni_holm05"] += 1

    cat_counts = {}
    for r in comp:
        c = r["outcome_category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1

    return {
        "benchmark": "fermi_prospective_2stage_directional_v2",
        "protocol": {
            "partition_1based": "pool_excl80 (80 of top 120) | scoring920 (rest of top 1000) | lower_even500 (ranks 1001,1003..1999) | confirm_odd500 (ranks 1002,1004..2000)",
            "stage1_rule": f"Frozen pooled1420 (scoring920 U lower_even500) rank-aware T^2_odd; halve iff sign_mc_p < {STAGE1_ALPHA} ({args.sign_draws} draws)",
            "stage2_rule": f"Applied blindly to EVERY Stage-1 primary halving: 1-DOF directional projection beta=lstsq(X_1420,1), v=X_500@beta/||X_500@beta||, one-sided Z=sum(v) upper-tail Rademacher sign_p < {STAGE2_ALPHA} ({args.sign_draws} draws) + Holm-Bonferroni across all Stage-1 halvings",
            "phase_origin": "Single frozen winning 3-limb f72 timing solution (divisor=2, before wrapping) shared across pooled1420 and confirm_odd500; confirm_odd500 never enters discovery, Stage 1, or timing refinement",
            "comparator": "Paired 6-DOF omnibus T^2_odd on the identical confirm_odd500 split with identical Holm-Bonferroni family",
        },
        "config": {
            "trials_max": args.trials,
            "h_thresh": args.h_thresh,
            "heldout": True,
            "stage1_alpha": STAGE1_ALPHA,
            "stage2_alpha": STAGE2_ALPHA,
            "sign_draws": args.sign_draws,
            "binary_sha256": bin_sha,
            "numpy_version": np.__version__,
            "gpu_count": max(1, args.gpus),
            "prefetch": args.prefetch,
            "gpu": comp[0]["gpu"] if comp else "",
        },
        "total_cases": len(comp),
        "locked_cases": sum(1 for r in comp if r["locked_on"]),
        "false_locks": sum(1 for r in comp if r["false_lock"]),
        "stage1_primary_halvings": sum(1 for r in comp if r["locked_on"] and r["stage1_halve"]),
        "outcome_categories": cat_counts,
        "max_gpu_cpu_H_diff": max((r["gpu_cpu_H_diff"] for r in comp), default=0.0),
        "elapsed_s": round(elapsed_s, 1),
        "by_arm": by_arm,
        "cases": comp,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="./fermi-lattice-gpu")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--h-thresh", type=float, default=75.0)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--sign-draws", type=int, default=SIGN_DRAWS)
    ap.add_argument("--out-json", default="results/prospective_directional_v2_benchmark.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    bin_exe = Path(args.binary)
    if not bin_exe.is_absolute():
        bin_exe = repo / bin_exe
    bin_sha = hashlib.sha256(bin_exe.read_bytes()).hexdigest()

    cases = build_cases()
    n_gpus = max(1, args.gpus)
    print(f"=== fermi-lattice-gpu Prospective 2-Stage Directional Validation ({len(cases)} cases, {args.trials} trials max, {n_gpus} GPUs) ===", flush=True)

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

                locked = bool(res["locked_on"])
                f0_rec = res["F0"]
                f0_true = case["F0"]
                fundamental_match = locked and (abs(f0_rec - f0_true) < 1e-4)
                harmonic_ratio = None
                if locked and not fundamental_match:
                    for num, den in [(2, 1), (3, 1), (1, 2), (1, 3)]:
                        if abs(f0_rec - f0_true * num / den) < 2e-4:
                            harmonic_ratio = f"{num}/{den}"
                            break
                false_lock = locked and (not fundamental_match and harmonic_ratio is None)

                odd_diag = {}
                dir_diag = {}
                if locked:
                    seed_base = BASE_SEED + idx * 10
                    for j, (rname, rids) in enumerate([
                        ("scoring920", use920),
                        ("pooled1420", pooled1420),
                        ("confirm500", confirm_odd500),
                    ]):
                        odd_diag[rname] = cos_diag.odd_probability(
                            ph_half[rids], w[rids], draws=args.sign_draws, seed=seed_base + j
                        )
                    # Pre-registered Stage-2 1-DOF directional projection (pooled1420 -> confirm_odd500)
                    # Evaluated on all locks (used formally ONLY for Stage-1 halvings; logged as null
                    # calibration diagnostic on non-halved controls)
                    v_dir, beta_dir, tr_rank = cds_diag.predict_direction(ph_half, w, pooled1420, confirm_odd500)
                    dir_diag = cds_diag.directional_sign_test(v_dir, draws=args.sign_draws, seed=seed_base + 5)
                    dir_diag["train_rank"] = tr_rank
                    dir_diag["beta"] = [round(float(x), 10) for x in beta_dir]

                    s1_halve = bool(odd_diag["pooled1420"]["sign_mc_p"] < STAGE1_ALPHA)
                    s1_div = 2 if s1_halve else 1
                    s1_f0 = f0_rec / s1_div
                    s1_exact = bool(abs(s1_f0 - f0_true) < 1e-4)
                    s1_false_halve = bool(fundamental_match and s1_halve)

                    h5_920_div = 2 if (half_h920 > cpu_h920) else 1
                    h5_920_exact = bool(abs(f0_rec / h5_920_div - f0_true) < 1e-4)
                    h5_1420_div = 2 if (half_h1420 > rep_h1420) else 1
                    h5_1420_exact = bool(abs(f0_rec / h5_1420_div - f0_true) < 1e-4)
                    t2_920_div = 2 if (odd_diag["scoring920"]["sign_mc_p"] < STAGE1_ALPHA) else 1
                    t2_920_exact = bool(abs(f0_rec / t2_920_div - f0_true) < 1e-4)

                    div_true = 2 if (harmonic_ratio == "2/1") else 1
                    f0_err_true_harm = abs(f0_rec / div_true - f0_true)
                    f0_err_primary = abs(s1_f0 - f0_true)
                    d_ra_arcsec = (res["RA_hr"] - truth["ra_true_hr"]) * 15.0 * 3600.0 * math.cos(math.radians(truth["dec_true_deg"]))
                    d_dec_arcsec = (res["DEC_deg"] - truth["dec_true_deg"]) * 3600.0
                    sky_err_arcsec = math.hypot(d_ra_arcsec, d_dec_arcsec)
                    ph_cmp = ph_half[pooled1420] if div_true == 2 else ph_rep[pooled1420]
                    phase_rms_err = bpo.circular_phase_rms(ph_cmp, ph_true[pooled1420])
                else:
                    s1_halve = False; s1_div = None; s1_f0 = None
                    s1_exact = False; s1_false_halve = False
                    h5_920_div = None; h5_920_exact = False
                    h5_1420_div = None; h5_1420_exact = False
                    t2_920_div = None; t2_920_exact = False
                    f0_err_true_harm = None; f0_err_primary = None
                    sky_err_arcsec = None; phase_rms_err = None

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
                    "half_H5_same920": round(half_h920, 4),
                    "rep_H5_pooled1420": round(rep_h1420, 4),
                    "half_H5_pooled1420": round(half_h1420, 4),
                    "confirm500_H5_rep": round(rep_h_conf500, 4),
                    "confirm500_H5_half": round(half_h_conf500, 4),
                    "stage1_halve": s1_halve,
                    "stage1_divisor": s1_div,
                    "stage1_resolved_F0": s1_f0,
                    "stage1_resolved_exact": s1_exact,
                    "stage1_false_halving": s1_false_halve,
                    "t2_920_divisor": t2_920_div,
                    "t2_920_resolved_exact": t2_920_exact,
                    "h5_920_divisor": h5_920_div,
                    "h5_920_resolved_exact": h5_920_exact,
                    "h5_1420_divisor": h5_1420_div,
                    "h5_1420_resolved_exact": h5_1420_exact,
                    "blind_F0_err_true_harm_hz": f0_err_true_harm,
                    "blind_F0_err_primary_hz": f0_err_primary,
                    "blind_sky_err_arcsec": sky_err_arcsec,
                    "blind_phase_rms_err_cycles": round(phase_rms_err, 6) if phase_rms_err is not None else None,
                    "odd_diagnostics": odd_diag,
                    "stage2_directional": dir_diag,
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
                    st = "NO_LOCK"
                elif s1_halve:
                    dp = dir_diag["dir_p"]
                    op = odd_diag["confirm500"]["sign_mc_p"]
                    st = f"SUPP(d={dp:.4g},o={op:.4g})" if dp < STAGE2_ALPHA else f"HLV(d={dp:.4g},o={op:.4g})"
                else:
                    st = "UNHLV_1x" if fundamental_match else f"UNHLV({harmonic_ratio})"

                with lock:
                    records[idx - 1] = rec
                    done_cnt[0] += 1
                    print(f"[{done_cnt[0]:2d}/{len(cases)} GPU{gpu_id}] {case['case_id']:22s} | tr={res['trials_run']:3d} | "
                          f"H={res['best_H']:6.1f} | {st:26s} ({wall_s:4.1f}s)", flush=True)
                    out_file = repo / args.out_json
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_text(json.dumps(summarize(records, args, bin_sha, time.monotonic() - t_all0), indent=2) + "\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(worker, g) for g in range(n_gpus)]
            for f in futs:
                f.result()

    elapsed = time.monotonic() - t_all0
    out_file = repo / args.out_json
    out_file.write_text(json.dumps(summarize(records, args, bin_sha, elapsed), indent=2) + "\n")
    print(f"\nSaved prospective 2-stage directional benchmark -> {out_file} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
