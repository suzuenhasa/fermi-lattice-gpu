#!/usr/bin/env python3
"""
benchmark_prospective_v3_unseen.py — Pre-Registered Prospective Blind GPU Validation
on Six Completely Unseen GTI-Clean Fermi-LAT Backgrounds (96 Cases, B = 1,048,576).

Addresses every methodological boundary identified in the v2 methods study:
  1. Six brand-new GTI-clean Fermi-LAT fields never used in v1, v2, or prior calibrations:
       - J1823-1340 (b = -0.11 deg, w120 = 0.9638, w2_confirm500 = 255.7)
       - J0854-4504 (b = -0.03 deg, w120 = 0.9345, w2_confirm500 = 136.0)
       - J0039+6257 (b = +0.12 deg, w120 = 0.9092, w2_confirm500 =  89.5)
       - J1317-6315 (b = -0.54 deg, w120 = 0.8216, w2_confirm500 =  79.2)
       - J1329-6109 (b = +1.37 deg, w120 = 0.8226, w2_confirm500 =  41.7)
       - J2117+3728 (b = -8.29 deg, w120 = 0.7801, w2_confirm500 =  12.6)
  2. Expanded control & astrophysical coverage (96 blind GPU jobs, RNG seed 20261232,
     search seeds >= 700,000, strictly disjoint from all prior benchmarks):
       - Arm U0 ( 6): Blank unmodified real-sky fields (f_p = 0.0, all 6 fields)
       - Arm U1 (18): Single-peak true-fundamental controls (6 fields x kappa = 8, 14, 25)
       - Arm U2 (18): Exact-symmetric double-peak null controls (sep=0.50, 50/50, 6 x 3)
       - Arm U3 (12): Moderate asymmetric doubles (sep=0.46, 53/47, 6 fields x kappa = 14, 25)
       - Arm U4 (24): Near-symmetric doubles (sep=0.48, 52/48, 6 x 3 + 6 lower-f_p replicates)
       - Arm U5 (12): Extreme near-symmetric doubles (sep=0.49, 52/48, 6 fields x kappa = 14, 25)
       - Arm U6 ( 6): Unequal-width exact-half-cycle doubles (sep=0.50, 50/50, k1=10, k2=25)
  3. Moderate realistic pulsed fractions on bright fields (f_p = 0.72..0.92).
  4. Pre-registered Stage-1 co-primary comparison at fixed alpha_1 = 0.001, B = 1,048,576:
       - Primary frozen T^2_odd (m = 1, 3, 5) on pooled1420
       - Pre-registered comparator: Conditionally calibrated D = H_10(R/2) - H_5(R) on pooled1420
       - Secondary logged: T^2_odd,10 (m = 1,3,5,7,9), naive H_5(R/2) > H_5(R), uncalibrated D > 0
  5. Pre-registered Stage-2 confirmation on strictly reserved confirm_odd500 (B = 1,048,576):
       - 1-DOF directional projection Z (m = 1, 3, 5) vs 6-DOF omnibus T^2_odd
       - Reported both at raw p < 0.001 and Holm-Bonferroni (< 0.05, < 0.01) for BOTH the
         T^2_odd-selected family and the calibrated-D-selected family
       - Reports both end-to-end rates (all injected cases) and selection-conditional rates
       - Flags any unphysical derived sky coordinates (|DEC| > 90 deg)
  6. Supports `--freeze-manifest` to write the complete pre-registration manifest (including
     every background SHA-256 and every injected-file SHA-256) to git PRIOR to GPU execution.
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
import check_directional_spin as cds_diag
import spin_sign_kernel as ssk


V3_BACKGROUNDS = {
    "u1_J1823": {
        "tag": "J1823-1340",
        "short": "J1823",
        "glat_deg": -0.11,
        "file": "results/bench_backgrounds_v3/J1823-1340_bary.bin",
        "fp_base": 0.78,
        "fp_mod": 0.72,
    },
    "u2_J0854": {
        "tag": "J0854-4504",
        "short": "J0854",
        "glat_deg": -0.03,
        "file": "results/bench_backgrounds_v3/J0854-4504_bary.bin",
        "fp_base": 0.80,
        "fp_mod": 0.75,
    },
    "u3_J0039": {
        "tag": "J0039+6257",
        "short": "J0039",
        "glat_deg": 0.12,
        "file": "results/bench_backgrounds_v3/J0039+6257_bary.bin",
        "fp_base": 0.82,
        "fp_mod": 0.78,
    },
    "u4_J1317": {
        "tag": "J1317-6315",
        "short": "J1317",
        "glat_deg": -0.54,
        "file": "results/bench_backgrounds_v3/J1317-6315_bary.bin",
        "fp_base": 0.88,
        "fp_mod": 0.86,
    },
    "u5_J1329": {
        "tag": "J1329-6109",
        "short": "J1329",
        "glat_deg": 1.37,
        "file": "results/bench_backgrounds_v3/J1329-6109_bary.bin",
        "fp_base": 0.88,
        "fp_mod": 0.86,
    },
    "u6_J2117": {
        "tag": "J2117+3728",
        "short": "J2117",
        "glat_deg": -8.29,
        "file": "results/bench_backgrounds_v3/J2117+3728_bary.bin",
        "fp_base": 0.92,
        "fp_mod": 0.90,
    },
}

STAGE1_ALPHA = 0.001
STAGE2_ALPHA = 0.001
SIGN_DRAWS = 1048576
BASE_SEED = 202612320
BG_ORDER = ("u1_J1823", "u2_J0854", "u3_J0039", "u4_J1317", "u5_J1329", "u6_J2117")


def build_cases():
    rng = np.random.default_rng(20261232)
    cases = []
    s_counter = 0

    def next_seed():
        nonlocal s_counter
        s_counter += 1
        return 700000 + s_counter * 1000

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
            "bg_tag": V3_BACKGROUNDS[bg_key]["tag"],
            "bg_short": V3_BACKGROUNDS[bg_key]["short"],
            "pulsed_frac": round(float(fp), 4),
            "F0": round(f0, 6),
            "F1": float(f"{f1:.6e}"),
            "offset_arcmin": round(off_arcmin, 4),
            "azimuth_rad": round(az_rad, 6),
            "phi0": round(phi0, 6),
            "profile": plbl,
            "profile_spec": pspec,
            "kappa_tag": float(kappa_tag) if kappa_tag is not None else None,
            "sep_tag": sep_tag,
            "realization_seed": int(rng.integers(100000000, 999999999)),
            "search_seed": next_seed(),
            "sigma_f": 350.0,
            "sigma_fdot": 1.0e-14,
            "sigma_pos": 0.06,
            "db_size": 65536,
        })

    # Arm U0 (6): Blank unmodified real-sky fields (f_p = 0.0)
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        add("U0_blank_null", f"V3_blk_{sh}", bg_key, 0.0, "blank_unpulsed",
            {"kind": "single", "kappa": 14.0}, None, None)

    # Arm U1 (18): Single-peak true-fundamental controls (6 unseen fields x kappa = 8, 14, 25)
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fp0 = V3_BACKGROUNDS[bg_key]["fp_base"]
        for kap in (8.0, 14.0, 25.0):
            fp = min(0.95, fp0 + (0.02 if kap == 8.0 else 0.0))
            add("U1_1pk_control", f"V3_1pk_{sh}_k{int(kap)}", bg_key, fp,
                f"single_k{int(kap)}", {"kind": "single", "kappa": kap}, kap, None)

    # Arm U2 (18): Exact-symmetric double-peak null controls (sep = 0.50, 50/50, 6 fields x 3 widths)
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fp0 = V3_BACKGROUNDS[bg_key]["fp_base"]
        for kap in (8.0, 14.0, 25.0):
            fp = min(0.95, fp0 + (0.02 if kap == 8.0 else 0.0))
            add("U2_2pk_exactsym_050", f"V3_050_{sh}_k{int(kap)}", bg_key, fp,
                f"double_050_50_k{int(kap)}",
                {"kind": "double", "sep": 0.50, "w1": 0.50, "k1": kap, "k2": kap}, kap, 0.50)

    # Arm U3 (12): Moderate asymmetric double-peak (sep = 0.46, 53/47, 6 fields x kappa = 14, 25)
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fp0 = V3_BACKGROUNDS[bg_key]["fp_base"]
        for kap in (14.0, 25.0):
            add("U3_2pk_asym_046", f"V3_046_{sh}_k{int(kap)}", bg_key, fp0,
                f"double_046_53_k{int(kap)}",
                {"kind": "double", "sep": 0.46, "w1": 0.53, "k1": kap, "k2": kap}, kap, 0.46)

    # Arm U4 (24): Near-symmetric double-peak (sep = 0.48, 52/48)
    # 18 baseline (6 fields x kappa = 8, 14, 25) + 6 moderate-f_p replicates on top 3 fields
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fp0 = V3_BACKGROUNDS[bg_key]["fp_base"]
        for kap in (8.0, 14.0, 25.0):
            fp = min(0.95, fp0 + (0.02 if kap == 8.0 else 0.0))
            add("U4_2pk_nearsym_048", f"V3_048_{sh}_k{int(kap)}_r1", bg_key, fp,
                f"double_048_52_k{int(kap)}",
                {"kind": "double", "sep": 0.48, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.48)
    for bg_key in ("u1_J1823", "u2_J0854", "u3_J0039"):
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fpm = V3_BACKGROUNDS[bg_key]["fp_mod"]
        for kap in (14.0, 25.0):
            add("U4_2pk_nearsym_048", f"V3_048_{sh}_k{int(kap)}_r2mod", bg_key, fpm,
                f"double_048_52_k{int(kap)}_modfp",
                {"kind": "double", "sep": 0.48, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.48)

    # Arm U5 (12): Extreme near-symmetric double-peak (sep = 0.49, 52/48, 6 fields x kappa = 14, 25)
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fp0 = V3_BACKGROUNDS[bg_key]["fp_base"]
        for kap in (14.0, 25.0):
            add("U5_2pk_nearsym_049", f"V3_049_{sh}_k{int(kap)}", bg_key, fp0,
                f"double_049_52_k{int(kap)}",
                {"kind": "double", "sep": 0.49, "w1": 0.52, "k1": kap, "k2": kap}, kap, 0.49)

    # Arm U6 (6): Unequal-width exact-half-cycle double-peak (sep = 0.50, 50/50, k1=10, k2=25)
    for bg_key in BG_ORDER:
        sh = V3_BACKGROUNDS[bg_key]["short"]
        fp0 = V3_BACKGROUNDS[bg_key]["fp_base"]
        add("U6_2pk_widthasym_050", f"V3_wa050_{sh}_k10_25", bg_key, fp0,
            "double_050_50_k10_25",
            {"kind": "double", "sep": 0.50, "w1": 0.50, "k1": 10.0, "k2": 25.0}, 17.5, 0.50)

    assert len(cases) == 96, f"Expected 96 cases, got {len(cases)}"
    return cases


def freeze_manifest(repo: Path, out_path: Path):
    """Generate and save the immutable pre-registration protocol & expected SHA-256 manifest."""
    cases = build_cases()
    bg_meta = {}
    for k in BG_ORDER:
        info = V3_BACKGROUNDS[k]
        p = repo / info["file"]
        n, a0, d0, ep, w, mjd, S, sha = bpi.load_bary_bin(p)
        o = np.argsort(-w, kind="stable")
        bg_meta[k] = {
            "tag": info["tag"],
            "short": info["short"],
            "glat_deg": info["glat_deg"],
            "file": info["file"],
            "sha256": sha,
            "n_photons": int(n),
            "mean_w120": round(float(w[o[:120]].mean()), 6),
            "w2_top1000": round(float(np.sum(w[o[:1000]] ** 2)), 4),
            "w2_lower_even500": round(float(np.sum(w[o[1000::2]] ** 2)), 4),
            "w2_confirm_odd500": round(float(np.sum(w[o[1001::2]] ** 2)), 4),
        }

    manifest_cases = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for c in cases:
            bg_path = repo / V3_BACKGROUNDS[c["bg_key"]]["file"]
            inj_bin = td_path / f"{c['case_id']}.bin"
            truth = bpc.inject_case(bg_path, c, inj_bin)
            inj_sha = hashlib.sha256(inj_bin.read_bytes()).hexdigest()
            manifest_cases.append({
                **c,
                "bg_sha256": bg_meta[c["bg_key"]]["sha256"],
                "expected_injected_sha256": inj_sha,
                "expected_p120": truth["expected_p120"],
                "n_pulsed_all2k": truth["n_pulsed_all2k"],
                "n_pulsed_pool120": truth["n_pulsed_pool120"],
                "n_pulsed_top1k": truth["n_pulsed_top1k"],
            })

    manifest = {
        "protocol_id": "fermi_prospective_v3_unseen_backgrounds",
        "author": "suzuenhasa",
        "contact": "suzu@enhasa.co",
        "status": "PRE_REGISTERED_BEFORE_GPU_EXECUTION",
        "protocol": {
            "partition_1based": "pool_excl80 (80 of top 120) | scoring920 (rest of top 1000) | lower_even500 (ranks 1001,1003..1999) | confirm_odd500 (ranks 1002,1004..2000)",
            "blind_search": "f72 GPU lattice search (FP64_OPS = 0), DB = 65536, trials_max = 300, held-out H_5 >= 75, sigma_f = 350 Hz, sigma_fdot = 1e-14 Hz/s, sigma_pos = 0.06 deg",
            "stage1_primary": f"Rank-aware T^2_odd (m = 1, 3, 5) on pooled1420; halve iff sign_mc_p < {STAGE1_ALPHA} ({SIGN_DRAWS} fixed Rademacher draws)",
            "stage1_coprimary_comparator": f"Conditionally calibrated matched-bandwidth D = H_10(R/2) - H_5(R) on pooled1420 (even harmonics fixed, odd rows m = 1,3,5,7,9 flipped); halve iff D_sign_p < {STAGE1_ALPHA} ({SIGN_DRAWS} fixed draws)",
            "stage1_secondary": f"T^2_odd,10 (m = 1,3,5,7,9) at p < {STAGE1_ALPHA}, naive H_5(R/2) > H_5(R), and uncalibrated D > 0",
            "stage2_confirmation": f"Applied blindly to EVERY Stage-1 selected halving on strictly reserved confirm_odd500: 1-DOF directional Z (m = 1,3,5, beta learned on pooled1420) vs paired 6-DOF omnibus T^2_odd at raw p < {STAGE2_ALPHA} ({SIGN_DRAWS} fixed draws) and Holm-Bonferroni (< 0.05, < 0.01). Tracked separately for T^2_odd-selected and calibrated-D-selected families.",
            "reporting_requirements": "Report both end-to-end rates (all injected cases including search misses) and selection-conditional rates, plus physical sky coordinate check (|DEC| <= 90 deg).",
        },
        "numpy_version": np.__version__,
        "total_cases": len(manifest_cases),
        "backgrounds": bg_meta,
        "cases": manifest_cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen v3 pre-registration manifest ({len(manifest_cases)} cases, 6 unseen backgrounds) -> {out_path}")


def apply_stage2_families(records: list):
    """Apply Holm-Bonferroni separately to T^2_odd-selected and D-selected families."""
    t2_idxs = [i for i, r in enumerate(records) if r is not None and r["locked_on"] and r["stage1_halve"]]
    d_idxs = [i for i, r in enumerate(records) if r is not None and r["locked_on"] and r["stage1_D_halve"]]

    t2_dir_h = cds_diag.holm_bonferroni([records[i]["stage2_directional"]["dir_p"] for i in t2_idxs])
    t2_omn_h = cds_diag.holm_bonferroni([records[i]["odd_diagnostics"]["confirm500"]["sign_mc_p"] for i in t2_idxs])
    t2_map = {idx: (dh, oh) for idx, dh, oh in zip(t2_idxs, t2_dir_h, t2_omn_h)}

    d_dir_h = cds_diag.holm_bonferroni([records[i]["stage2_directional"]["dir_p"] for i in d_idxs])
    d_omn_h = cds_diag.holm_bonferroni([records[i]["odd_diagnostics"]["confirm500"]["sign_mc_p"] for i in d_idxs])
    d_map = {idx: (dh, oh) for idx, dh, oh in zip(d_idxs, d_dir_h, d_omn_h)}

    for i, r in enumerate(records):
        if r is None:
            continue
        if not r["locked_on"]:
            r.update({
                "stage2_applied": False,
                "stage2_dir_p_holm": None,
                "stage2_omni_p_holm": None,
                "stage2_dir_confirmed_001": False,
                "stage2_dir_confirmed_holm05": False,
                "stage2_dir_confirmed_holm01": False,
                "stage2_omni_confirmed_001": False,
                "stage2_omni_confirmed_holm05": False,
                "stage2_omni_confirmed_holm01": False,
                "stage2_D_applied": False,
                "stage2_D_dir_p_holm": None,
                "stage2_D_omni_p_holm": None,
                "stage2_D_dir_confirmed_001": False,
                "stage2_D_omni_confirmed_001": False,
                "outcome_category": "no_lock",
            })
            continue

        dp = r["stage2_directional"]["dir_p"]
        op = r["odd_diagnostics"]["confirm500"]["sign_mc_p"]

        if r["stage1_halve"]:
            dh, oh = t2_map[i]
            r.update({
                "stage2_applied": True,
                "stage2_dir_p_holm": dh,
                "stage2_omni_p_holm": oh,
                "stage2_dir_confirmed_001": bool(dp < STAGE2_ALPHA),
                "stage2_dir_confirmed_holm05": bool(dh < 0.05),
                "stage2_dir_confirmed_holm01": bool(dh < 0.01),
                "stage2_omni_confirmed_001": bool(op < STAGE2_ALPHA),
                "stage2_omni_confirmed_holm05": bool(oh < 0.05),
                "stage2_omni_confirmed_holm01": bool(oh < 0.01),
                "outcome_category": (
                    "independently_supported_spin" if dp < STAGE2_ALPHA else "primary_halved_unconfirmed"
                ),
            })
        else:
            r.update({
                "stage2_applied": False,
                "stage2_dir_p_holm": None,
                "stage2_omni_p_holm": None,
                "stage2_dir_confirmed_001": False,
                "stage2_dir_confirmed_holm05": False,
                "stage2_dir_confirmed_holm01": False,
                "stage2_omni_confirmed_001": False,
                "stage2_omni_confirmed_holm05": False,
                "stage2_omni_confirmed_holm01": False,
                "outcome_category": "locked_unhalved",
            })

        if r["stage1_D_halve"]:
            ddh, doh = d_map[i]
            r.update({
                "stage2_D_applied": True,
                "stage2_D_dir_p_holm": ddh,
                "stage2_D_omni_p_holm": doh,
                "stage2_D_dir_confirmed_001": bool(dp < STAGE2_ALPHA),
                "stage2_D_omni_confirmed_001": bool(op < STAGE2_ALPHA),
            })
        else:
            r.update({
                "stage2_D_applied": False,
                "stage2_D_dir_p_holm": None,
                "stage2_D_omni_p_holm": None,
                "stage2_D_dir_confirmed_001": False,
                "stage2_D_omni_confirmed_001": False,
            })


def summarize(records, args, bin_sha, elapsed_s, prereg_commit):
    comp = [r for r in records if r is not None]
    apply_stage2_families(comp)

    by_arm = {}
    for r in comp:
        a = r["arm"]
        d = by_arm.setdefault(a, {
            "total": 0, "no_lock": 0, "locked": 0,
            "raw_fundamental": 0, "raw_2F0": 0, "false_locks": 0,
            "h5_1420_halved": 0, "h5_1420_exact": 0,
            "D_raw_gt0": 0,
            "stage1_T2_halved": 0, "stage1_T2_exact": 0, "stage1_T2_false_halving": 0,
            "stage1_D_halved": 0, "stage1_D_exact": 0, "stage1_D_false_halving": 0,
            "stage1_T10_halved": 0, "stage1_T10_exact": 0,
            "stage2_dir_001": 0, "stage2_dir_holm05": 0, "stage2_dir_holm01": 0,
            "stage2_omni_001": 0, "stage2_omni_holm05": 0, "stage2_omni_holm01": 0,
            "stage2_D_dir_001": 0, "stage2_D_omni_001": 0,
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
        if r["h5_1420_divisor"] == 2:
            d["h5_1420_halved"] += 1
        if r["h5_1420_resolved_exact"]:
            d["h5_1420_exact"] += 1
        if r["bandwidth_D_pooled1420"]["D_obs"] > 0.0:
            d["D_raw_gt0"] += 1
        if r["stage1_halve"]:
            d["stage1_T2_halved"] += 1
        if r["stage1_resolved_exact"]:
            d["stage1_T2_exact"] += 1
        if r["stage1_false_halving"]:
            d["stage1_T2_false_halving"] += 1
        if r["stage1_D_halve"]:
            d["stage1_D_halved"] += 1
        if r["stage1_D_resolved_exact"]:
            d["stage1_D_exact"] += 1
        if r["stage1_D_false_halving"]:
            d["stage1_D_false_halving"] += 1
        if r["stage1_T10_halve"]:
            d["stage1_T10_halved"] += 1
        if r["stage1_T10_resolved_exact"]:
            d["stage1_T10_exact"] += 1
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
        if r["stage2_omni_confirmed_holm01"]:
            d["stage2_omni_holm01"] += 1
        if r["stage2_D_dir_confirmed_001"]:
            d["stage2_D_dir_001"] += 1
        if r["stage2_D_omni_confirmed_001"]:
            d["stage2_D_omni_001"] += 1

    cat_counts = {}
    for r in comp:
        c = r["outcome_category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1

    # End-to-end & selection-conditional summary across asymmetric arms (U3, U4, U5, U6)
    asym_arms = {"U3_2pk_asym_046", "U4_2pk_nearsym_048", "U5_2pk_nearsym_049", "U6_2pk_widthasym_050"}
    asym_all = [r for r in comp if r["arm"] in asym_arms]
    asym_locked = [r for r in asym_all if r["locked_on"]]
    asym_2f = [r for r in asym_locked if r["harmonic_recovered"] == "2/1"]
    null_ctrl_locked = [
        r for r in comp if r["locked_on"] and (
            (r["arm"] == "U1_1pk_control" and r["fundamental_recovered"]) or
            (r["arm"] == "U2_2pk_exactsym_050" and r["harmonic_recovered"] == "2/1")
        )
    ]

    return {
        "benchmark": "fermi_prospective_v3_unseen_backgrounds",
        "preregistration_commit": prereg_commit,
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
        "blank_false_locks": sum(1 for r in comp if r["arm"] == "U0_blank_null" and r["locked_on"]),
        "false_locks": sum(1 for r in comp if r["false_lock"]),
        "unphysical_sky_flags": sum(1 for r in comp if not r["physical_sky_valid"]),
        "stage1_T2_halvings": sum(1 for r in comp if r["locked_on"] and r["stage1_halve"]),
        "stage1_D_halvings": sum(1 for r in comp if r["locked_on"] and r["stage1_D_halve"]),
        "headline_counts": {
            "asym_injected_total": len(asym_all),
            "asym_locked": len(asym_locked),
            "asym_locked_at_2F": len(asym_2f),
            "asym_h5_halved": sum(1 for r in asym_2f if r["h5_1420_divisor"] == 2),
            "asym_T2_halved": sum(1 for r in asym_2f if r["stage1_halve"]),
            "asym_D_halved": sum(1 for r in asym_2f if r["stage1_D_halve"]),
            "asym_T10_halved": sum(1 for r in asym_2f if r["stage1_T10_halve"]),
            "asym_T2_stage2_dir_001": sum(1 for r in asym_2f if r["stage2_dir_confirmed_001"]),
            "asym_T2_stage2_omni_001": sum(1 for r in asym_2f if r["stage2_omni_confirmed_001"]),
            "asym_D_stage2_dir_001": sum(1 for r in asym_2f if r["stage2_D_dir_confirmed_001"]),
            "asym_D_stage2_omni_001": sum(1 for r in asym_2f if r["stage2_D_omni_confirmed_001"]),
            "null_controls_locked": len(null_ctrl_locked),
            "null_controls_T2_false_halvings": sum(1 for r in null_ctrl_locked if r["stage1_halve"]),
            "null_controls_D_false_halvings": sum(1 for r in null_ctrl_locked if r["stage1_D_halve"]),
            "null_controls_D_raw_gt0": sum(1 for r in null_ctrl_locked if r["bandwidth_D_pooled1420"]["D_obs"] > 0.0),
            "null_controls_T2_stage2_dir_001": sum(1 for r in null_ctrl_locked if r["stage2_dir_confirmed_001"]),
        },
        "outcome_categories": cat_counts,
        "max_gpu_cpu_H_diff": max((r["gpu_cpu_H_diff"] for r in comp), default=0.0),
        "elapsed_s": round(elapsed_s, 1),
        "by_arm": by_arm,
        "cases": comp,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-manifest", type=Path, help="Write pre-registration manifest JSON and exit")
    ap.add_argument("--binary", default="./fermi-lattice-gpu")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--h-thresh", type=float, default=75.0)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--sign-draws", type=int, default=SIGN_DRAWS)
    ap.add_argument("--prereg-commit", default="")
    ap.add_argument("--out-json", default="results/prospective_v3_unseen_benchmark.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    if args.freeze_manifest is not None:
        mp = args.freeze_manifest if args.freeze_manifest.is_absolute() else (repo / args.freeze_manifest)
        freeze_manifest(repo, mp)
        return

    bin_exe = Path(args.binary)
    if not bin_exe.is_absolute():
        bin_exe = repo / bin_exe
    bin_sha = hashlib.sha256(bin_exe.read_bytes()).hexdigest()

    # Warm C++ LUT kernel once on main thread before spawning worker threads
    ssk._get_lib()

    cases = build_cases()
    n_gpus = max(1, args.gpus)
    print(f"=== fermi-lattice-gpu v3 Unseen-Background Validation ({len(cases)} cases, {args.trials} trials max, B={args.sign_draws:,}, {n_gpus} GPUs) ===", flush=True)

    t_all0 = time.monotonic()
    records = [None] * len(cases)
    lock = threading.Lock()
    done_cnt = [0]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        prepared = []
        for idx, case in enumerate(cases, 1):
            bg_path = repo / V3_BACKGROUNDS[case["bg_key"]]["file"]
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
                true_h920 = bpi.eval_h5(ph_true[use920], w[use920])[0] if case["pulsed_frac"] > 0.0 else 0.0

                locked = bool(res["locked_on"])
                f0_rec = res["F0"]
                f0_true = case["F0"]
                phys_sky = bool(-90.0 <= float(res["DEC_deg"]) <= 90.0)
                if case["pulsed_frac"] == 0.0:
                    fundamental_match = False
                    harmonic_ratio = None
                    false_lock = locked
                else:
                    fundamental_match = locked and (abs(f0_rec - f0_true) < 1e-4)
                    harmonic_ratio = None
                    if locked and not fundamental_match:
                        for num, den in [(2, 1), (3, 1), (1, 2), (1, 3)]:
                            if abs(f0_rec - f0_true * num / den) < 2e-4:
                                harmonic_ratio = f"{num}/{den}"
                                break
                    false_lock = locked and (not fundamental_match and harmonic_ratio is None)

                odd_diag = {}
                bw_d_1420 = {}
                bw_d_conf = {}
                dir_diag = {}
                dir10_diag = {}

                if locked:
                    seed_base = BASE_SEED + idx * 20
                    for j, (rname, rids) in enumerate([
                        ("scoring920", use920),
                        ("pooled1420", pooled1420),
                        ("confirm500", confirm_odd500),
                    ]):
                        odd_diag[rname] = ssk.odd_t2_test(
                            ph_half[rids], w[rids], max_odd=5,
                            draws=args.sign_draws, seed=seed_base + j
                        )
                    bw_d_1420 = ssk.bandwidth_matched_d_test(
                        ph_half[pooled1420], w[pooled1420],
                        draws=args.sign_draws, seed=seed_base + 4
                    )
                    bw_d_conf = ssk.bandwidth_matched_d_test(
                        ph_half[confirm_odd500], w[confirm_odd500],
                        draws=args.sign_draws, seed=seed_base + 5
                    )
                    v_dir, beta_dir, tr_rank = ssk.predict_direction_k(
                        ph_half, w, pooled1420, confirm_odd500, max_odd=5
                    )
                    dir_diag = ssk.directional_test_fast(
                        v_dir, draws=args.sign_draws, seed=seed_base + 6
                    )
                    dir_diag["train_rank"] = tr_rank
                    dir_diag["beta"] = [round(float(x), 10) for x in beta_dir]

                    # Secondary 10-harmonic directional (m=1,3,5,7,9)
                    v_dir10, _, tr_rank10 = ssk.predict_direction_k(
                        ph_half, w, pooled1420, confirm_odd500, max_odd=9
                    )
                    dir10_diag = ssk.directional_test_fast(
                        v_dir10, draws=args.sign_draws, seed=seed_base + 7
                    )
                    dir10_diag["train_rank"] = tr_rank10

                    is_exact_sym_null = (case["arm"] == "U2_2pk_exactsym_050")
                    s1_halve = bool(odd_diag["pooled1420"]["sign_mc_p"] < STAGE1_ALPHA)
                    s1_div = 2 if s1_halve else 1
                    s1_f0 = f0_rec / s1_div
                    s1_exact = (not is_exact_sym_null) and bool(abs(s1_f0 - f0_true) < 1e-4)
                    s1_false_halve = bool((fundamental_match or is_exact_sym_null) and s1_halve)

                    s1_d_halve = bool(bw_d_1420["D_sign_p"] < STAGE1_ALPHA)
                    s1_d_div = 2 if s1_d_halve else 1
                    s1_d_exact = (not is_exact_sym_null) and bool(abs(f0_rec / s1_d_div - f0_true) < 1e-4)
                    s1_d_false_halve = bool((fundamental_match or is_exact_sym_null) and s1_d_halve)

                    s1_t10_halve = bool(bw_d_1420["T10_sign_p"] < STAGE1_ALPHA)
                    s1_t10_div = 2 if s1_t10_halve else 1
                    s1_t10_exact = (not is_exact_sym_null) and bool(abs(f0_rec / s1_t10_div - f0_true) < 1e-4)

                    h5_1420_div = 2 if (half_h1420 > rep_h1420) else 1
                    h5_1420_exact = (not is_exact_sym_null) and bool(abs(f0_rec / h5_1420_div - f0_true) < 1e-4)

                    div_true = 2 if (harmonic_ratio == "2/1") else 1
                    d_ra_arcsec = (res["RA_hr"] - truth["ra_true_hr"]) * 15.0 * 3600.0 * math.cos(math.radians(truth["dec_true_deg"]))
                    d_dec_arcsec = (res["DEC_deg"] - truth["dec_true_deg"]) * 3600.0
                    sky_err_arcsec = math.hypot(d_ra_arcsec, d_dec_arcsec)
                    ph_cmp = ph_half[pooled1420] if div_true == 2 else ph_rep[pooled1420]
                    phase_rms_err = bpo.circular_phase_rms(ph_cmp, ph_true[pooled1420])
                else:
                    s1_halve = False; s1_div = None; s1_f0 = None
                    s1_exact = False; s1_false_halve = False
                    s1_d_halve = False; s1_d_div = None; s1_d_exact = False; s1_d_false_halve = False
                    s1_t10_halve = False; s1_t10_exact = False
                    h5_1420_div = None; h5_1420_exact = False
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
                    "physical_sky_valid": phys_sky,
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
                    "stage1_D_halve": s1_d_halve,
                    "stage1_D_divisor": s1_d_div,
                    "stage1_D_resolved_exact": s1_d_exact,
                    "stage1_D_false_halving": s1_d_false_halve,
                    "stage1_T10_halve": s1_t10_halve,
                    "stage1_T10_resolved_exact": s1_t10_exact,
                    "h5_1420_divisor": h5_1420_div,
                    "h5_1420_resolved_exact": h5_1420_exact,
                    "blind_sky_err_arcsec": sky_err_arcsec,
                    "blind_phase_rms_err_cycles": round(phase_rms_err, 6) if phase_rms_err is not None else None,
                    "odd_diagnostics": odd_diag,
                    "bandwidth_D_pooled1420": bw_d_1420,
                    "bandwidth_D_confirm500": bw_d_conf,
                    "stage2_directional": dir_diag,
                    "stage2_directional_10": dir10_diag,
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
                elif s1_halve or s1_d_halve:
                    tag = ("T2+D" if (s1_halve and s1_d_halve) else ("T2" if s1_halve else "D"))
                    dp = dir_diag["dir_p"]
                    op = odd_diag["confirm500"]["sign_mc_p"]
                    st = f"{tag}(d={dp:.3g},o={op:.3g})"
                else:
                    st = "UNHLV_1x" if fundamental_match else f"UNHLV({harmonic_ratio})"

                with lock:
                    records[idx - 1] = rec
                    done_cnt[0] += 1
                    print(f"[{done_cnt[0]:2d}/{len(cases)} GPU{gpu_id}] {case['case_id']:24s} | tr={res['trials_run']:3d} | "
                          f"H={res['best_H']:6.1f} | {st:28s} ({wall_s:4.1f}s)", flush=True)
                    out_file = repo / args.out_json
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_text(
                        json.dumps(summarize(records, args, bin_sha, time.monotonic() - t_all0, args.prereg_commit), indent=2) + "\n"
                    )

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(worker, g) for g in range(n_gpus)]
            for f in futs:
                f.result()

    elapsed = time.monotonic() - t_all0
    out_file = repo / args.out_json
    out_file.write_text(
        json.dumps(summarize(records, args, bin_sha, elapsed, args.prereg_commit), indent=2) + "\n"
    )
    print(f"\nSaved v3 unseen-background validation -> {out_file} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
