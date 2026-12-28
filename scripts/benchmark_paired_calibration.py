#!/usr/bin/env python3
"""
benchmark_paired_calibration.py — Paired Follow-Up Sensitivity & Diagnostic Calibration
for fermi-lattice-gpu (52 cases x 300 trials, f72 FP64_OPS = 0):
  Exp 1 (24 cases): Fills the 69-79 pulsed-photon gap with multiple Bernoulli draws across
                    bright (J1814+3134), median (J1526-3810), and weak Tier 2 tail (J1254-4517).
  Exp 2 (18 cases): Strictly paired fixed-realization spin-down blocks holding sky, F0, phi0,
                    pulse membership, template draws, and search seeds IDENTICAL across
                    |F1| = 1e-15..1e-13 Hz/s for slow J0534-like vs fast MSP pulsars.
  Exp 3 ( 6 cases): Prospective pre-registered F0/2 spin-identification validation across
                    single-peak, asymmetric 2-peak, near-symmetric (0.48), and exact-symmetric (0.50).
  Exp 4 ( 4 cases): Targeted rescue ablations on previously missed H > 450..1,429 pulsars
                    testing wider spin-down prior (sigma_fdot = 5e-14) and deeper sieve DB (262,144).

Every case records full reproducibility metadata (search_seed, best_seed, binary_sha256,
injected_sha256, p_f72, best_subset, per-harmonic sums, same-920 truth H5, and ||v_true||).
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi


CALIB_BACKGROUNDS = {
    **bpi.BACKGROUNDS,
    "weak_tier2": {
        "tag": "J1254-4517",
        "label": "Weak Tier 2 Tail (J1254-4517, w2=80, w120=0.662)",
        "file": "results/bench_backgrounds/J1254-4517_bary.bin",
    },
}


def sample_profile_custom(rng: np.random.Generator, count: int, spec: dict) -> np.ndarray:
    kind = spec["kind"]
    if count == 0:
        return np.empty(0, dtype=np.float64)
    if kind == "single":
        ph = rng.vonmises(0.0, spec["kappa"], size=count) / (2.0 * math.pi)
    elif kind == "double":
        choose = rng.random(count) < spec["w1"]
        n1 = int(choose.sum())
        ph = np.empty(count, dtype=np.float64)
        ph[choose] = rng.vonmises(0.0, spec["k1"], size=n1) / (2.0 * math.pi)
        ph[~choose] = spec["sep"] + rng.vonmises(0.0, spec["k2"], size=count - n1) / (2.0 * math.pi)
    else:
        raise ValueError(f"Unknown profile kind: {kind}")
    return np.mod(ph, 1.0)


def estimate_lattice_norms(p_true, S_pool120, sigma_f, sigma_fdot, sigma_pos):
    """Estimate best 80-of-120 lattice norm ||v_true|| at 1x and 2x spin frequency."""
    sigma = 0.1
    eta = np.array([
        sigma / 1.0,
        sigma / sigma_f,
        sigma / sigma_fdot,
        sigma / ((sigma_pos / 15.0) * sigma_f),
        sigma / (sigma_pos * sigma_f),
    ])
    p_arr = np.array(p_true, dtype=np.float64)
    ph120 = bpi.eval_phases_decimal(p_arr, S_pool120)

    def min_norm(ph, scale):
        pv = p_arr * scale
        prior2 = float(np.sum((eta * pv) ** 2))
        shifts = np.linspace(0.0, 1.0, 64, endpoint=False)
        best_e2 = None
        for sh in shifts:
            e = ((ph - sh + 0.5) % 1.0) - 0.5
            if best_e2 is None or e.dot(e) < best_e2.dot(best_e2):
                best_e2 = e
        e2 = best_e2 ** 2
        rng = np.random.default_rng(1234)
        draws = np.array([e2[rng.choice(120, 80, replace=False)].sum() for _ in range(300)])
        return (
            round(math.sqrt(max(0.0, float(draws.min()) * 75.0 / 80.0 + prior2)), 4),
            round(math.sqrt(prior2), 4),
        )

    n1, pr1 = min_norm(ph120, 1.0)
    n2, _ = min_norm((ph120 * 2.0) % 1.0, 2.0)
    return n1, n2, pr1


def inject_case(bg_path: Path, case: dict, out_path: Path):
    """
    Inject synthetic pulsar. Supports BOTH independent Bernoulli draws AND strictly paired
    fixed-realization blocks (same pulsed_mask & ph_tgt across varying F1!).
    """
    n, a0, d0, ep, w, mjd, S, bg_sha = bpi.load_bary_bin(bg_path)
    fp = float(case["pulsed_frac"])
    f0 = float(case["F0"])
    f1 = float(case["F1"])
    off_arcmin = float(case["offset_arcmin"])
    az_rad = float(case["azimuth_rad"])
    phi0 = float(case["phi0"])

    off_deg = off_arcmin / 60.0
    cos_dec = max(0.05, math.cos(math.radians(d0)))
    d_dec_deg = off_deg * math.cos(az_rad)
    d_ra_deg = (off_deg * math.sin(az_rad)) / cos_dec
    d_ra_hr = d_ra_deg / 15.0
    ra_true = a0 + d_ra_hr
    dec_true = d0 + d_dec_deg
    p_true = [phi0, f0, f1, f0 * d_ra_hr, f0 * d_dec_deg]

    w_out = w.copy()
    mjd_out = mjd.copy()
    S_out = S.copy()

    # Deterministic photon pulse membership & target phases (shared within a paired block!)
    rng = np.random.default_rng(case["realization_seed"])
    u = rng.random(n)
    pulsed_mask = u < (w * fp) if fp > 0.0 else np.zeros(n, dtype=bool)
    n_pulsed = int(pulsed_mask.sum())
    if n_pulsed > 0:
        ph_tgt = sample_profile_custom(rng, n_pulsed, case["profile_spec"])
        ph_orig = bpi.eval_phases_decimal(p_true, S_out[:, pulsed_mask])
        dphi = ((ph_tgt - ph_orig + 0.5) % 1.0) - 0.5
        idxs = np.flatnonzero(pulsed_mask)
        for k, i in enumerate(idxs):
            ti = S_out[1, i]
            f_inst = f0 + f1 * ti
            dt = dphi[k] / f_inst
            for _ in range(2):
                res = (f_inst + 0.5 * f1 * dt) * dt - dphi[k]
                dt -= res / (f_inst + f1 * dt)
            ti_new = ti + dt
            S_out[1, i] = ti_new
            S_out[2, i] = 0.5 * ti_new * ti_new
            mjd_out[i] = mjd_out[i] + dt / 86400.0

        order = np.argsort(mjd_out, kind="mergesort")
        w_out = w_out[order]
        mjd_out = mjd_out[order]
        S_out = S_out[:, order]
        pulsed_mask = pulsed_mask[order]
        assert np.all(np.diff(mjd_out) > 0), f"Non-monotonic MJD in {case['case_id']}"

    bpi.write_bary_bin(out_path, a0, d0, ep, w_out, mjd_out, S_out)

    w_ord = np.argsort(-w_out, kind="stable")
    top1k = np.sort(w_ord[:1000])
    unseen1k = np.sort(w_ord[1000:])
    pool120 = w_ord[:120]

    ph_all = bpi.eval_phases_decimal(p_true, S_out)
    h_top1k, m_top1k, _, _, _ = bpi.eval_h5(ph_all[top1k], w_out[top1k])
    h_unseen, _, _, _, _ = bpi.eval_h5(ph_all[unseen1k], w_out[unseen1k])
    h_all2k, _, _, _, _ = bpi.eval_h5(ph_all, w_out)
    v1, v2, pr1 = estimate_lattice_norms(
        p_true, S_out[:, pool120],
        case["sigma_f"], case["sigma_fdot"], case["sigma_pos"],
    )

    return {
        "bg_sha256": bg_sha,
        "ra0_hr": a0,
        "dec0_deg": d0,
        "epoch_mjd": ep,
        "ra_true_hr": ra_true,
        "dec_true_deg": dec_true,
        "p_true": p_true,
        "w2_top1k": float(np.sum(w_out[top1k] ** 2)),
        "w2_unseen1k": float(np.sum(w_out[unseen1k] ** 2)),
        "mean_w120": float(w_out[pool120].mean()),
        "expected_p120": round(float(np.sum(w_out[pool120] * fp)), 2),
        "n_pulsed_all2k": int(pulsed_mask.sum()),
        "n_pulsed_top1k": int(pulsed_mask[top1k].sum()),
        "n_pulsed_pool120": int(pulsed_mask[pool120].sum()),
        "est_min_v_1x": v1,
        "est_min_v_2x": v2,
        "prior_norm_1x": pr1,
        "true_H5_top1k": round(h_top1k, 4),
        "true_H5_top1k_m": m_top1k,
        "true_H5_unseen1k": round(h_unseen, 4),
        "true_H5_all2k": round(h_all2k, 4),
    }


def build_cases(repo: Path):
    rng = np.random.default_rng(20261229)
    cases = []

    def add(exp, block, cid, bg_key, fp, f0, f1, off_arcmin, az_rad, phi0,
            profile_label, profile_spec, real_seed, search_seed,
            sigma_f=350.0, sigma_fdot=1e-14, sigma_pos=0.06, db_size=65536):
        cases.append({
            "experiment": exp,
            "block": block,
            "case_id": cid,
            "bg_key": bg_key,
            "bg_tag": CALIB_BACKGROUNDS[bg_key]["tag"],
            "pulsed_frac": fp,
            "F0": f0,
            "F1": f1,
            "offset_arcmin": off_arcmin,
            "azimuth_rad": az_rad,
            "phi0": phi0,
            "profile": profile_label,
            "profile_spec": profile_spec,
            "realization_seed": int(real_seed),
            "search_seed": int(search_seed),
            "sigma_f": float(sigma_f),
            "sigma_fdot": float(sigma_fdot),
            "sigma_pos": float(sigma_pos),
            "db_size": int(db_size),
        })

    sharp12 = {"kind": "single", "kappa": 12.0}
    s_counter = 0

    def next_seed():
        nonlocal s_counter
        s_counter += 1
        return 70000 + s_counter * 1000

    # ── Exp 1: Filling the 69-79 pulsed-photon transition gap + weak Tier 2 tail (24 cases) ──
    for fp in [0.62, 0.66, 0.70, 0.74, 0.78]:
        for rep in range(1, 4):
            f0 = 155.3182 + rng.uniform(-15.0, 15.0)
            add("Exp1_gap_69_79", f"J1814_fp{int(round(fp*100))}",
                f"E1_J1814_fp{int(round(fp*100))}_r{rep}",
                "bright_highlat", fp, f0, -3.0e-15, 1.5,
                float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(-0.5, 0.5)),
                "single_sharp", sharp12, int(rng.integers(100000, 9999999)), next_seed())

    for fp in [0.78, 0.82, 0.86]:
        for rep in range(1, 3):
            f0 = 165.4193 + rng.uniform(-15.0, 15.0)
            add("Exp1_gap_69_79", f"J1526_fp{int(round(fp*100))}",
                f"E1_J1526_fp{int(round(fp*100))}_r{rep}",
                "median_highlat", fp, f0, -3.0e-15, 1.5,
                float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(-0.5, 0.5)),
                "single_sharp", sharp12, int(rng.integers(100000, 9999999)), next_seed())

    for fp in [0.80, 0.90, 0.98]:
        f0 = 175.8142 + rng.uniform(-10.0, 10.0)
        add("Exp1_gap_69_79", "J1254_weak_tail",
            f"E1_J1254_fp{int(round(fp*100))}",
            "weak_tier2", fp, f0, -3.0e-15, 1.5,
            float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(-0.5, 0.5)),
            "single_sharp", sharp12, int(rng.integers(100000, 9999999)), next_seed())

    # ── Exp 2: Strictly paired fixed-realization spin-down blocks (3 blocks x 6 |F1| = 18 cases) ──
    # Within each block: IDENTICAL bg, F0, offset, azimuth, phi0, realization_seed (pulsed_mask & ph_tgt), AND search_seed!
    f1_grid = [
        ("1e-15", -1.0e-15), ("1e-14", -1.0e-14), ("2e-14", -2.0e-14),
        ("3e-14", -3.0e-14), ("5e-14", -5.0e-14), ("1e-13", -1.0e-13),
    ]
    blocks = [
        ("slow_J0534_fp95", "bright_highlat", 0.95, 5.22317,  1.5, 1.12, -0.18, 881001, 110000),
        ("slow_J0534_fp86", "bright_highlat", 0.86, 5.22317,  1.5, 2.34,  0.27, 882005, 120000),
        ("fast_MSP_fp86",   "bright_highlat", 0.86, 213.7194, 1.5, 2.34,  0.27, 882005, 120000),
    ]
    for bname, bg_key, fp, f0, off, az, ph0, rseed, sseed in blocks:
        for lbl, f1 in f1_grid:
            add("Exp2_paired_spindown", bname,
                f"E2_{bname}_f1_{lbl}",
                bg_key, fp, f0, f1, off, az, ph0,
                "single_sharp", sharp12, rseed, sseed)

    # ── Exp 3: Prospective pre-registered F0/2 spin-identification validation (6 fresh cases) ──
    prosp_specs = [
        ("E3_prosp_1pk_A",          0.85, 173.4128, "single_sharp",   {"kind": "single", "kappa": 12.0}),
        ("E3_prosp_1pk_B",          0.85, 312.8741, "single_sharp",   {"kind": "single", "kappa": 12.0}),
        ("E3_prosp_2pk_asym_043",   0.90, 141.6329, "double_043_60",  {"kind": "double", "sep": 0.43, "w1": 0.60, "k1": 14.0, "k2": 10.0}),
        ("E3_prosp_2pk_asym_045",   0.90, 227.1945, "double_045_55",  {"kind": "double", "sep": 0.45, "w1": 0.55, "k1": 14.0, "k2": 10.0}),
        ("E3_prosp_2pk_nearsym_048",0.92, 161.8237, "double_048_52",  {"kind": "double", "sep": 0.48, "w1": 0.52, "k1": 14.0, "k2": 14.0}),
        ("E3_prosp_2pk_exactsym_050",0.92,191.5408, "double_050_50",  {"kind": "double", "sep": 0.50, "w1": 0.50, "k1": 14.0, "k2": 14.0}),
    ]
    for cid, fp, f0, plbl, pspec in prosp_specs:
        add("Exp3_prospective_half", "prospective_half",
            cid, "bright_highlat", fp, f0, -3.0e-15, 1.5,
            float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(-0.5, 0.5)),
            plbl, pspec, int(rng.integers(100000, 9999999)), next_seed())

    # ── Exp 4: Targeted rescue ablations on exact previously missed strong pulsars (4 cases) ──
    # Pull the EXACT injection parameters & seeds of 4 missed cases from injection_recovery_benchmark.json!
    prev = json.loads((repo / "results/injection_recovery_benchmark.json").read_text())
    prev_map = {c["case_id"]: c for c in prev["cases"]}
    rescues = [
        ("E4_rescue_f1_3e-14_sfd5e-14",  "C_f1_3e-14",             350.0, 5.0e-14, 0.06, 65536,  {"kind": "single", "kappa": 12.0}),
        ("E4_rescue_f1_6e-14_sfd5e-14",  "C_f1_6e-14",             350.0, 5.0e-14, 0.06, 65536,  {"kind": "single", "kappa": 12.0}),
        ("E4_rescue_midlat60_db262k",    "A_bright_midlat_fp60",   350.0, 1.0e-14, 0.06, 262144, {"kind": "single", "kappa": 12.0}),
        ("E4_rescue_broad80_db262k",     "E_single_broad_fp80",    350.0, 1.0e-14, 0.06, 262144, {"kind": "single", "kappa": 3.0}),
    ]
    for cid, orig_id, sf, sfd, spos, db, pspec in rescues:
        oc = prev_map[orig_id]
        add("Exp4_rescue_ablation", orig_id,
            cid, oc["bg_key"], oc["pulsed_frac"], oc["F0"], oc["F1"],
            oc["offset_arcmin"], oc["azimuth_rad"], oc["phi0"],
            oc["profile"], pspec, oc["inj_seed"], next_seed(),
            sigma_f=sf, sigma_fdot=sfd, sigma_pos=spos, db_size=db)

    return cases


def build_exp4_controls(repo: Path, cases: list, mode: str):
    """Complete missing cells of the original/changed settings x two-seed comparison.
    'baseline' runs the four baseline settings at the NEW seeds.
    'crossover' adds the four changed settings at the ORIGINAL seeds.
    The two existing arms remain in the two original JSON files.
    """
    previous_path = repo / "results/injection_recovery_benchmark.json"
    paired_path = repo / "results/paired_calibration_benchmark.json"
    prev = json.loads(previous_path.read_text())
    follow = json.loads(paired_path.read_text())
    if prev["config"]["trials_max"] != 300 or follow["config"]["trials_max"] != 300:
        raise ValueError("Expected both 300-trial archives")
    if any(doc["config"]["h_thresh"] != 75 or not doc["config"]["heldout"] for doc in (prev, follow)):
        raise ValueError("Expected the held-out H=75 protocol")
    # These four starting seeds were inferred from the frozen suite, then
    # checked by reproducing each stored best_subset with the C++ shuffle.
    # Refuse to infer a seed on an unknown file. New archives log it directly.
    historical = {
        "C_f1_3e-14": 36000, "C_f1_6e-14": 37000,
        "A_bright_midlat_fp60": 8000, "E_single_broad_fp80": 50000,
    }
    frozen = (hashlib.sha256(previous_path.read_bytes()).hexdigest() ==
              "62e1fe10212e58301d6e10e85edea34fe8c307a0025d3afd895dc02f80bb996f")
    old = {r["case_id"]: r for r in prev["cases"]}
    updated = {r["case_id"]: r for r in follow["cases"]}
    cfg = prev["config"]
    arms = []
    for c in cases:
        if c["experiment"] != "Exp4_rescue_ablation":
            continue
        after = updated[c["case_id"]]
        if any(after[k] != v for k, v in c.items()):
            raise ValueError(f"Follow-up mismatch for {c['case_id']}")
        before = old[c["block"]]
        old_seed = before.get("search_seed")
        if old_seed is None:
            if not frozen:
                raise ValueError("Unknown historical input with missing search seeds")
            old_seed = historical[c["block"]]
        common = dict(c, experiment="Exp4_matched_controls",
                      reference_case_id=c["case_id"],
                      expected_injected_sha256=after["injected_sha256"],
                      previous_search_seed=old_seed,
                      followup_search_seed=after["search_seed"],
                      reference_binary_sha256=follow["config"]["binary_sha256"])
        arms.append(dict(common, case_id=c["case_id"] + "_baseline_new_seed",
                         arm="baseline_new_seed", search_seed=after["search_seed"],
                         db_size=cfg["db_size"], sigma_f=cfg["sigma_f_Hz"],
                         sigma_fdot=cfg["sigma_fdot_Hz_s"], sigma_pos=cfg["sigma_pos_deg"]))
        if mode == "crossover":
            arms.append(dict(common, case_id=c["case_id"] + "_changed_old_seed",
                             arm="changed_old_seed", search_seed=old_seed))
    if len(arms) != (8 if mode == "crossover" else 4):
        raise ValueError("Incomplete Exp 4 design")
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./fermi-lattice-gpu")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--h-thresh", type=float, default=75.0)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--out-json")
    ap.add_argument("--exp4-controls", choices=("baseline", "crossover"),
                    help="Run only missing Exp 4 controls on matched photon draws (4 or 8 jobs)")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    if args.exp4_controls:
        if args.trials != 300 or args.h_thresh != 75:
            ap.error("Exp 4 controls reproduce the archived 300-trial, H=75 protocol")
        if not args.out_json:
            args.out_json = f"results/exp4_controls_{args.exp4_controls}.json"
        protected = { (repo / "results" / name).resolve() for name in
                      ("paired_calibration_benchmark.json", "injection_recovery_benchmark.json") }
        if (repo / args.out_json).resolve() in protected:
            ap.error("Controls need a separate output from the original measurements")
    elif not args.out_json:
        args.out_json = "results/paired_calibration_benchmark.json"
    bin_exe = Path(args.binary)
    if not bin_exe.is_absolute():
        bin_exe = repo / bin_exe
    bin_sha = hashlib.sha256(bin_exe.read_bytes()).hexdigest()

    cases = build_cases(repo)
    if args.exp4_controls:
        cases = build_exp4_controls(repo, cases, args.exp4_controls)
        if cases[0]["reference_binary_sha256"] != bin_sha:
            print("WARNING: executable differs from the archived follow-up. Record build differences.", file=sys.stderr)
    n_gpus = max(1, args.gpus)
    print(f"=== fermi-lattice-gpu Paired Calibration Suite ({len(cases)} cases, {args.trials} trials max, {n_gpus} GPUs) ===", flush=True)

    t_all0 = time.monotonic()
    records = [None] * len(cases)
    lock = threading.Lock()
    done_cnt = [0]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        prepared = []
        for idx, case in enumerate(cases, 1):
            bg_path = repo / CALIB_BACKGROUNDS[case["bg_key"]]["file"]
            inj_bin = td_path / f"{case['case_id']}.bin"
            truth = inject_case(bg_path, case, inj_bin)
            if (args.exp4_controls and hashlib.sha256(inj_bin.read_bytes()).hexdigest() !=
                    case["expected_injected_sha256"]):
                raise ValueError(f"Injected bytes differ for {case['case_id']}")
            prepared.append((idx, case, inj_bin, truth))

        # Run Exp4 db=262k cases first alongside other cases so no single GPU sits waiting at the tail!
        prepared_ordered = sorted(prepared, key=lambda x: (-x[1]["db_size"], x[0]))
        q_idx = [0]

        def worker(gpu_id: int):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            while True:
                with lock:
                    if q_idx[0] >= len(prepared_ordered):
                        return
                    idx, case, inj_bin, truth = prepared_ordered[q_idx[0]]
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
                unseen1k = np.sort(w_ord[1000:])
                sub = res["best_subset"]
                excl = set(sub)
                if (not res.get("heldout") or res.get("hstat_n") != 1000 or
                        res.get("pool_n") != 120 or len(sub) != 80 or len(excl) != 80 or
                        min(sub) < 0 or max(sub) >= 1000 or
                        not set(top1k[sub]).issubset(set(w_ord[:120]))):
                    raise ValueError(f"Invalid photon subset for {case['case_id']}")
                use920 = np.array([top1k[i] for i in range(1000) if i not in excl], dtype=np.int64)

                p_gpu = res["p_vec"]
                p_f72 = res["p_f72"]
                ph_920 = bpi.eval_phases_decimal(p_gpu, S[:, use920], p_f72=p_f72, divisor=1)
                cpu_h920, _, _, _, _ = bpi.eval_h5(ph_920, w[use920])
                ph_half = bpi.eval_phases_decimal(p_gpu, S, p_f72=p_f72, divisor=2)
                half_920 = bpi.eval_h5(ph_half[use920], w[use920])[0]
                ph_unseen = bpi.eval_phases_decimal(p_gpu, S[:, unseen1k], p_f72=p_f72, divisor=1)
                cpu_h_unseen = bpi.eval_h5(ph_unseen, w[unseen1k])[0]
                half_unseen = bpi.eval_h5(ph_half[unseen1k], w[unseen1k])[0]
                ph_true = bpi.eval_phases_decimal(truth["p_true"], S[:, use920])
                true_920 = bpi.eval_h5(ph_true, w[use920])[0]

                locked = bool(res["locked_on"])
                f0_rec = res["F0"]
                f0_true = case["F0"]
                df0 = abs(f0_rec - f0_true)
                fundamental_match = locked and (df0 < 1e-4)
                harmonic_ratio = None
                if locked and not fundamental_match:
                    for num, den in [(2, 1), (3, 1), (1, 2), (1, 3)]:
                        if abs(f0_rec - f0_true * num / den) < 2e-4:
                            harmonic_ratio = f"{num}/{den}"
                            break
                false_lock = locked and (not fundamental_match and harmonic_ratio is None)

                # Pre-registered F0/2 spin-identification diagnostic (does NOT alter triggers!)
                pref_div = (2 if half_920 > cpu_h920 else 1) if locked else None
                f0_resolved = (f0_rec / pref_div) if locked else None
                resolved_exact = locked and (abs(f0_resolved - f0_true) < 1e-4)
                unseen_agrees = locked and ((half_unseen > cpu_h_unseen) == (pref_div == 2))

                rec = {
                    **case,
                    **truth,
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
                    "true_H5_same920": round(true_920, 4),
                    "half_winner_H5_same920": round(half_920, 4),
                    "preferred_divisor_same920": pref_div,
                    "resolved_fundamental_exact": resolved_exact,
                    "unseen_H5_at_winner": round(cpu_h_unseen, 4),
                    "unseen_H5_at_half_winner": round(half_unseen, 4),
                    "unseen_agrees_with_divisor": unseen_agrees,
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
                st = "HIT" if fundamental_match else (f"2F0->OK" if (harmonic_ratio == "2/1" and resolved_exact) else (
                     f"HARM({harmonic_ratio})" if harmonic_ratio else ("FALSE" if false_lock else "MISS")))
                with lock:
                    records[idx - 1] = rec
                    done_cnt[0] += 1
                    print(f"[{done_cnt[0]:2d}/{len(cases)} GPU{gpu_id}] {case['case_id']:29s} | p120={truth['n_pulsed_pool120']:3d} "
                          f"v={min(truth['est_min_v_1x'], truth['est_min_v_2x']):.2f} | tr={res['trials_run']:3d} | "
                          f"H={res['best_H']:6.1f} (H/2={half_920:6.1f}, |dH|={rec['gpu_cpu_H_diff']:.5f}) | {st:8s} ({wall_s:5.1f}s)",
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
    print(f"\nSaved paired calibration -> {out_file} ({elapsed:.1f}s)", flush=True)


def summarize(records, args, bin_sha, elapsed_s):
    by_exp = {}
    for r in records:
        e = r["experiment"]
        d = by_exp.setdefault(e, {"total": 0, "fundamental": 0, "harmonic": 0, "resolved_exact": 0, "false_locks": 0})
        d["total"] += 1
        if r["fundamental_recovered"]:
            d["fundamental"] += 1
        if r["harmonic_recovered"]:
            d["harmonic"] += 1
        if r["resolved_fundamental_exact"]:
            d["resolved_exact"] += 1
        if r["false_lock"]:
            d["false_locks"] += 1
    return {
        "benchmark": ("fermi_exp4_matched_controls" if args.exp4_controls
                      else "fermi_lattice_gpu_paired_calibration_v2"),
        "config": {
            "exp4_controls": args.exp4_controls,
            "trials_max": args.trials,
            "h_thresh": args.h_thresh,
            "heldout": True,
            "binary_sha256": bin_sha,
            "numpy_version": np.__version__,
            "gpu_count": max(1, args.gpus),
            "prefetch": args.prefetch,
            "gpu": records[0]["gpu"] if records else "",
        },
        "total_cases": len(records),
        "false_locks": sum(r["false_lock"] for r in records),
        "max_gpu_cpu_H_diff": max((r["gpu_cpu_H_diff"] for r in records), default=0.0),
        "elapsed_s": round(elapsed_s, 1),
        "by_experiment": by_exp,
        "cases": records,
    }


if __name__ == "__main__":
    main()
