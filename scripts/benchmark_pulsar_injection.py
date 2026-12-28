#!/usr/bin/env python3
"""
benchmark_pulsar_injection.py — Synthetic Gamma-Ray Pulsar Injection-and-Recovery Benchmark
for fermi-lattice-gpu across 6 astrophysical axes on real GTI-clean Fermi-LAT backgrounds:
  A. Pulsed fraction (f_p) x background photon weight (w2_top)
  B. Spin frequency (F0: 7 - 1,000 Hz)
  C. Spin-down rate (|F1|: 1e-16 - 3e-13 Hz/s)
  D. Sky localization offset (0' - 9')
  E. Pulse morphology (sharp single, medium single, broad single, narrow & broad double-peak)
  F. Unmodified real-background null controls (f_p = 0)

Shifts phases within the stored timing model. Uses real background weights and
cadence. Shifted events are not reprocessed through the original FT1/FT2 GTIs.
Every GPU winner is checked with 52-digit Decimal CPU folding on the 920 scoring
photons and the lower-ranked 1,000. Half-frequency scores are diagnostics only.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
import threading
import time
from decimal import Decimal, localcontext
from pathlib import Path
import numpy as np


BACKGROUNDS = {
    "bright_midlat":  {"tag": "J1639-5146", "label": "Bright Mid-Lat (J1639-5146, w2=735)",  "file": "results/bench_backgrounds/J1639-5146_bary.bin"},
    "bright_highlat": {"tag": "J1814+3134", "label": "Bright High-Lat (J1814+3134, w2=438)", "file": "results/bench_backgrounds/J1814+3134_bary.bin"},
    "median_highlat": {"tag": "J1526-3810", "label": "Median High-Lat (J1526-3810, w2=154)", "file": "results/bench_backgrounds/J1526-3810_bary.bin"},
    "faint_highlat":  {"tag": "J0131-5347", "label": "Faint High-Lat (J0131-5347, w2=116)",  "file": "results/bench_backgrounds/J0131-5347_bary.bin"},
}


def load_bary_bin(path: Path):
    raw = path.read_bytes()
    n, a0, d0, ep = struct.unpack_from("<I3d", raw, 0)
    arr = np.frombuffer(raw, dtype="<f8", offset=28).reshape(7, n).copy()
    return n, a0, d0, ep, arr[0], arr[1], arr[2:], hashlib.sha256(raw).hexdigest()


def write_bary_bin(path: Path, a0: float, d0: float, ep: float, w, mjd, S):
    n = len(w)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I3d", n, a0, d0, ep))
        fh.write(np.ascontiguousarray(w, dtype="<f8").tobytes())
        fh.write(np.ascontiguousarray(mjd, dtype="<f8").tobytes())
        fh.write(np.ascontiguousarray(S, dtype="<f8").tobytes())


def sample_pulse_phases(rng: np.random.Generator, count: int, profile: str) -> np.ndarray:
    """Sample target rotational phases in [0, 1) from realistic gamma-ray pulsar templates."""
    if count == 0:
        return np.empty(0, dtype=np.float64)
    if profile == "single_sharp":
        # Narrow single peak (kappa=12, FWHM ~ 0.11 cyc)
        ph = rng.vonmises(0.0, 12.0, size=count) / (2.0 * math.pi)
    elif profile == "single_very_sharp":
        # Very sharp MSP peak (kappa=18, FWHM ~ 0.09 cyc)
        ph = rng.vonmises(0.0, 18.0, size=count) / (2.0 * math.pi)
    elif profile == "single_medium":
        # Moderate single peak (kappa=8, FWHM ~ 0.14 cyc)
        ph = rng.vonmises(0.0, 8.0, size=count) / (2.0 * math.pi)
    elif profile == "single_broad":
        # Broad quasi-sinusoidal peak (kappa=3, FWHM ~ 0.24 cyc)
        ph = rng.vonmises(0.0, 3.0, size=count) / (2.0 * math.pi)
    elif profile == "double_sharp":
        # Classic Fermi-LAT two-pole outer-gap profile (sep = 0.43 cyc, kappa = 14 / 10)
        choose = rng.random(count) < 0.55
        ph = np.empty(count, dtype=np.float64)
        n1 = int(choose.sum())
        ph[choose] = rng.vonmises(0.0, 14.0, size=n1) / (2.0 * math.pi)
        ph[~choose] = 0.43 + rng.vonmises(0.0, 10.0, size=count - n1) / (2.0 * math.pi)
    elif profile == "double_broad":
        # Broader two-pole bridge profile (sep = 0.42 cyc, kappa = 6 / 5)
        choose = rng.random(count) < 0.55
        ph = np.empty(count, dtype=np.float64)
        n1 = int(choose.sum())
        ph[choose] = rng.vonmises(0.0, 6.0, size=n1) / (2.0 * math.pi)
        ph[~choose] = 0.42 + rng.vonmises(0.0, 5.0, size=count - n1) / (2.0 * math.pi)
    else:
        raise ValueError(f"Unknown profile: {profile}")
    return np.mod(ph, 1.0)


def eval_phases_decimal(p_vec, S, p_f72=None, *, divisor=1):
    """Exact 52-digit Decimal rotational phases in [0, 1); uses exact 3-limb p_f72 when provided."""
    with localcontext() as ctx:
        ctx.prec = 52
        D = Decimal.from_float
        if p_f72 is not None:
            pD = [D(float(t[0])) + D(float(t[1])) + D(float(t[2])) for t in p_f72]
        else:
            pD = [D(float(x)) for x in p_vec]
        out = np.empty(S.shape[1], dtype=np.float64)
        for j in range(S.shape[1]):
            acc = (pD[0] * D(float(S[0, j])) +
                   pD[1] * D(float(S[1, j])) +
                   pD[2] * D(float(S[2, j])) +
                   pD[3] * D(float(S[3, j])) +
                   pD[4] * D(float(S[4, j])))
            # Keep the integer cycle parity for half-frequency folds.
            out[j] = float((acc % divisor) / divisor) % 1.0
        return out


def eval_h5(phases: np.ndarray, w: np.ndarray):
    w2 = float(np.dot(w, w))
    if w2 <= 0.0:
        return 0.0, 1, [0.0] * 5, [0.0] * 5, [0.0] * 5
    z2 = 0.0
    branches, res, ims = [], [], []
    for m in range(1, 6):
        ang = (2.0 * math.pi * m) * phases
        re = float(np.dot(w, np.cos(ang)))
        im = float(np.dot(w, np.sin(ang)))
        res.append(re)
        ims.append(im)
        z2 += 2.0 * (re * re + im * im) / w2
        branches.append(z2 - 4.0 * (m - 1))
    best_idx = int(np.argmax(branches))
    return float(branches[best_idx]), best_idx + 1, branches, res, ims


def inject_pulsar(bg_path: Path, case: dict, out_path: Path):
    """Inject a synthetic pulsar via sub-period phase shifts preserving real Fermi-LAT background."""
    n, a0, d0, ep, w, mjd, S, bg_sha = load_bary_bin(bg_path)
    rng = np.random.default_rng(case["inj_seed"])

    fp = float(case["pulsed_frac"])
    f0 = float(case["F0"])
    f1 = float(case["F1"])
    off_arcmin = float(case["offset_arcmin"])
    az_rad = float(case["azimuth_rad"])
    phi0 = float(case["phi0"])

    # Convert angular offset (arcmin) & azimuth to exact dRA_hr, dDEC_deg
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

    pulsed_mask = np.zeros(n, dtype=bool)
    if fp > 0.0:
        u = rng.random(n)
        pulsed_mask = u < (w * fp)
        n_pulsed = int(pulsed_mask.sum())
        if n_pulsed > 0:
            ph_orig = eval_phases_decimal(p_true, S_out[:, pulsed_mask])
            ph_tgt = sample_pulse_phases(rng, n_pulsed, case["profile"])
            # Shift phase into target pulse template within [-0.5, 0.5) cycle (|dt| <= 0.5 / F0)
            dphi = ((ph_tgt - ph_orig + 0.5) % 1.0) - 0.5
            idxs = np.flatnonzero(pulsed_mask)
            for k, i in enumerate(idxs):
                ti = S_out[1, i]
                # Solve (f0 + f1 * ti) * dt + 0.5 * f1 * dt^2 = dphi[k] via 2 Newton steps
                f_inst = f0 + f1 * ti
                dt = dphi[k] / f_inst
                for _ in range(2):
                    res = (f_inst + 0.5 * f1 * dt) * dt - dphi[k]
                    dt -= res / (f_inst + f1 * dt)
                ti_new = ti + dt
                S_out[1, i] = ti_new
                S_out[2, i] = 0.5 * ti_new * ti_new
                mjd_out[i] = mjd_out[i] + dt / 86400.0

        # Ensure strictly ascending timestamps after sub-period shift (tiny microsecond swaps possible)
        order = np.argsort(mjd_out, kind="mergesort")
        w_out = w_out[order]
        mjd_out = mjd_out[order]
        S_out = S_out[:, order]
        pulsed_mask = pulsed_mask[order]
        # Verify zero duplicate timestamps
        assert np.all(np.diff(mjd_out) > 0), f"Non-monotonic MJD in {case['case_id']}"

    write_bary_bin(out_path, a0, d0, ep, w_out, mjd_out, S_out)

    # Exact ground-truth statistics on top-1000, pool-120, unseen-1000, and all-2000
    w_ord = np.argsort(-w_out, kind="stable")
    top1k = np.sort(w_ord[:1000])
    unseen1k = np.sort(w_ord[1000:])
    pool120 = w_ord[:120]

    ph_all = eval_phases_decimal(p_true, S_out)
    h_top1k, m_top1k, _, _, _ = eval_h5(ph_all[top1k], w_out[top1k])
    h_unseen, _, _, _, _ = eval_h5(ph_all[unseen1k], w_out[unseen1k])
    h_all2k, _, _, _, _ = eval_h5(ph_all, w_out)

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
        "n_pulsed_all2k": int(pulsed_mask.sum()),
        "n_pulsed_top1k": int(pulsed_mask[top1k].sum()),
        "n_pulsed_pool120": int(pulsed_mask[pool120].sum()),
        "true_H5_top1k": h_top1k,
        "true_H5_top1k_m": m_top1k,
        "true_H5_unseen1k": h_unseen,
        "true_H5_all2k": h_all2k,
    }


def build_cases(smoke: bool = False):
    """Build deterministic stratified benchmark suite covering all 6 sensitivity axes."""
    rng = np.random.default_rng(20261228)
    cases = []

    def add(sweep, cid, bg_key, fp, f0, f1, off_arcmin, profile):
        cases.append({
            "sweep": sweep,
            "case_id": cid,
            "bg_key": bg_key,
            "bg_tag": BACKGROUNDS[bg_key]["tag"],
            "pulsed_frac": fp,
            "F0": f0,
            "F1": f1,
            "offset_arcmin": off_arcmin,
            "azimuth_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
            "phi0": float(rng.uniform(-0.5, 0.5)),
            "profile": profile,
            "inj_seed": int(rng.integers(100000, 9999999)),
        })

    if smoke:
        add("smoke", "smoke_strong", "bright_highlat", 0.85, 187.41329, -3.1e-15, 1.5, "single_sharp")
        add("smoke", "smoke_highfreq", "bright_highlat", 0.85, 716.84217, -2.5e-15, 1.0, "single_sharp")
        add("smoke", "smoke_null", "median_highlat", 0.0, 100.0, 0.0, 0.0, "single_sharp")
        return cases

    # Sweep A: Pulsed fraction x Background weight (4 real backgrounds x 5 pulsed fractions = 20 cases)
    # Uniformly brackets the detection cliff across all 4 Tier 2 background-weight regimes (w2 = 116..735).
    fp_grid = [0.30, 0.45, 0.60, 0.75, 0.90]
    for b_idx, bg_key in enumerate(["bright_midlat", "bright_highlat", "median_highlat", "faint_highlat"]):
        for f_idx, fp in enumerate(fp_grid):
            f0 = 147.31942 + 13.7183 * b_idx + 4.1927 * f_idx
            add("A_fp_weight", f"A_{bg_key}_fp{int(round(fp*100)):02d}",
                bg_key, fp, f0, -3.2e-15, 1.5, "single_sharp")

    # Sweep B: Spin frequency F0 from 7 Hz to 987 Hz (7 cases on bright_highlat, f_p=0.80, above p120 purity cliff)
    for f0 in [7.31428, 47.21893, 183.64127, 349.12845, 521.43719, 716.84217, 987.31954]:
        add("B_frequency", f"B_f0_{int(round(f0)):04d}Hz",
            "bright_highlat", 0.80, f0, -3.0e-15, 1.5, "single_sharp")

    # Sweep C: Spin-down |F1| from 1e-16 to 3e-13 Hz/s (7 cases on bright_highlat, f_p=0.80)
    for label, f1 in [
        ("1e-16", -1.0e-16), ("3e-15", -3.0e-15), ("1e-14", -1.0e-14),
        ("3e-14", -3.0e-14), ("6e-14", -6.0e-14), ("1.5e-13", -1.5e-13), ("3e-13", -3.0e-13)
    ]:
        f0 = 143.2718 + rng.uniform(-5.0, 5.0)
        add("C_spindown", f"C_f1_{label}",
            "bright_highlat", 0.80, f0, f1, 1.5, "single_sharp")

    # Sweep D: Sky localization offset 0' to 9' (7 cases on bright_highlat, f_p=0.80)
    for off in [0.0, 1.2, 2.4, 3.6, 5.4, 7.2, 9.0]:
        f0 = 217.6194 + rng.uniform(-5.0, 5.0)
        add("D_sky_offset", f"D_off_{off:03.1f}m",
            "bright_highlat", 0.80, f0, -3.0e-15, off, "single_sharp")

    # Sweep E: Pulse morphology (4 single-peak widths at f_p=0.80 + 3 two-pole outer-gap profiles = 7 cases)
    for prof, fp in [
        ("single_very_sharp", 0.80),
        ("single_sharp",      0.80),
        ("single_medium",     0.80),
        ("single_broad",      0.80),
        ("double_sharp",      0.65),
        ("double_sharp",      0.85),
        ("double_broad",      0.85),
    ]:
        f0 = 163.4821 + rng.uniform(-5.0, 5.0)
        add("E_profile", f"E_{prof}_fp{int(round(fp*100)):02d}",
            "bright_highlat", fp, f0, -3.0e-15, 1.5, prof)

    # Sweep F: Unmodified null controls (4 real backgrounds, f_p = 0.0)
    for bg_key in ["bright_midlat", "bright_highlat", "median_highlat", "faint_highlat"]:
        add("F_null_control", f"F_null_{bg_key}", bg_key, 0.0, 100.0, 0.0, 0.0, "single_sharp")

    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./fermi-lattice-gpu")
    ap.add_argument("--trials", type=int, default=300, help="Max trials per case (early-stops on H >= h_thresh)")
    ap.add_argument("--seed", type=int, default=5000, help="Base search RNG seed")
    ap.add_argument("--db-size", type=int, default=65536)
    ap.add_argument("--sigma-f", type=float, default=350.0)
    ap.add_argument("--sigma-fdot", type=float, default=1e-14)
    ap.add_argument("--sigma-pos", type=float, default=0.06)
    ap.add_argument("--h-thresh", type=float, default=75.0)
    ap.add_argument("--gpus", type=int, default=1, help="Number of GPUs to run cases across in parallel")
    ap.add_argument("--prefetch", type=int, default=4, help="CPU lattice prep prefetch threads per GPU")
    ap.add_argument("--only-sweeps", default="", help="Comma-separated sweep names to run (optional)")
    ap.add_argument("--out-json", help="Output path. Filtered runs default to a separate .partial.json file.")
    ap.add_argument("--smoke", action="store_true", help="Run 3-case quick smoke test")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    bin_exe = Path(args.binary)
    if not bin_exe.is_absolute():
        bin_exe = repo / bin_exe

    cases = build_cases(smoke=args.smoke)
    # Assign seeds before filtering so a sweep replays exactly the same draws.
    seeds = {c["case_id"]: args.seed + i * 1000 for i, c in enumerate(cases, 1)}
    if args.out_json is None:
        suffix = ".partial" if args.only_sweeps else ""
        args.out_json = f"results/injection_recovery_benchmark{suffix}.json"
    if args.only_sweeps:
        keep = {s.strip() for s in args.only_sweeps.split(",") if s.strip()}
        cases = [c for c in cases if c["sweep"] in keep]
    if not cases:
        ap.error("No matching sweeps")
    n_gpus = max(1, args.gpus)
    args.binary_sha256 = hashlib.sha256(bin_exe.read_bytes()).hexdigest()
    print(f"=== fermi-lattice-gpu Synthetic Pulsar Injection-and-Recovery Benchmark ===")
    print(f"Cases: {len(cases)} | GPUs={n_gpus} | trials_max={args.trials} | sigma_f={args.sigma_f} Hz | sigma_fdot={args.sigma_fdot:.1e} | sigma_pos={args.sigma_pos} deg | h_thresh={args.h_thresh}", flush=True)

    t_all0 = time.monotonic()
    records = [None] * len(cases)
    lock = threading.Lock()
    done_cnt = [0]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Pre-generate all synthetic binaries deterministically on CPU first
        prepared = []
        for idx, case in enumerate(cases, 1):
            bg_path = repo / BACKGROUNDS[case["bg_key"]]["file"]
            inj_bin = td_path / f"{case['case_id']}.bin"
            truth = inject_pulsar(bg_path, case, inj_bin)
            prepared.append((idx, case, inj_bin, truth))

        queue = list(prepared)
        q_idx = [0]

        def worker(gpu_id: int):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            while True:
                with lock:
                    if q_idx[0] >= len(queue):
                        return
                    item = queue[q_idx[0]]
                    q_idx[0] += 1
                idx, case, inj_bin, truth = item
                out_j = td_path / f"{case['case_id']}.json"

                cmd = [
                    str(bin_exe),
                    "--input", str(inj_bin),
                    "--trials", str(args.trials),
                    "--seed", str(seeds[case["case_id"]]),
                    "--db-size", str(args.db_size),
                    "--heldout",
                    "--sigma-f", str(args.sigma_f),
                    "--sigma-fdot", f"{args.sigma_fdot:.6e}",
                    "--sigma-pos", str(args.sigma_pos),
                    "--h-thresh", str(args.h_thresh),
                    "--prefetch", str(args.prefetch),
                    "--out-json", str(out_j),
                ]
                t0 = time.monotonic()
                subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                wall_s = time.monotonic() - t0
                res = json.loads(out_j.read_text())

                # Independent 52-digit Decimal CPU verification on exact GPU winner (search 920 + unseen 1,000)
                n, a0, d0, ep, w, mjd, S, inj_sha = load_bary_bin(inj_bin)
                w_ord = np.argsort(-w, kind="stable")
                top1k = np.sort(w_ord[:1000])
                unseen1k = np.sort(w_ord[1000:])
                sub = res["best_subset"]
                excl = set(sub)
                if (not res.get("heldout") or res.get("hstat_n") != 1000 or
                        res.get("pool_n") != 120 or len(sub) != 80 or len(excl) != 80 or
                        min(sub) < 0 or max(sub) >= 1000 or
                        not set(top1k[sub]).issubset(set(w_ord[:120]))):
                    raise ValueError(f"Invalid scoring subset for {case['case_id']}")
                if np.shape(res.get("p_f72")) != (5, 3):
                    raise ValueError(f"Expected five 3-limb coefficients for {case['case_id']}")
                use920 = np.array([top1k[i] for i in range(1000) if i not in excl], dtype=np.int64)

                p_gpu = res["p_vec"]
                p_f72 = res.get("p_f72")
                ph_920 = eval_phases_decimal(p_gpu, S[:, use920], p_f72=p_f72)
                cpu_h920, cpu_m, _, _, _ = eval_h5(ph_920, w[use920])
                # Never change the trigger or the original recovery classification.
                # Compare the two periods on the scoring set before using the lower ranks.
                ph_half = eval_phases_decimal(p_gpu, S, p_f72=p_f72, divisor=2)
                half_920 = eval_h5(ph_half[use920], w[use920])[0]
                preferred_divisor = (2 if half_920 > cpu_h920 else 1) if res["locked_on"] else None
                true_920 = None
                if case["pulsed_frac"] > 0:
                    ph_true = eval_phases_decimal(truth["p_true"], S[:, use920])
                    true_920 = round(eval_h5(ph_true, w[use920])[0], 6)
                half_lower = eval_h5(ph_half[unseen1k], w[unseen1k])[0]
                ph_unseen = eval_phases_decimal(p_gpu, S[:, unseen1k], p_f72=p_f72)
                cpu_h_unseen, _, _, _, _ = eval_h5(ph_unseen, w[unseen1k])

                # Classify recovery rigorously against injected ground truth
                f0_rec = res["F0"]
                f0_true = case["F0"]
                df0 = abs(f0_rec - f0_true)
                df1 = abs(res["F1"] - case["F1"])
                dra_deg = (res["RA_hr"] - truth["ra_true_hr"]) * 15.0 * math.cos(math.radians(truth["dec_true_deg"]))
                ddec_deg = res["DEC_deg"] - truth["dec_true_deg"]
                sky_err_arcsec = math.hypot(dra_deg, ddec_deg) * 3600.0

                locked = bool(res["locked_on"])
                is_null = (case["pulsed_frac"] == 0.0)
                fundamental_match = (not is_null) and locked and (df0 < 1e-4)
                harmonic_ratio = None
                if (not is_null) and locked and not fundamental_match:
                    for num, den in [(2, 1), (3, 1), (1, 2), (1, 3), (3, 2), (2, 3)]:
                        if abs(f0_rec - f0_true * num / den) < 2e-4:
                            harmonic_ratio = f"{num}/{den}"
                            break
                false_lock = locked and (is_null or (not fundamental_match and harmonic_ratio is None))

                gpu_cpu_diff = abs(res["best_H"] - cpu_h920)
                rec = {
                    **case,
                    **truth,
                    "search_seed": seeds[case["case_id"]],
                    "best_seed": res["best_seed"],
                    "injected_sha256": inj_sha,
                    "true_H5_same920": true_920,
                    "half_winner_H5_same920": round(half_920, 6),
                    "preferred_divisor_same920": preferred_divisor,
                    "unseen_H5_at_half_winner": round(half_lower, 4),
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
                    "gpu_cpu_H_diff": round(gpu_cpu_diff, 6),
                    "unseen_H5_at_winner": round(cpu_h_unseen, 4),
                    "best_m": res["best_m"],
                    "best_norm": res["best_norm"],
                    "rec_F0": f0_rec,
                    "rec_F1": res["F1"],
                    "rec_RA_hr": res["RA_hr"],
                    "rec_DEC_deg": res["DEC_deg"],
                    "p_vec": res["p_vec"],
                    "p_f72": res.get("p_f72"),
                    "H_branches": res.get("H_branches"),
                    "harmonics_re": res.get("harmonics_re"),
                    "harmonics_im": res.get("harmonics_im"),
                    "best_subset": res["best_subset"],
                    "abs_dF0_Hz": df0,
                    "abs_dF1_Hz_s": df1,
                    "sky_err_arcsec": round(sky_err_arcsec, 3),
                }
                status = "NULL_OK" if (is_null and not locked) else (
                         "RECOVERED" if fundamental_match else (
                         f"HARM({harmonic_ratio})" if harmonic_ratio else (
                         "FALSE_LOCK" if false_lock else "MISSED")))

                with lock:
                    records[idx - 1] = rec
                    done_cnt[0] += 1
                    print(f"[{done_cnt[0]:2d}/{len(cases)} GPU{gpu_id}] {case['case_id']:26s} | H_true={truth['true_H5_top1k']:6.1f} | "
                          f"trials={res['trials_run']:3d}/{args.trials} | GPU_H={res['best_H']:6.2f} (|dH|={gpu_cpu_diff:.5f}) | "
                          f"unseen={cpu_h_unseen:5.1f} | {status:10s} ({wall_s:5.1f}s)", flush=True)
                    if not args.smoke:
                        completed = [r for r in records if r is not None]
                        out_file = repo / args.out_json
                        out_file.parent.mkdir(parents=True, exist_ok=True)
                        out_file.write_text(json.dumps(summarize(completed, args, time.monotonic() - t_all0), indent=2) + "\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(worker, g) for g in range(n_gpus)]
            for f in futs:
                f.result()

    elapsed = time.monotonic() - t_all0
    summary = summarize(records, args, elapsed)
    if not args.smoke:
        out_file = repo / args.out_json
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSaved complete benchmark to {out_file}")
    print(f"Total elapsed: {elapsed:.1f}s | Max |GPU_f72 - CPU_52digit| = {summary['max_gpu_cpu_H_diff']:.6f} | False locks = {summary['false_locks']}")


def summarize(records, args, elapsed_s):
    inj = [r for r in records if r["pulsed_frac"] > 0]
    nulls = [r for r in records if r["pulsed_frac"] == 0]
    by_sweep = {}
    for r in records:
        sw = r["sweep"]
        d = by_sweep.setdefault(sw, {"total": 0, "recovered_fundamental": 0, "recovered_harmonic": 0, "false_locks": 0})
        d["total"] += 1
        if r["fundamental_recovered"]:
            d["recovered_fundamental"] += 1
        if r["harmonic_recovered"]:
            d["recovered_harmonic"] += 1
        if r["false_lock"]:
            d["false_locks"] += 1
    return {
        "benchmark": "fermi_lattice_gpu_synthetic_pulsar_injection_recovery",
        "config": {
            "base_search_seed": args.seed,
            "binary_sha256": args.binary_sha256,
            "numpy_version": np.__version__,
            "gpu_count": max(1, args.gpus),
            "prefetch": args.prefetch,
            "only_sweeps": args.only_sweeps,
            "trials_max": args.trials,
            "db_size": args.db_size,
            "heldout": True,
            "sigma_f_Hz": args.sigma_f,
            "sigma_fdot_Hz_s": args.sigma_fdot,
            "sigma_pos_deg": args.sigma_pos,
            "h_thresh": args.h_thresh,
            "gpu": records[0]["gpu"] if records else "",
        },
        "total_cases": len(records),
        "injected_cases": len(inj),
        "null_cases": len(nulls),
        "recovered_fundamental": sum(r["fundamental_recovered"] for r in inj),
        "recovered_harmonic": sum(bool(r["harmonic_recovered"]) for r in inj),
        "false_locks": sum(r["false_lock"] for r in records),
        "max_gpu_cpu_H_diff": max((r["gpu_cpu_H_diff"] for r in records), default=0.0),
        "elapsed_s": round(elapsed_s, 1),
        "by_sweep": by_sweep,
        "cases": records,
    }


if __name__ == "__main__":
    main()
