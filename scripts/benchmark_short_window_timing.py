#!/usr/bin/env python3
"""
benchmark_short_window_timing.py — Full-Span (18.4 yr) vs Short-Window W2 (3.68 yr)
Spin-Down, Timing-Noise (F2), and Midpoint-Glitch (Delta-F) Injection Calibration.

Directly tests blind GPU recovery on real FL16Y J1704.8-4030 backgrounds (18.4-yr full span vs
rebuilt 2,000-photon W2 TT MJD [56026, 57370) window) holding F0, sky offset, phi0, pulsed fraction,
pulse membership mask, von Mises phase draws, and search seeds IDENTICAL across all variants within
each span:
  1. ctrl_f1_5e-14   : F1 = -5.0e-14 Hz/s, F2 = 0, glitch = 0
  2. f1_1.5e-13      : F1 = -1.5e-13 Hz/s, F2 = 0, glitch = 0
  3. f1_5.0e-13      : F1 = -5.0e-13 Hz/s, F2 = 0, glitch = 0
  4. curv_f2_2.4e-25 : F1 = -5.0e-14 Hz/s, F2 = +2.4e-25 Hz/s^2, glitch = 0
  5. curv_f2_6.0e-25 : F1 = -5.0e-14 Hz/s, F2 = +6.0e-25 Hz/s^2, glitch = 0
  6. glitch_1.48e-8  : F1 = -5.0e-14 Hz/s, F2 = 0, midpoint step Delta-F = +1.48e-8 Hz at t = 0

Also includes a 4-case wider-prior short-window arm (W2, sigma_fdot = 5e-13 Hz/s) spanning
|F1| = 5e-14, 1.5e-13, 5e-13, and 1.5e-12 Hz/s.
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
from decimal import Decimal, getcontext
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi
import benchmark_paired_calibration as bpc


def eval_exact_perturbed_phases(p_base, S, f2=0.0, glitch_df=0.0):
    """Evaluate exact unwrapped phase modulo 1 including cubic F2 and midpoint glitch Delta-F."""
    getcontext().prec = 52
    phi0, f0, f1, f0_dra, f0_ddec = [Decimal(str(x)) for x in p_base]
    d_f2 = Decimal(str(f2)) / Decimal(6)
    d_gl = Decimal(str(glitch_df))
    n = S.shape[1]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        t = Decimal.from_float(float(S[1, i]))
        t2_half = Decimal.from_float(float(S[2, i]))
        s3 = Decimal.from_float(float(S[3, i]))
        s4 = Decimal.from_float(float(S[4, i]))
        ph = phi0 + f0 * t + f1 * t2_half + f0_dra * s3 + f0_ddec * s4
        if f2 != 0.0:
            ph += d_f2 * t * t * t
        if glitch_df != 0.0 and t > 0:
            ph += d_gl * t
        out[i] = float(ph - int(ph.to_integral_value(rounding="ROUND_FLOOR")))
    return out


def best_quadratic_fit_params(p_base, S_sub, w_sub, f2=0.0, glitch_df=0.0):
    """Weighted least-squares quadratic (dphi0, dF0, dF1) absorbing F2 or midpoint glitch."""
    # Phase residuals are unwrapped. This is not an H-statistic maximizer.
    t = np.asarray(S_sub[1], dtype=np.float64)
    pert = np.zeros_like(t)
    if f2 != 0.0:
        pert += (f2 / 6.0) * (t ** 3)
    if glitch_df != 0.0:
        pert += np.where(t > 0.0, glitch_df * t, 0.0)
    if np.all(pert == 0.0):
        return list(p_base), 0.0
    # With seconds spanning years, the quadratic column is ~1e16 times
    # the intercept. Default least-squares rank truncation can drop it.
    scale = float(np.max(np.abs(t)))
    u = t / scale  # a nonzero perturbation implies scale > 0
    A = np.column_stack([np.ones_like(u), u, 0.5 * u * u])
    w = np.asarray(w_sub, dtype=np.float64)
    W = w ** 2
    coef, _, rank, _ = np.linalg.lstsq(A * w[:, None], pert * w, rcond=None)
    if rank != 3:
        raise ValueError("Quadratic phase fit needs three distinct weighted times")
    res = pert - A @ coef
    rms = float(np.sqrt(np.sum(W * res * res) / np.sum(W)))
    p_quad = list(p_base)
    p_quad[0] += float(coef[0])
    p_quad[1] += float(coef[1] / scale)
    p_quad[2] += float(coef[2] / (scale * scale))
    return p_quad, rms


def inject_timing_case(bg_path: Path, case: dict, out_path: Path):
    """Inject pulsar with exact (F0, F1, F2, midpoint glitch_dF) holding realization paired."""
    n, a0, d0, ep, w, mjd, S, bg_sha = bpi.load_bary_bin(bg_path)
    fp = float(case["pulsed_frac"])
    f0 = float(case["F0"])
    f1 = float(case["F1"])
    f2 = float(case["F2"])
    glitch_df = float(case["glitch_dF"])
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

    rng = np.random.default_rng(case["realization_seed"])
    pulsed_mask = rng.random(n) < (w * fp)
    n_pulsed = int(pulsed_mask.sum())
    ph_tgt = bpc.sample_profile_custom(rng, n_pulsed, case["profile_spec"])
    ph_orig = eval_exact_perturbed_phases(p_true, S_out[:, pulsed_mask], f2=f2, glitch_df=glitch_df)
    dphi = ((ph_tgt - ph_orig + 0.5) % 1.0) - 0.5

    idxs = np.flatnonzero(pulsed_mask)
    for k, i in enumerate(idxs):
        ti = S_out[1, i]
        g_loc = glitch_df if ti > 0.0 else 0.0
        f_inst = f0 + f1 * ti + 0.5 * f2 * ti * ti + g_loc
        dt = dphi[k] / f_inst
        for _ in range(3):
            t_new = ti + dt
            g_new = glitch_df if t_new > 0.0 else 0.0
            d_ph = (f0 * dt + 0.5 * f1 * (t_new * t_new - ti * ti) +
                    (f2 / 6.0) * (t_new ** 3 - ti ** 3) +
                    (g_new * t_new - g_loc * ti))
            fp_new = f0 + f1 * t_new + 0.5 * f2 * t_new * t_new + g_new
            dt -= (d_ph - dphi[k]) / fp_new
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
    pool120 = w_ord[:120]

    ph_exact = eval_exact_perturbed_phases(p_true, S_out[:, top1k], f2=f2, glitch_df=glitch_df)
    h_exact_1k = bpi.eval_h5(ph_exact, w_out[top1k])[0]

    p_quad, quad_rms = best_quadratic_fit_params(p_true, S_out[:, top1k], w_out[top1k], f2=f2, glitch_df=glitch_df)
    ph_quad_1k = bpi.eval_phases_decimal(p_quad, S_out[:, top1k])
    h_quad_1k = bpi.eval_h5(ph_quad_1k, w_out[top1k])[0]

    return {
        "bg_sha256": bg_sha,
        "span_yr": round(float((mjd_out[-1] - mjd_out[0]) / 365.25), 3),
        "ra0_hr": a0,
        "dec0_deg": d0,
        "epoch_mjd": ep,
        "ra_true_hr": ra_true,
        "dec_true_deg": dec_true,
        "p_true": p_true,
        "p_best_quad": p_quad,
        "quad_residual_rms_cycles": round(quad_rms, 6),
        "mean_w120": round(float(w_out[pool120].mean()), 4),
        "n_pulsed_pool120": int(pulsed_mask[pool120].sum()),
        "true_H5_exact_top1k": round(h_exact_1k, 4),
        "true_H5_best_quad_top1k": round(h_quad_1k, 4),
    }


def build_cases():
    """
    16 runs paired within each span on real J1704-4030 full-span (18.4 yr) vs W2 (3.68 yr):
      - 6 paired variants on full_18yr (sigma_f=50, sigma_fdot=5e-14)
      - 6 paired variants on short_w2  (sigma_f=50, sigma_fdot=5e-14)
      - 4 wider-prior spin-down variants on short_w2 (sigma_f=50, sigma_fdot=5e-13)
    """
    variants = [
        ("ctrl_f1_5e-14",   -5.0e-14, 0.0,     0.0),
        ("f1_1.5e-13",      -1.5e-13, 0.0,     0.0),
        ("f1_5.0e-13",      -5.0e-13, 0.0,     0.0),
        ("curv_f2_2.4e-25", -5.0e-14, 2.4e-25, 0.0),
        ("curv_f2_6.0e-25", -5.0e-14, 6.0e-25, 0.0),
        ("glitch_1.48e-8",  -5.0e-14, 0.0,     1.48e-8),
    ]
    wider_variants = [
        ("ctrl_f1_5e-14",   -5.0e-14, 0.0, 0.0),
        ("f1_1.5e-13",      -1.5e-13, 0.0, 0.0),
        ("f1_5.0e-13",      -5.0e-13, 0.0, 0.0),
        ("f1_1.5e-12_vela", -1.5e-12, 0.0, 0.0),
    ]

    common = dict(
        pulsed_frac=0.88, F0=12.418372, offset_arcmin=1.2, azimuth_rad=1.73, phi0=0.14,
        profile="single_sharp_k12", profile_spec={"kind": "single", "kappa": 12.0},
        sigma_f=50.0, sigma_pos=0.06, db_size=65536,
    )
    cases = []
    # Arm 1: Full 18.4-yr span (sigma_fdot=5e-14), shared W2 realization & search seed
    for vname, f1, f2, gdf in variants:
        cases.append({
            **common,
            "arm": "full_18yr_sfd5e-14",
            "variant": vname,
            "case_id": f"SW_full_{vname}",
            "bg_key": "j1704_full",
            "F1": f1, "F2": f2, "glitch_dF": gdf,
            "sigma_fdot": 5.0e-14,
            "realization_seed": 994411,
            "search_seed": 600000,
        })
    # Arm 2: Short 3.68-yr W2 window (sigma_fdot=5e-14), shared W2 realization & search seed
    for vname, f1, f2, gdf in variants:
        cases.append({
            **common,
            "arm": "w2_3p7yr_sfd5e-14",
            "variant": vname,
            "case_id": f"SW_w2_{vname}",
            "bg_key": "j1704_w2",
            "F1": f1, "F2": f2, "glitch_dF": gdf,
            "sigma_fdot": 5.0e-14,
            "realization_seed": 994422,
            "search_seed": 610000,
        })
    # Arm 3: Short 3.68-yr W2 window with 10x wider spin-down prior (sigma_fdot=5e-13)
    for vname, f1, f2, gdf in wider_variants:
        cases.append({
            **common,
            "arm": "w2_3p7yr_sfd5e-13",
            "variant": vname,
            "case_id": f"SW_w2wide_{vname}",
            "bg_key": "j1704_w2",
            "F1": f1, "F2": f2, "glitch_dF": gdf,
            "sigma_fdot": 5.0e-13,
            "realization_seed": 994422,
            "search_seed": 610000,
        })
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="./fermi-lattice-gpu")
    ap.add_argument("--full-bg", required=True, help="Full-span J1704-4030_bary.bin")
    ap.add_argument("--w2-bg", required=True, help="Window W2 J1704-4030_w2_bary.bin")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--h-thresh", type=float, default=75.0)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--out-json", default="results/short_window_timing_calibration.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    bin_exe = Path(args.binary)
    if not bin_exe.is_absolute():
        bin_exe = repo / bin_exe
    bin_sha = hashlib.sha256(bin_exe.read_bytes()).hexdigest()
    bg_map = {"j1704_full": Path(args.full_bg), "j1704_w2": Path(args.w2_bg)}

    cases = build_cases()
    n_gpus = max(1, args.gpus)
    print(f"=== Short-Window vs Full-Span Timing Calibration (paired within each span) ({len(cases)} cases, {args.trials} trials, {n_gpus} GPUs) ===", flush=True)

    t0_all = time.monotonic()
    records = [None] * len(cases)
    lock = threading.Lock()
    done_cnt = [0]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        prepared = []
        for idx, case in enumerate(cases, 1):
            inj_bin = td_path / f"{case['case_id']}.bin"
            truth = inject_timing_case(bg_map[case["bg_key"]], case, inj_bin)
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
                unseen1k = np.sort(w_ord[1000:])
                sub = res["best_subset"]
                excl = set(sub)
                use920 = np.array([top1k[i] for i in range(1000) if i not in excl], dtype=np.int64)

                ph_920 = bpi.eval_phases_decimal(res["p_vec"], S[:, use920], p_f72=res["p_f72"])
                cpu_h920 = bpi.eval_h5(ph_920, w[use920])[0]
                ph_un = bpi.eval_phases_decimal(res["p_vec"], S[:, unseen1k], p_f72=res["p_f72"])
                cpu_h_un = bpi.eval_h5(ph_un, w[unseen1k])[0]

                locked = bool(res["locked_on"])
                f0_rec = res["F0"]
                f0_ref = truth["p_best_quad"][1]
                # Match within 1e-3 Hz of best-fit quadratic frequency (fundamental or 2x harmonic)
                fund_ok = locked and (abs(f0_rec - f0_ref) < 1e-3)
                harm = "2/1" if (locked and not fund_ok and abs(f0_rec - 2.0 * f0_ref) < 2e-3) else None
                false_lk = locked and not fund_ok and harm is None

                rec = {
                    **case, **truth,
                    "best_seed": res["best_seed"],
                    "injected_sha256": inj_sha,
                    "gpu": res["gpu"],
                    "trials_max": args.trials,
                    "trials_run": res["trials_run"],
                    "wall_s": round(wall_s, 2),
                    "avg_sieve_ms": res["avg_sieve_ms"],
                    "locked_on": locked,
                    "fundamental_recovered": fund_ok,
                    "harmonic_recovered": harm,
                    "false_lock": false_lk,
                    "gpu_best_H": res["best_H"],
                    "cpu_best_H": round(cpu_h920, 6),
                    "gpu_cpu_H_diff": round(abs(res["best_H"] - cpu_h920), 6),
                    "unseen_H5": round(cpu_h_un, 4),
                    "rec_F0": f0_rec,
                    "rec_F1": res["F1"],
                    "rec_RA_hr": res["RA_hr"],
                    "rec_DEC_deg": res["DEC_deg"],
                    "p_vec": res["p_vec"],
                    "p_f72": res["p_f72"],
                    "best_subset": sub,
                }
                st = "HIT" if fund_ok else (f"HARM({harm})" if harm else ("FALSE" if false_lk else "MISS"))
                with lock:
                    records[idx - 1] = rec
                    done_cnt[0] += 1
                    print(f"[{done_cnt[0]:2d}/{len(cases)} GPU{gpu_id}] {case['case_id']:26s} | tr={res['trials_run']:3d} | "
                          f"H_quad={truth['true_H5_best_quad_top1k']:6.1f} | gpuH={res['best_H']:6.1f} (un={cpu_h_un:5.1f}) | {st} ({wall_s:4.1f}s)", flush=True)
                    comp = [r for r in records if r is not None]
                    out_p = repo / args.out_json
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps({
                        "benchmark": "fermi_short_window_timing_calibration_v1",
                        "config": {
                            "trials_max": args.trials, "h_thresh": args.h_thresh, "heldout": True,
                            "binary_sha256": bin_sha, "gpu": comp[0]["gpu"], "gpu_count": n_gpus,
                        },
                        "total_cases": len(comp),
                        "false_locks": sum(r["false_lock"] for r in comp),
                        "max_gpu_cpu_H_diff": max(r["gpu_cpu_H_diff"] for r in comp),
                        "elapsed_s": round(time.monotonic() - t0_all, 1),
                        "cases": comp,
                    }, indent=2) + "\n")

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as pool:
            for f in [pool.submit(worker, g) for g in range(n_gpus)]:
                f.result()

    print(f"\nSaved short-window timing calibration -> {repo / args.out_json} ({time.monotonic()-t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
