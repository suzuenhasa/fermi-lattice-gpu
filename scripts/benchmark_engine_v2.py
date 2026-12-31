#!/usr/bin/env python3
"""
benchmark_engine_v2.py — Comprehensive Speed, Scaling, Accuracy & Bugfix Benchmark
for fermi-lattice-gpu v2 (100% Pure-GPU f96 Basis Prep + Zero-Roundtrip Sieve + 4D Polish).

Benchmarks:
  1. Speed & CPU-free comparison: Baseline (e25a7eb) vs v2 (--prep cpu, 1 & 4 threads) vs
     v2 (--prep gpu, 100% Pure-CUDA FP64_OPS=0) vs v2 (--prep gpu --polish)
  2. Multi-SM Batch Scaling: 1, 4, 8, 18, 36 trials on RTX 2070 (36 SMs)
  3. Accuracy & Basis Quality: PSR J0534+5945 + PSR J1622-7204 (--prep cpu vs --prep gpu vs --polish)
     + Extreme F0/F1 (up to 9,840 Hz and |F1|=2.5e-11 Hz/s) GPU-vs-52-digit-Decimal CPU parity
  4. Bugfix Impact Verifications:
     - Isotropic cos(DEC0) RA sky prior rescue at DEC = -72.1 deg (3.0' East offset)
     - Physical sky/frequency prefilter speedup & elimination of |DEC| > 90 deg junk vectors
     - C++ --mjd-min / --mjd-max window midpoint PEPOCH & S[1..2] recentering recovery
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, localcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi

REPO = Path(__file__).resolve().parent.parent
BIN = REPO / "fermi-lattice-gpu"

TRIAL_LINE_RE = re.compile(
    r"\[trial\s+(\d+)/(\d+)\s+\|\s+seed=(\d+)\]\s+prep=([0-9.]+)s\s+\([^)]+\)\s+\|\s+"
    r"GPU_sieve=([0-9.]+)s\s+\((\d+)\s+rds\)\s+\|\s+GPU_H=([0-9.]+)ms\s+\((\d+)\s+phys\)\s+\|\s+"
    r"eff_wall=([0-9.]+)s\s+\|\s+norm=\[([0-9.]+)\.\.([0-9.]+)\]\s+\|\s+best H=([0-9.]+)"
)


def cpu_decimal_parity(bin_path: Path, rec: dict, subset_override=None, mjd_min=0.0, mjd_max=1e9):
    raw = bin_path.read_bytes()
    n, ra0, dec0, ep = struct.unpack_from("<I3d", raw, 0)
    cols = [struct.unpack_from(f"<{n}d", raw, 28 + c * n * 8) for c in range(7)]
    w_all, mjd_all, S_all = cols[0], cols[1], cols[2:]

    ord_idx = [i for i in range(n) if mjd_min <= mjd_all[i] <= mjd_max]
    is_win = (len(ord_idx) < n) or (mjd_min > 0.0) or (mjd_max < 1e8)
    hn = min(int(rec.get("hstat_n", 1000)), len(ord_idx))
    ord_idx.sort(key=lambda i: -w_all[i])
    top_idx = sorted(ord_idx[:hn])

    h_w = [w_all[i] for i in top_idx]
    h_mjd = [mjd_all[i] for i in top_idx]
    h_S = [[S_all[p][i] for i in top_idx] for p in range(5)]

    if is_win and hn > 0:
        new_ep = 0.5 * (min(h_mjd) + max(h_mjd))
        dt = (new_ep - ep) * 86400.0
        for j in range(hn):
            s1 = h_S[1][j]
            s2 = h_S[2][j]
            h_S[1][j] = s1 - dt
            h_S[2][j] = s2 - s1 * dt + 0.5 * dt * dt

    sub = subset_override if subset_override is not None else rec.get("best_subset", [])
    excl = set(sub) if rec.get("heldout", False) else set()
    ids = [j for j in range(hn) if j not in excl]

    with localcontext() as ctx:
        ctx.prec = 52
        D = Decimal.from_float
        if "p_f72" in rec:
            pD = [D(float(t[0])) + D(float(t[1])) + D(float(t[2])) for t in rec["p_f72"]]
        else:
            pD = [D(float(x)) for x in rec["p_vec"]]
        ph = [
            float(sum(pD[k] * D(float(h_S[k][j])) for k in range(5)) % 1) % 1.0
            for j in ids
        ]

    sq = math.fsum(h_w[j] ** 2 for j in ids)
    z = 0.0
    scores, res, ims = [], [], []
    for m in range(1, 6):
        c = math.fsum(h_w[j] * math.cos(math.tau * m * ph[idx]) for idx, j in enumerate(ids))
        s = math.fsum(h_w[j] * math.sin(math.tau * m * ph[idx]) for idx, j in enumerate(ids))
        res.append(c)
        ims.append(s)
        z += 2.0 * (c * c + s * s) / sq
        scores.append(z - 4.0 * (m - 1))
    cpu_h = max(scores)
    return {
        "cpu_H": cpu_h,
        "abs_diff_H": abs(cpu_h - float(rec["best_H"])),
        "max_branch_diff": max(abs(a - b) for a, b in zip(scores, rec["H_branches"])),
        "max_phasor_diff": max(
            max(abs(a - b) for a, b in zip(res, rec["harmonics_re"])),
            max(abs(a - b) for a, b in zip(ims, rec["harmonics_im"])),
        ),
    }


def run_engine(args_list, tmpdir: Path, tag: str):
    out_json = tmpdir / f"{tag}.json"
    cmd = [str(BIN)] + args_list + ["--out-json", str(out_json)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, check=True)
    wall_s = time.perf_counter() - t0
    rec = json.loads(out_json.read_text())
    trials_parsed = []
    for line in proc.stdout.splitlines():
        m = TRIAL_LINE_RE.search(line)
        if m:
            trials_parsed.append({
                "trial": int(m.group(1)),
                "seed": int(m.group(3)),
                "prep_ms": float(m.group(4)) * 1000.0,
                "sieve_ms": float(m.group(5)) * 1000.0,
                "rounds": int(m.group(6)),
                "htest_ms": float(m.group(7)),
                "n_phys": int(m.group(8)),
                "min_norm": float(m.group(10)),
                "max_norm": float(m.group(11)),
                "best_H": float(m.group(12)),
            })
    rec["host_wall_s"] = wall_s
    rec["per_trial"] = trials_parsed
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "engine_v2_benchmark.json"))
    ap.add_argument("--scale-max", type=int, default=36, help="Max batch trials for multi-SM scaling (default: 36)")
    args = ap.parse_args()

    print("=== Fermi-Lattice-GPU v2 Comprehensive Speed, Accuracy & Scaling Benchmark ===", flush=True)
    report = {
        "baseline_e25a7eb_rtx2070": {
            "note": "Measured on RTX 2070 at commit e25a7eb (J0533+5945, DB=65536, l=42->1, BKZ-24)",
            "cold_1trial_prep_ms": 575.0,
            "sieve_ms_range": [1010.0, 1490.0],
            "sieve_ms_median": 1155.0,
            "htest_ms_median": 24.8,
            "phys_cands": 65448,
            "cold_1trial_wall_ms": 1755.0,
            "d2h_syncs_per_trial": 3200,
            "cpu_worker_threads": 4,
        },
        "accuracy_pulsars": {},
        "extreme_precision_parity": [],
        "speed_comparison_8trials": {},
        "multi_sm_scaling_pure_gpu": [],
        "bugfix_verifications": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ------------------------------------------------------------------
        # 1. Real Pulsar Recovery & Basis Quality (--prep cpu vs --prep gpu vs --polish)
        # ------------------------------------------------------------------
        print("\n[1/4] Real-Pulsar Accuracy & Basis Parity (PSR J0534+5945 & PSR J1622-7204)...", flush=True)
        j0533_bin = REPO / "results" / "J0533+5945_bary.bin"
        j0533_sub = REPO / "results" / "J0533_verify_subset.txt"
        for mode_tag, extra in [
            ("cpu_f128", ["--prep", "cpu"]),
            ("gpu_f96", ["--prep", "gpu"]),
            ("gpu_f96_polish", ["--prep", "gpu", "--polish"]),
        ]:
            rec = run_engine([
                "--input", str(j0533_bin),
                "--subset-file", str(j0533_sub),
                "--trials", "1", "--seed", "1000", "--db-size", "65536",
                "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
                "--h-thresh", "75",
            ] + extra, tmp, f"j0533_{mode_tag}")
            par = cpu_decimal_parity(j0533_bin, rec)
            t0_info = rec["per_trial"][0]
            report["accuracy_pulsars"][f"J0534+5945_{mode_tag}"] = {
                "best_H": rec["best_H"],
                "cpu_decimal_H": par["cpu_H"],
                "abs_diff_H": par["abs_diff_H"],
                "max_phasor_diff": par["max_phasor_diff"],
                "F0": rec["F0"],
                "F1": rec["F1"],
                "RA_hr": rec["RA_hr"],
                "DEC_deg": rec["DEC_deg"],
                "min_norm": t0_info["min_norm"],
                "max_norm": t0_info["max_norm"],
                "n_phys": t0_info["n_phys"],
                "prep_ms": t0_info["prep_ms"],
                "sieve_ms": t0_info["sieve_ms"],
                "htest_ms": t0_info["htest_ms"],
            }
            print(f"  J0534 [{mode_tag:14s}]: H={rec['best_H']:.6f} (CPU={par['cpu_H']:.6f}, |dH|={par['abs_diff_H']:.6f}) "
                  f"norm=[{t0_info['min_norm']:.3f}..{t0_info['max_norm']:.3f}] phys={t0_info['n_phys']} "
                  f"sieve={t0_info['sieve_ms']:.1f}ms H_ms={t0_info['htest_ms']:.1f}ms", flush=True)

        j1622_bin = REPO / "data" / "J1622-7204_bary.bin"
        j1622_sub = REPO / "data" / "seed3434_subset.txt"
        for mode_tag, extra in [
            ("cpu_f128", ["--prep", "cpu"]),
            ("gpu_f96", ["--prep", "gpu"]),
            ("gpu_f96_polish", ["--prep", "gpu", "--polish"]),
        ]:
            rec = run_engine([
                "--input", str(j1622_bin),
                "--subset-file", str(j1622_sub),
                "--trials", "1", "--seed", "3434", "--db-size", "65536",
                "--heldout", "--sigma-f", "300", "--sigma-fdot", "1e-14", "--sigma-pos", "0.05",
                "--h-thresh", "75",
            ] + extra, tmp, f"j1622_{mode_tag}")
            par = cpu_decimal_parity(j1622_bin, rec)
            t0_info = rec["per_trial"][0]
            report["accuracy_pulsars"][f"J1622-7204_{mode_tag}"] = {
                "best_H": rec["best_H"],
                "cpu_decimal_H": par["cpu_H"],
                "abs_diff_H": par["abs_diff_H"],
                "max_phasor_diff": par["max_phasor_diff"],
                "F0": rec["F0"],
                "F1": rec["F1"],
                "min_norm": t0_info["min_norm"],
                "max_norm": t0_info["max_norm"],
                "n_phys": t0_info["n_phys"],
                "prep_ms": t0_info["prep_ms"],
                "sieve_ms": t0_info["sieve_ms"],
                "htest_ms": t0_info["htest_ms"],
            }
            print(f"  J1622 [{mode_tag:14s}]: H={rec['best_H']:.6f} (CPU={par['cpu_H']:.6f}, |dH|={par['abs_diff_H']:.6f}) "
                  f"F0={rec['F0']:.9f}Hz sieve={t0_info['sieve_ms']:.1f}ms H_ms={t0_info['htest_ms']:.1f}ms", flush=True)

        # Extreme frequency & spin-down f72 phase parity tests
        sub_fixed = [int(x) for x in j0533_sub.read_text().split()]
        for label, csv in [
            ("716.36Hz_Vela_F1_-1.5e-11", "0.314159265,716.3555621,-1.56e-11,5.5629,59.761"),
            ("2615.06Hz_MSP_stress", "0.123456789,2615.0605305279496,-4.838601e-14,5.5630123456,59.7812345678"),
            ("9840.12Hz_Extreme_F1_-2.5e-11", "0.418972103,9840.123456789,-2.5e-11,5.5618,59.745"),
        ]:
            rec = run_engine([
                "--input", str(j0533_bin),
                "--subset-file", str(j0533_sub),
                "--heldout", "--eval-params", csv,
            ], tmp, f"eval_{label}")
            par = cpu_decimal_parity(j0533_bin, rec, subset_override=sub_fixed)
            item = {"label": label, "gpu_H": rec["best_H"], **par}
            report["extreme_precision_parity"].append(item)
            print(f"  Parity [{label}]: GPU={rec['best_H']:.6f} CPU={par['cpu_H']:.6f} |dH|={par['abs_diff_H']:.6f} "
                  f"max_phasor={par['max_phasor_diff']:.6f}", flush=True)

        # ------------------------------------------------------------------
        # 2. Head-to-Head 8-Trial Throughput Comparison (Null Field, No Early Stop)
        # ------------------------------------------------------------------
        print("\n[2/4] Head-to-Head 8-Trial Speed Comparison (J1814+3134 null background, DB=65536)...", flush=True)
        bg_null = REPO / "results" / "bench_backgrounds" / "J1814+3134_bary.bin"
        common_null = [
            "--input", str(bg_null),
            "--trials", "8", "--seed", "5000", "--db-size", "65536",
            "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
            "--h-thresh", "1000000",
        ]
        for cfg_name, extra in [
            ("v2_cpu_1thread", ["--prep", "cpu", "--prefetch", "1"]),
            ("v2_cpu_4threads", ["--prep", "cpu", "--prefetch", "4"]),
            ("v2_pure_gpu_f96", ["--prep", "gpu"]),
            ("v2_pure_gpu_f96_polish", ["--prep", "gpu", "--polish"]),
        ]:
            rec = run_engine(common_null + extra, tmp, f"speed8_{cfg_name}")
            ms_per_trial = (rec["wall_s"] * 1000.0) / 8.0
            avg_phys = sum(x["n_phys"] for x in rec["per_trial"]) / len(rec["per_trial"])
            report["speed_comparison_8trials"][cfg_name] = {
                "wall_s": rec["wall_s"],
                "eff_ms_per_trial": ms_per_trial,
                "avg_prep_ms": rec["avg_prep_ms"],
                "avg_sieve_ms": rec["avg_sieve_ms"],
                "avg_htest_ms": rec["avg_htest_ms"],
                "avg_phys_cands": avg_phys,
                "best_H": rec["best_H"],
            }
            print(f"  [{cfg_name:23s}]: wall={rec['wall_s']:.2f}s ({ms_per_trial:.1f} ms/trial) | "
                  f"prep={rec['avg_prep_ms']:.1f}ms sieve={rec['avg_sieve_ms']:.1f}ms "
                  f"H={rec['avg_htest_ms']:.1f}ms (phys={avg_phys:.0f}) bestH={rec['best_H']:.2f}", flush=True)

        # ------------------------------------------------------------------
        # 3. Multi-SM Batch Scaling of Pure-GPU Engine (1, 4, 8, 18, 36 trials)
        # ------------------------------------------------------------------
        batch_list = [b for b in [1, 4, 8, 18, 36] if b <= args.scale_max]
        print(f"\n[3/4] Pure-GPU Multi-SM Batch Scaling across {batch_list} trials on RTX 2070 (36 SMs)...", flush=True)
        for nb in batch_list:
            rec = run_engine([
                "--input", str(bg_null),
                "--prep", "gpu", "--prep-batch", str(nb),
                "--trials", str(nb), "--seed", "7000", "--db-size", "65536",
                "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
                "--h-thresh", "1000000",
            ], tmp, f"scale_{nb}")
            eff_ms = (rec["wall_s"] * 1000.0) / nb
            row = {
                "batch_trials": nb,
                "wall_s": rec["wall_s"],
                "eff_ms_per_trial": eff_ms,
                "avg_prep_ms_per_trial": rec["avg_prep_ms"],
                "total_batch_prep_ms": rec["avg_prep_ms"] * nb,
                "avg_sieve_ms": rec["avg_sieve_ms"],
                "avg_htest_ms": rec["avg_htest_ms"],
            }
            report["multi_sm_scaling_pure_gpu"].append(row)
            print(f"  batch={nb:2d} SMs: batch_prep={row['total_batch_prep_ms']:.1f}ms -> "
                  f"{rec['avg_prep_ms']:.1f} ms/trial prep | sieve={rec['avg_sieve_ms']:.1f}ms | "
                  f"H={rec['avg_htest_ms']:.1f}ms | total={eff_ms:.1f} ms/trial", flush=True)

        # ------------------------------------------------------------------
        # 4. Bugfix Impact Verifications
        # ------------------------------------------------------------------
        print("\n[4/4] Bugfix Impact Verifications (cos(DEC0) High-DEC Rescue, Sky Prefilter, MJD Window)...", flush=True)

        # 4A. High-Declination (DEC = -78.0 deg, 1/cos^2 = 23.1x) 618.42 Hz MSP 4.5' East-Offset Rescue
        n_bg, a0_bg, d0_bg, ep_bg, w_bg, mjd_bg, S_bg, _ = bpi.load_bary_bin(bg_null)
        S_hd = S_bg.copy()
        S_hd[3] *= math.cos(math.radians(-78.0)) / math.cos(math.radians(d0_bg))
        bg_high_dec = tmp / "bg_dec78.bin"
        bpi.write_bary_bin(bg_high_dec, a0_bg, -78.0, ep_bg, w_bg, mjd_bg, S_hd)

        inj_bin = tmp / "high_dec_east_4p5arcmin.bin"
        inj_case = {
            "inj_seed": 20261231,
            "pulsed_frac": 0.96,
            "F0": 618.421875,
            "F1": -1.8e-15,
            "offset_arcmin": 4.5,
            "azimuth_rad": math.pi / 2.0,  # Pure East offset (tests RA cos(DEC0) factor 1/cos^2(-78)=23.1x!)
            "phi0": 0.25,
            "profile": "single_very_sharp",
        }
        bpi.inject_pulsar(bg_high_dec, inj_case, inj_bin)

        rec_leg = run_engine([
            "--input", str(inj_bin), "--prep", "gpu", "--legacy-ra-prior",
            "--trials", "6", "--seed", "9100", "--db-size", "65536",
            "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
            "--h-thresh", "75",
        ], tmp, "bugfix_highdec_legacy")
        rec_iso = run_engine([
            "--input", str(inj_bin), "--prep", "gpu",
            "--trials", "6", "--seed", "9100", "--db-size", "65536",
            "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
            "--h-thresh", "75",
        ], tmp, "bugfix_highdec_isotropic")
        par_iso = cpu_decimal_parity(inj_bin, rec_iso)
        report["bugfix_verifications"]["cos_dec0_high_declination_east_4p5arcmin"] = {
            "target_dec_deg": -78.0,
            "prior_stiffness_error_without_cos2": 1.0 / (math.cos(math.radians(-78.0)) ** 2),
            "injected_F0": inj_case["F0"],
            "offset_east_arcmin": 4.5,
            "legacy_ra_prior": {
                "locked_on": rec_leg["locked_on"],
                "trials_run": rec_leg["trials_run"],
                "best_H": rec_leg["best_H"],
                "best_F0": rec_leg["F0"],
            },
            "isotropic_cos_dec0": {
                "locked_on": rec_iso["locked_on"],
                "trials_run": rec_iso["trials_run"],
                "best_H": rec_iso["best_H"],
                "cpu_decimal_H": par_iso["cpu_H"],
                "abs_diff_H": par_iso["abs_diff_H"],
                "best_F0": rec_iso["F0"],
            },
        }
        print(f"  High-DEC (-78.0d, 618.4Hz, 4.5' East) Legacy RA prior: locked={rec_leg['locked_on']} "
              f"bestH={rec_leg['best_H']:.2f} (F0={rec_leg['F0']:.4f}Hz in {rec_leg['trials_run']} trials)", flush=True)
        print(f"  High-DEC (-78.0d, 618.4Hz, 4.5' East) Isotropic cos(DEC): locked={rec_iso['locked_on']} "
              f"bestH={rec_iso['best_H']:.2f} (F0={rec_iso['F0']:.6f}Hz in {rec_iso['trials_run']} trials)", flush=True)

        # 4B. Physical Sky & Frequency Prefilter Comparison (unfiltered vs filtered)
        rec_unfilt = run_engine([
            "--input", str(bg_null), "--prep", "gpu",
            "--max-f", "0", "--max-sky-deg", "-1",
            "--trials", "2", "--seed", "5000", "--db-size", "65536",
            "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
            "--h-thresh", "1000000",
        ], tmp, "bugfix_prefilter_off")
        rec_filt = run_engine([
            "--input", str(bg_null), "--prep", "gpu",
            "--max-f", "5000", "--max-sky-deg", "2.5",
            "--trials", "2", "--seed", "5000", "--db-size", "65536",
            "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
            "--h-thresh", "1000000",
        ], tmp, "bugfix_prefilter_on")
        uf_phys = sum(x["n_phys"] for x in rec_unfilt["per_trial"]) / 2.0
        fl_phys = sum(x["n_phys"] for x in rec_filt["per_trial"]) / 2.0
        report["bugfix_verifications"]["physical_sky_freq_prefilter"] = {
            "unfiltered_avg_cands": uf_phys,
            "filtered_avg_cands": fl_phys,
            "rejected_unphysical_pct": 100.0 * (1.0 - fl_phys / max(1.0, uf_phys)),
            "unfiltered_htest_ms": rec_unfilt["avg_htest_ms"],
            "filtered_htest_ms": rec_filt["avg_htest_ms"],
            "unfiltered_DEC_deg": rec_unfilt["DEC_deg"],
            "filtered_DEC_deg": rec_filt["DEC_deg"],
        }
        print(f"  Prefilter OFF: cands={uf_phys:.0f}, H_ms={rec_unfilt['avg_htest_ms']:.1f}ms, win_DEC={rec_unfilt['DEC_deg']:.2f}d | "
              f"ON: cands={fl_phys:.0f} (-{100.0*(1.0-fl_phys/max(1.0,uf_phys)):.1f}%), H_ms={rec_filt['avg_htest_ms']:.1f}ms, win_DEC={rec_filt['DEC_deg']:.2f}d",
              flush=True)

        # 4C. C++ --mjd-min / --mjd-max Window Midpoint Recentering Check
        inj_win_bin = tmp / "win_inj.bin"
        bpi.inject_pulsar(bg_null, {
            "inj_seed": 20261232, "pulsed_frac": 0.98, "F0": 184.375, "F1": -8.0e-15,
            "offset_arcmin": 0.8, "azimuth_rad": 0.5, "phi0": 0.1, "profile": "single_very_sharp",
        }, inj_win_bin)
        rec_win = run_engine([
            "--input", str(inj_win_bin), "--prep", "gpu",
            "--mjd-min", "54800", "--mjd-max", "58800",
            "--trials", "6", "--seed", "4200", "--db-size", "65536",
            "--heldout", "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
            "--h-thresh", "75",
        ], tmp, "bugfix_mjd_window")
        par_win = cpu_decimal_parity(inj_win_bin, rec_win, mjd_min=54800.0, mjd_max=58800.0)
        report["bugfix_verifications"]["cpp_mjd_window_recentering"] = {
            "mjd_window": [54800.0, 58800.0],
            "original_epoch_mjd": ep_bg,
            "recentered_epoch_mjd": rec_win["epoch_mjd"],
            "locked_on": rec_win["locked_on"],
            "trials_run": rec_win["trials_run"],
            "best_H": rec_win["best_H"],
            "cpu_decimal_H": par_win["cpu_H"],
            "abs_diff_H": par_win["abs_diff_H"],
            "F0": rec_win["F0"],
        }
        print(f"  Window [54800, 58800]: epoch={ep_bg:.1f}->{rec_win['epoch_mjd']:.3f} MJD | locked={rec_win['locked_on']} (trial {rec_win['trials_run']}) | "
              f"GPU H={rec_win['best_H']:.4f} (CPU={par_win['cpu_H']:.4f}, |dH|={par_win['abs_diff_H']:.6f})", flush=True)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[done] Saved complete benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
