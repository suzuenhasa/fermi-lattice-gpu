#!/usr/bin/env python3
"""
benchmark_int8_vs_fp16.py — Head-to-Head INT8-IMMA vs FP16-WMMA Sieve Speed,
36-SM Scaling, Real-Pulsar Parity & Blind Injection-Recovery Sensitivity Benchmark.
"""

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import benchmark_engine_v2 as bev2
import benchmark_pulsar_injection as bpi


def main():
    bg_null = REPO / "results/bench_backgrounds/J1814+3134_bary.bin"
    j0533_bin = REPO / "results/J0533+5945_bary.bin"
    j0533_sub = REPO / "results/J0533_verify_subset.txt"
    j1622_bin = REPO / "data/J1622-7204_bary.bin"
    j1622_sub = REPO / "data/seed3434_subset.txt"

    out = {
        "pulsars": {},
        "throughput_8trials": {},
        "throughput_36trials": {},
        "blind_sensitivity_8cases": {},
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        print("\n=== A. Real-Pulsar Accuracy: FP16-WMMA vs INT8-IMMA (Pure-GPU f96) ===", flush=True)
        for p_name, b_p, s_p, sf, sp, seed in [
            ("J0534+5945_heldout", j0533_bin, j0533_sub, "350", "0.06", "1000"),
            ("J1622-7204_heldout", j1622_bin, j1622_sub, "300", "0.05", "3434"),
        ]:
            for sm in ["fp16", "int8"]:
                for pol_tag, pol_arg in [("", []), ("_polish", ["--polish"])]:
                    key = f"{p_name}_{sm}{pol_tag}"
                    r = bev2.run_engine([
                        "--input", str(b_p), "--subset-file", str(s_p),
                        "--prep", "gpu", "--sieve", sm,
                        "--trials", "1", "--seed", seed, "--db-size", "65536",
                        "--heldout", "--sigma-f", sf, "--sigma-fdot", "1e-14", "--sigma-pos", sp,
                        "--h-thresh", "75",
                    ] + pol_arg, tmp, key)
                    par = bev2.cpu_decimal_parity(b_p, r)
                    t0 = r["per_trial"][0]
                    out["pulsars"][key] = {
                        "best_H": r["best_H"], "cpu_H": par["cpu_H"], "abs_diff_H": par["abs_diff_H"],
                        "F0": r["F0"], "F1": r["F1"], "min_norm": t0["min_norm"], "max_norm": t0["max_norm"],
                        "sieve_ms": t0["sieve_ms"], "htest_ms": t0["htest_ms"],
                    }
                    print(f"  {key:30s}: H={r['best_H']:10.6f} (|dH|={par['abs_diff_H']:.6f}) "
                          f"F0={r['F0']:.10f} norm=[{t0['min_norm']:.3f}..{t0['max_norm']:.3f}] sieve={t0['sieve_ms']:.1f}ms",
                          flush=True)

        print("\n=== B. Sustained Throughput: 8-Trial & 36-Trial Full-SM Pure-GPU + 4-Core CPU ===", flush=True)
        for n_tr, bucket in [(8, "throughput_8trials"), (36, "throughput_36trials")]:
            for tag, extra in [
                ("pure_gpu_fp16", ["--prep", "gpu", "--sieve", "fp16"]),
                ("pure_gpu_int8", ["--prep", "gpu", "--sieve", "int8"]),
                ("cpu4_int8",     ["--prep", "cpu", "--prefetch", "4", "--sieve", "int8"]),
            ]:
                r = bev2.run_engine([
                    "--input", str(bg_null), "--trials", str(n_tr), "--seed", "7000",
                    "--db-size", "65536", "--heldout",
                    "--sigma-f", "350", "--sigma-fdot", "1e-14", "--sigma-pos", "0.06",
                    "--h-thresh", "1000000",
                ] + extra, tmp, f"tp_{n_tr}_{tag}")
                eff = r["wall_s"] * 1000.0 / n_tr
                out[bucket][tag] = {
                    "wall_s": r["wall_s"], "eff_ms_per_trial": eff,
                    "avg_prep_ms": r["avg_prep_ms"], "avg_sieve_ms": r["avg_sieve_ms"],
                    "avg_htest_ms": r["avg_htest_ms"], "best_H": r["best_H"],
                }
                print(f"  [{n_tr:2d} trials | {tag:14s}]: wall={r['wall_s']:5.2f}s -> {eff:6.1f} ms/trial "
                      f"(prep={r['avg_prep_ms']:5.1f}ms, sieve={r['avg_sieve_ms']:5.1f}ms, H={r['avg_htest_ms']:4.1f}ms, maxNullH={r['best_H']:.2f})",
                      flush=True)

        print("\n=== C. Blind Multi-Trial Injection-Recovery Sensitivity Parity (8 Cases, 15 Trials Each) ===", flush=True)
        cases = [
            ("msp_312Hz_mod",     {"inj_seed": 801, "pulsed_frac": 0.85, "F0": 312.45, "F1": -2.1e-15, "offset_arcmin": 1.5, "azimuth_rad": 0.4,  "phi0": 0.1, "profile": "single_sharp"}),
            ("msp_740Hz_fast",    {"inj_seed": 802, "pulsed_frac": 0.88, "F0": 740.12, "F1": -6.0e-15, "offset_arcmin": 1.2, "azimuth_rad": 1.2,  "phi0": 0.3, "profile": "single_very_sharp"}),
            ("young_14Hz_fdot",   {"inj_seed": 803, "pulsed_frac": 0.88, "F0": 14.28,  "F1": -3.5e-14, "offset_arcmin": 2.0, "azimuth_rad": 2.1,  "phi0": 0.2, "profile": "single_medium"}),
            ("double_peak_161Hz", {"inj_seed": 804, "pulsed_frac": 0.90, "F0": 161.82, "F1": -4.0e-15, "offset_arcmin": 1.0, "azimuth_rad": 0.8,  "phi0": 0.4, "profile": "double_sharp"}),
            ("borderline_78pct",  {"inj_seed": 805, "pulsed_frac": 0.78, "F0": 95.60,  "F1": -1.2e-15, "offset_arcmin": 1.8, "azimuth_rad": 1.9,  "phi0": 0.0, "profile": "single_sharp"}),
            ("sky_off_3p6arcmin", {"inj_seed": 806, "pulsed_frac": 0.90, "F0": 218.75, "F1": -5.0e-15, "offset_arcmin": 3.6, "azimuth_rad": 1.57, "phi0": 0.2, "profile": "single_sharp"}),
            ("broad_pulse_64Hz",  {"inj_seed": 807, "pulsed_frac": 0.92, "F0": 64.15,  "F1": -3.0e-15, "offset_arcmin": 0.9, "azimuth_rad": 2.7,  "phi0": 0.3, "profile": "single_broad"}),
            ("null_blank_ctrl",   {"inj_seed": 808, "pulsed_frac": 0.00, "F0": 100.0,  "F1": 0.0,      "offset_arcmin": 0.0, "azimuth_rad": 0.0,  "phi0": 0.0, "profile": "single_sharp"}),
        ]
        hits_fp16, hits_int8 = 0, 0
        for cname, cdict in cases:
            ib = tmp / f"{cname}.bin"
            bpi.inject_pulsar(bg_null, cdict, ib)
            row = {}
            for sm in ["fp16", "int8"]:
                r = bev2.run_engine([
                    "--input", str(ib), "--prep", "gpu", "--sieve", sm,
                    "--trials", "15", "--seed", "3000", "--db-size", "65536", "--heldout",
                    "--sigma-f", "350", "--sigma-fdot", "5e-14", "--sigma-pos", "0.06",
                    "--h-thresh", "75",
                ], tmp, f"sens_{cname}_{sm}")
                row[sm] = {
                    "locked": r["locked_on"], "trials_run": r["trials_run"],
                    "best_H": r["best_H"], "F0": r["F0"], "avg_sieve_ms": r["avg_sieve_ms"],
                }
            if cdict["pulsed_frac"] > 0:
                hits_fp16 += int(row["fp16"]["locked"])
                hits_int8 += int(row["int8"]["locked"])
            out["blind_sensitivity_8cases"][cname] = row
            print(f"  {cname:18s}: FP16 lock={str(row['fp16']['locked']):5s} (t={row['fp16']['trials_run']:2d}, H={row['fp16']['best_H']:6.1f}, {row['fp16']['avg_sieve_ms']:5.0f}ms) | "
                  f"INT8 lock={str(row['int8']['locked']):5s} (t={row['int8']['trials_run']:2d}, H={row['int8']['best_H']:6.1f}, {row['int8']['avg_sieve_ms']:5.0f}ms)",
                  flush=True)
        out["blind_sensitivity_summary"] = {"fp16_hits_of_7": hits_fp16, "int8_hits_of_7": hits_int8}
        print(f"  SUMMARY: FP16={hits_fp16}/7 hits, INT8={hits_int8}/7 hits, "
              f"Null FPs: FP16={int(out['blind_sensitivity_8cases']['null_blank_ctrl']['fp16']['locked'])}, "
              f"INT8={int(out['blind_sensitivity_8cases']['null_blank_ctrl']['int8']['locked'])}",
              flush=True)

    out_path = REPO / "results/int8_vs_fp16_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
