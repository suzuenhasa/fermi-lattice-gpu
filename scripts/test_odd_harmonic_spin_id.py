#!/usr/bin/env python3
"""
test_odd_harmonic_spin_id.py — Exact Conditional Covariance-Whitened Odd-Harmonic Test (T2_odd)
for Resolving Doubled-Frequency (2*F0) Lock-Ons in Near-Symmetric Double-Peaked Pulsars.

Under H0 (true fundamental at f_lock, or exact 50/50 sep=0.50 symmetry at f_lock/2),
each photon's half-frequency phase flips independently by +0.5 cycle with probability 1/2,
multiplying every odd harmonic vector g_i = [cos(2pi m phi_i), sin(2pi m phi_i)] (m=1,3,5)
by a Rademacher sign (-1)^b_i. Because g_i g_i^T is strictly invariant under phi_i -> phi_i + 0.5,
the conditional covariance Sigma = sum_i w_i^2 g_i g_i^T is exact under this fair-sign model.
With full rank and no dominant photon, chi^2_6 is an asymptotic reference for the
quadratic form. See check_odd_spin.py for conditional sign randomization.
The simulation compares fixed frequencies and does not include search selection.
"""

import csv
import json
import math
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi
import benchmark_paired_calibration as bpc


def compute_T2_odd(phases_half: np.ndarray, w: np.ndarray, harmonics=(1, 3, 5)) -> float:
    """Compute exact conditional covariance-whitened odd-harmonic Wald statistic (chi^2_{2K})."""
    cols = []
    for m in harmonics:
        ang = (2.0 * np.pi * m) * phases_half
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    G = np.stack(cols, axis=-1)  # (N, 2K)
    s = w @ G
    Sig = (G.T * (w * w)) @ G + np.eye(2 * len(harmonics)) * 1e-9
    return float(s @ np.linalg.solve(Sig, s))


def batch_eval(p: np.ndarray, w: np.ndarray):
    w2_sum = float(np.sum(w * w))
    w2 = w * w
    # Standard H5(F0) - H5(2*F0)
    a = np.exp(2j * np.pi * p)
    z = a.copy()
    v = []
    for _ in range(10):
        v.append(2.0 * np.abs((z * w).sum(1)) ** 2 / w2_sum)
        z *= a
    b = np.stack(v, axis=1)
    def H5(x): return (np.cumsum(x, axis=1) - 4 * np.arange(5)).max(axis=1)
    dH5 = H5(b[:, :5]) - H5(b[:, 1::2])
    z_odd3 = b[:, 0] + b[:, 2] + b[:, 4]

    # Exact conditional covariance-whitened T2_odd (m = 1, 3, 5 with asymptotic chi^2_6 tails)
    cols = []
    for m in (1, 3, 5):
        ang = (2.0 * np.pi * m) * p
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    G = np.stack(cols, axis=-1)
    s = np.einsum("n,bnk->bk", w, G)
    Sig = np.einsum("n,bnk,bnl->bkl", w2, G, G)
    Sig[:, np.arange(6), np.arange(6)] += 1e-9
    sol = np.linalg.solve(Sig, s[..., None])[..., 0]
    T2 = np.einsum("bk,bk->b", s, sol)
    return dH5, z_odd3, T2


def main():
    repo = Path(__file__).resolve().parent.parent
    paired = json.loads((repo / "results/paired_calibration_benchmark.json").read_text())["cases"]
    ref = next(r for r in paired if r["case_id"] == "E3_prosp_2pk_nearsym_048")
    _, _, _, _, w_all, _, _, _ = bpi.load_bary_bin(
        repo / "results/bench_backgrounds" / (ref["bg_tag"] + "_bary.bin")
    )
    top = np.sort(np.argsort(-w_all, kind="stable")[:1000])
    w = w_all[np.delete(top, ref["best_subset"])]

    rng = np.random.default_rng(20261230)
    n = 4096
    conditions = [(j / 100.0, 0.52) for j in range(43, 51)] + [(0.50, 0.50), ("1pk_true_fund", 1.0)]
    acc = {c: [[], [], []] for c in conditions}

    for i in range(0, n, 128):
        bs = min(n - i, 128)
        shape = (bs, len(w))
        mask = rng.random(shape) < 0.92 * w
        noise = rng.random(shape)
        first = rng.random(shape)
        jitter = rng.vonmises(0, 14, shape) / (2 * np.pi)
        half_flip = rng.integers(0, 2, size=shape) * 0.5
        for c in conditions:
            sep, wt = c
            if sep == "1pk_true_fund":
                p = np.where(mask, 0.5 * jitter + half_flip, noise)
            else:
                p = np.where(mask, jitter + sep * (first >= wt), noise)
            dH, zo3, t2 = batch_eval(p, w)
            acc[c][0].append(dH)
            acc[c][1].append(zo3)
            acc[c][2].append(t2)

    out_rows = []
    for c in conditions:
        dH = np.concatenate(acc[c][0])
        zo3 = np.concatenate(acc[c][1])
        t2 = np.concatenate(acc[c][2])
        lbl = "1pk_true_fund" if c[0] == "1pk_true_fund" else f"sep_{c[0]:.2f}_w_{c[1]:.2f}"
        out_rows.append({
            "condition": lbl,
            "trials": int(len(dH)),
            "H5_prefers_F0_frac": round(float((dH > 0).mean()), 6),
            "naive_Z2_odd3_ge_22p46_frac": round(float((zo3 >= 22.4577).mean()), 6),
            "whitened_T2_odd_ge_22p46_p1e3_frac": round(float((t2 >= 22.4577).mean()), 6),
            "whitened_T2_odd_ge_27p86_p1e4_frac": round(float((t2 >= 27.8563).mean()), 6),
            "median_T2_odd": round(float(np.median(t2)), 4),
        })

    out_csv = repo / "results/odd_harmonic_spin_id_sim.csv"
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    print(f"Wrote {len(out_rows)} conditions -> {out_csv}")
    for r in out_rows:
        print(f"  {r['condition']:18s} | H5={100*r['H5_prefers_F0_frac']:6.2f}% | "
              f"naive_Z2={100*r['naive_Z2_odd3_ge_22p46_frac']:6.2f}% | "
              f"T2(p=1e-3)={100*r['whitened_T2_odd_ge_22p46_p1e3_frac']:6.2f}% | "
              f"T2(p=1e-4)={100*r['whitened_T2_odd_ge_27p86_p1e4_frac']:6.2f}% | med={r['median_T2_odd']:6.2f}")


if __name__ == "__main__":
    main()
