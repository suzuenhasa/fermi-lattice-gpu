#!/usr/bin/env python3
"""
stress_test_spin_id.py — High-N Null Calibration, Post-Selection Validity,
Exposure-Modulation Symmetry-Breaking, Correlated-Event, and Timing-Drift Stress Tests.

Directly addresses the remaining statistical limitations of the v2 spin-identification study
using the 6 completely unseen GTI-clean Fermi-LAT backgrounds (results/bench_backgrounds_v3/):
  S1 (24,000 exact nulls across all 6 unseen fields):
       12,000 exact-symmetric double-peaks (sep=0.50, 50/50) + 12,000 single-peak fundamentals.
       Measures Stage-1 empirical Type-I error at exact nominal alpha_1 = 0.001 (B_1 = 9,999,
       so p <= 0.001 is ge <= 9 -> exact level 0.001000), end-to-end joint Stage 1 + Stage 2
       false confirmation rate, AND post-selection Stage 2 conditional calibration on genuine
       nulls that pass Stage 1 (both at relaxed p_1 <= 0.05 -> ~1,200 selected nulls and strict
       p_1 <= 0.001).
  S2 (Exposure-modulation symmetry-breaking stress test):
       Applies coherent rate modulation 1 + eps * cos(2*pi*F*t + psi) at the candidate half-spin
       F = R/2 to exact-symmetric (0.50, 50/50, kappa=14) nulls across eps in
       {0.00, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35} (1,024 realizations per eps) on J1823 & J0039,
       quantifying Stage 1 & Stage 2 false-confirmation inflation when sign symmetry is broken.
       Also measures the actual Fourier amplitude of real Fermi-LAT timestamps at pulsar
       frequencies (1..500 Hz) across all 6 unseen fields.
  S3 (Correlated / clustered-event stress test):
       Forces a fraction rho in {0.00, 0.05, 0.10, 0.25, 0.50} of photons to arrive in
       same-parity correlated pairs (violating independent fair flips) on exact-symmetric nulls
       (1,024 realizations per rho), measuring exact Type-I inflation of Stage 1 and Stage 2.
  S4 (Timing-drift split comparison: rank-interleaved vs chronological holdout):
       Applies systematic frequency drift dF * T_span in {0.0, 0.10, 0.25, 0.50, 0.75, 1.00}
       cycles across the 18.4-year span to asymmetric (0.48, 52/48, kappa=14, 25) and null
       (0.50, 50/50, kappa=14) signals (1,024 realizations per drift), contrasting weight-rank
       interleaved confirm_odd500 against a chronological last-500 holdout.
"""

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_pulsar_injection as bpi
import benchmark_prospective_v3_unseen as v3


_STRESS_CPP = r"""
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

extern "C" {

// Exact conditional sign-flip count for T^2_odd (rank k <= 10) using internal splitmix64 PRNG.
// tab: [nblocks, 256, k] contiguous double
// t_obs: observed T^2
// Returns count ge (0..draws).
int count_t2_ge(const double* __restrict__ tab,
                int nblocks,
                int k,
                int draws,
                uint64_t seed,
                double t_obs) {
    const int block_stride = 256 * k;
    const double thresh = t_obs - 1e-10;
    uint64_t st = seed;
    int ge = 0;
    for (int i = 0; i < draws; ++i) {
        double acc[10] = {0,0,0,0,0,0,0,0,0,0};
        uint64_t r = 0;
        int avail = 0;
        for (int b = 0; b < nblocks; ++b) {
            if (avail == 0) { r = splitmix64(st); avail = 8; }
            uint8_t code = (uint8_t)(r & 0xFFu);
            r >>= 8;
            --avail;
            const double* p = tab + (size_t)b * (size_t)block_stride + (size_t)code * (size_t)k;
            for (int c = 0; c < k; ++c) acc[c] += p[c];
        }
        double t2 = 0.0;
        for (int c = 0; c < k; ++c) t2 += acc[c] * acc[c];
        if (t2 >= thresh) ++ge;
    }
    return ge;
}

// Exact conditional sign-flip count for D = H10(R/2) - H5(R) AND T10 simultaneously.
// tab: [nblocks, 256, r] contiguous double (basis Q)
// r_map: [r, 10] contiguous double (maps Q-coords to interleaved odd harmonic sums)
// base5: [5] contiguous double (precomputed even-harmonic branch bases)
// Outputs: out_counts[0]=ge_D, out_counts[1]=ge_T10, out_counts[2]=gt_H5rep
void count_d_and_t10(const double* __restrict__ tab,
                     const double* __restrict__ r_map,
                     const double* __restrict__ base5,
                     double sc,
                     int nblocks,
                     int r,
                     int draws,
                     uint64_t seed,
                     double h10_obs,
                     double h5_rep,
                     double t10_obs,
                     int* __restrict__ out_counts) {
    const int block_stride = 256 * r;
    const double th_h10 = h10_obs - 1e-10;
    const double th_t10 = t10_obs - 1e-10;
    uint64_t st = seed;
    int ge_d = 0, ge_t10 = 0, gt_zero = 0;
    for (int i = 0; i < draws; ++i) {
        double acc[10] = {0,0,0,0,0,0,0,0,0,0};
        uint64_t rv = 0;
        int avail = 0;
        for (int b = 0; b < nblocks; ++b) {
            if (avail == 0) { rv = splitmix64(st); avail = 8; }
            uint8_t code = (uint8_t)(rv & 0xFFu);
            rv >>= 8;
            --avail;
            const double* p = tab + (size_t)b * (size_t)block_stride + (size_t)code * (size_t)r;
            for (int c = 0; c < r; ++c) acc[c] += p[c];
        }
        double t10 = 0.0;
        for (int c = 0; c < r; ++c) t10 += acc[c] * acc[c];
        if (t10 >= th_t10) ++ge_t10;

        // odd_sums = acc @ r_map (length 10 = 5 complex numbers)
        double cum = 0.0;
        double hmax = -1e300;
        for (int m = 0; m < 5; ++m) {
            double re = 0.0, im = 0.0;
            for (int c = 0; c < r; ++c) {
                re += acc[c] * r_map[c * 10 + 2 * m];
                im += acc[c] * r_map[c * 10 + 2 * m + 1];
            }
            cum += (re * re + im * im) * sc;
            double v = cum + base5[m];
            if (v > hmax) hmax = v;
        }
        if (hmax >= th_h10) ++ge_d;
        if (hmax > h5_rep) ++gt_zero;
    }
    out_counts[0] = ge_d;
    out_counts[1] = ge_t10;
    out_counts[2] = gt_zero;
}

// Fast 1D directional sign-flip count for Z = sum_i s_i u_i.
int count_dir_ge(const double* __restrict__ tab,
                 int nblocks,
                 int draws,
                 uint64_t seed,
                 double z_obs) {
    const double thresh = z_obs - 1e-10;
    uint64_t st = seed;
    int ge = 0;
    for (int i = 0; i < draws; ++i) {
        double s = 0.0;
        uint64_t rv = 0;
        int avail = 0;
        for (int b = 0; b < nblocks; ++b) {
            if (avail == 0) { rv = splitmix64(st); avail = 8; }
            uint8_t code = (uint8_t)(rv & 0xFFu);
            rv >>= 8;
            --avail;
            s += tab[(size_t)b * 256u + (size_t)code];
        }
        if (s >= thresh) ++ge;
    }
    return ge;
}

} // extern "C"
"""

_SLIB = None
_SIGNS_256 = 2.0 * np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1) - 1.0


def _get_slib():
    global _SLIB
    if _SLIB is not None:
        return _SLIB
    h = hashlib.sha256(_STRESS_CPP.encode("utf-8")).hexdigest()[:16]
    so_path = Path(tempfile.gettempdir()) / f"fermi_stress_kernel_{h}.so"
    if not so_path.exists():
        cpp_path = Path(tempfile.gettempdir()) / f"fermi_stress_kernel_{h}.cpp"
        tmp_so = Path(tempfile.gettempdir()) / f"fermi_stress_kernel_{h}.tmp.{subprocess.os.getpid()}.so"
        cpp_path.write_text(_STRESS_CPP)
        subprocess.run(
            ["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", str(cpp_path), "-o", str(tmp_so)],
            check=True,
        )
        tmp_so.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.count_t2_ge.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double
    ]
    lib.count_t2_ge.restype = ctypes.c_int
    lib.count_d_and_t10.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
    ]
    lib.count_d_and_t10.restype = None
    lib.count_dir_ge.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double
    ]
    lib.count_dir_ge.restype = ctypes.c_int
    _SLIB = lib
    return lib


def build_tab_k(u: np.ndarray):
    n, r = u.shape
    pad = (-n) % 8
    blocks = np.pad(u, ((0, pad), (0, 0))).reshape(-1, 8, r)
    tab = np.ascontiguousarray(np.einsum("aj,bjc->bac", _SIGNS_256, blocks), dtype=np.float64)
    return tab, blocks.shape[0]


def build_tab_1d(u: np.ndarray):
    n = len(u)
    pad = (-n) % 8
    blocks = np.pad(u, (0, pad)).reshape(-1, 8)
    tab = np.ascontiguousarray(blocks @ _SIGNS_256.T, dtype=np.float64)
    return tab, blocks.shape[0]


def eval_stage1_all(lib, ph_half: np.ndarray, w: np.ndarray, draws: int, seed: int, include_d: bool = True):
    """Fast exact Stage-1 evaluation of T^2_odd, calibrated D, naive H5(R/2)>H5(R), and D>0."""
    n = len(ph_half)
    # Complex harmonics m = 1..10 at half-frequency
    e1 = np.exp((2j * np.pi) * ph_half)
    sc = 2.0 / float(w @ w)

    # Recurrence for e^{i 2 pi m phi}
    harm = np.empty((n, 10), dtype=np.complex128)
    cur = e1.copy()
    for m in range(10):
        harm[:, m] = w * cur
        if m < 9:
            cur *= e1

    # H5 at reported spin R = even harmonics 2, 4, 6, 8, 10
    ev_sum = harm[:, 1::2].sum(axis=0)
    ev_pow = sc * (np.abs(ev_sum) ** 2)
    h5_rep = float(np.max(np.cumsum(ev_pow) - 4.0 * np.arange(5)))

    # H5 at half spin R/2 = harmonics 1..5
    h5_half_sum = harm[:, :5].sum(axis=0)
    h5_half = float(np.max(sc * np.cumsum(np.abs(h5_half_sum) ** 2) - 4.0 * np.arange(5)))

    # T^2_odd (m = 1, 3, 5 -> 6 cols)
    odd6 = np.ascontiguousarray(harm[:, [0, 2, 4]]).view(np.float64)
    u6, s6, vt6 = np.linalg.svd(odd6, full_matrices=False)
    r6 = int(np.sum(s6 > max(odd6.shape) * np.finfo(np.float64).eps * s6[0]))
    q6 = np.ascontiguousarray(u6[:, :r6], dtype=np.float64)
    t2_obs = float(np.sum(q6.sum(axis=0) ** 2))
    if draws > 0:
        tab6, nb6 = build_tab_k(q6)
        ge_t2 = lib.count_t2_ge(tab6.ctypes.data, nb6, r6, draws, seed, t2_obs)
        p_t2 = (ge_t2 + 1) / (draws + 1)
    else:
        p_t2 = 1.0

    # Beta for Stage-2 directional projection (using exact SVD least squares on odd6)
    # odd6 = u6 @ diag(s6) @ vt6 -> beta = vt6^T @ diag(1/s6) @ (u6^T 1)
    u6t1 = q6.sum(axis=0)
    beta6 = vt6[:r6].T @ (u6t1 / s6[:r6])

    d_obs = 0.0
    p_d = 1.0
    p_t10 = 1.0
    if include_d:
        cum_ev_prev = np.r_[0.0, np.cumsum(ev_pow)[:-1]]
        base5 = np.ascontiguousarray(cum_ev_prev - 8.0 * np.arange(5) + np.maximum(0.0, ev_pow - 4.0), dtype=np.float64)
        odd10 = np.ascontiguousarray(harm[:, 0::2]).view(np.float64)
        u10, s10, vt10 = np.linalg.svd(odd10, full_matrices=False)
        r10 = int(np.sum(s10 > max(odd10.shape) * np.finfo(np.float64).eps * s10[0]))
        q10 = np.ascontiguousarray(u10[:, :r10], dtype=np.float64)
        r_map = np.ascontiguousarray(s10[:r10, None] * vt10[:r10, :], dtype=np.float64)
        t10_obs = float(np.sum(q10.sum(axis=0) ** 2))
        tot10 = harm.sum(axis=0)
        h10_obs = float(np.max(sc * np.cumsum(np.abs(tot10) ** 2) - 4.0 * np.arange(10)))
        d_obs = h10_obs - h5_rep
        tab10, nb10 = build_tab_k(q10)
        counts = (ctypes.c_int * 3)()
        lib.count_d_and_t10(
            tab10.ctypes.data, r_map.ctypes.data, base5.ctypes.data, sc,
            nb10, r10, draws, seed + 1, h10_obs, h5_rep, t10_obs, counts
        )
        p_d = (counts[0] + 1) / (draws + 1)
        p_t10 = (counts[1] + 1) / (draws + 1)

    return {
        "t2_obs": t2_obs,
        "p_t2": p_t2,
        "d_obs": d_obs,
        "p_d": p_d,
        "p_t10": p_t10,
        "h5_half_gt_rep": bool(h5_half > h5_rep),
        "d_gt_zero": bool(d_obs > 0.0),
        "beta6": beta6,
    }


def eval_stage2_pair(lib, ph_half_h: np.ndarray, w_h: np.ndarray, beta6: np.ndarray, draws: int, seed: int):
    """Evaluate paired 1-DOF Directional (Z) and 6-DOF Omnibus (T^2_odd) on reserved holdout."""
    e1 = np.exp((2j * np.pi) * ph_half_h)
    e3 = e1 * e1 * e1
    e5 = e3 * e1 * e1
    odd6 = np.empty((len(ph_half_h), 6), dtype=np.float64)
    odd6[:, 0] = w_h * e1.real
    odd6[:, 1] = w_h * e1.imag
    odd6[:, 2] = w_h * e3.real
    odd6[:, 3] = w_h * e3.imag
    odd6[:, 4] = w_h * e5.real
    odd6[:, 5] = w_h * e5.imag

    # 1-DOF directional
    v = odd6 @ beta6
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        p_dir = 1.0
        z_obs = 0.0
    else:
        u = v / nv
        z_obs = float(u.sum())
        tab1, nb1 = build_tab_1d(u)
        ge_dir = lib.count_dir_ge(tab1.ctypes.data, nb1, draws, seed, z_obs)
        p_dir = (ge_dir + 1) / (draws + 1)

    # 6-DOF omnibus
    u6, s6, _ = np.linalg.svd(odd6, full_matrices=False)
    r6 = int(np.sum(s6 > max(odd6.shape) * np.finfo(np.float64).eps * s6[0]))
    q6 = np.ascontiguousarray(u6[:, :r6], dtype=np.float64)
    t2_h = float(np.sum(q6.sum(axis=0) ** 2))
    tab6, nb6 = build_tab_k(q6)
    ge_omn = lib.count_t2_ge(tab6.ctypes.data, nb6, r6, draws, seed + 1, t2_h)
    p_omn = (ge_omn + 1) / (draws + 1)
    return z_obs, p_dir, t2_h, p_omn


def sample_null_half_phases(rng: np.random.Generator, w: np.ndarray, fp: float, kind: str, kap: float) -> np.ndarray:
    """
    Sample half-frequency phases phi_half in [0, 1) under an EXACT half-cycle symmetry null:
      - kind == 'sym050': 50/50 exact-symmetric double-peak at reported spin R = 2*F0 ->
        pulses at phi_half = 0.0 and 0.5 with identical von Mises(0, kap).
      - kind == 'single_1x': single-peak true fundamental at R = F0 ->
        pulse at phi_rep = 0 (so phi_half = 0.0 or 0.5 with equal probability 1/2!).
    Note: for both nulls, background photons are uniform on [0, 1).
    """
    n = len(w)
    is_p = rng.random(n) < (w * fp)
    ph = rng.random(n)
    npul = int(is_p.sum())
    if npul > 0:
        if kind == "sym050":
            # Exact-symmetric double peak at F0 -> peaks at 0 and 0.5 of F0 cycle
            half_flip = rng.integers(0, 2, size=npul) * 0.5
            ph[is_p] = np.mod(half_flip + rng.vonmises(0.0, kap, size=npul) / (2.0 * math.pi), 1.0)
        elif kind == "single_1x":
            # True fundamental R = F0 -> halving maps single pulse at R-phase 0 to R/2-phase 0 or 0.5
            # Note: von Mises(kap) in R-cycles has half-width in R/2-cycles!
            half_flip = rng.integers(0, 2, size=npul) * 0.5
            ph[is_p] = np.mod(half_flip + rng.vonmises(0.0, kap, size=npul) / (4.0 * math.pi), 1.0)
        else:
            raise ValueError(kind)
    return ph


def wilson_ci(k: int, n: int):
    if n == 0:
        return [0.0, 1.0]
    ci = binomtest(k, n).proportion_ci()
    return [round(float(ci.low), 6), round(float(ci.high), 6)]


def run_s1_high_n_null(lib, bgs: dict, n_per_cell: int = 667, workers: int = 8):
    """
    S1: 24,012 fresh exact-null realizations across all 6 unseen fields x 3 kappas x 2 null kinds
    (667 * 6 * 3 * 2 = 24,012 realizations).
    Uses B1 = 9,999 (p <= 0.001 is exact 10/10000 = 0.001000) and B2 = 19,999 (exact 20/20000).
    """
    t0 = time.monotonic()
    b1 = 9999
    b2 = 19999
    tasks = []
    tid = 0
    for bg_key in v3.BG_ORDER:
        for kind in ("sym050", "single_1x"):
            for kap in (8.0, 14.0, 25.0):
                tid += 1
                tasks.append((tid, bg_key, kind, kap, n_per_cell))

    def worker(task):
        tid, bg_key, kind, kap, n_rep = task
        w_tr, w_ho, fp = bgs[bg_key]["w_train1420"], bgs[bg_key]["w_hold500"], bgs[bg_key]["fp"]
        w_all = np.r_[w_tr, w_ho]
        n_tr = len(w_tr)
        rng = np.random.default_rng(2026123300 + tid * 10000)

        c = {
            "kind": kind, "bg_key": bg_key, "kappa": kap, "n": n_rep,
            "s1_t2_001": 0, "s1_t2_05": 0,
            "s1_d_001": 0, "s1_d_05": 0,
            "s1_t10_001": 0, "s1_h5_gt": 0, "s1_d_gt0": 0,
            # End-to-end joint Stage 1 (<=0.001) + Stage 2 (<=0.001)
            "joint_t2_dir_001": 0, "joint_t2_omni_001": 0,
            "joint_d_dir_001": 0, "joint_d_omni_001": 0,
            # Post-selection Stage 2 conditional on relaxed Stage 1 (p1 <= 0.05) -> high-N check!
            "sel05_t2_n": 0, "sel05_t2_dir_05": 0, "sel05_t2_dir_01": 0, "sel05_t2_dir_001": 0,
            "sel05_t2_omni_05": 0, "sel05_t2_omni_01": 0, "sel05_t2_omni_001": 0,
            "sel05_d_n": 0, "sel05_d_dir_05": 0, "sel05_d_dir_01": 0, "sel05_d_dir_001": 0,
            "sel05_d_omni_05": 0, "sel05_d_omni_01": 0, "sel05_d_omni_001": 0,
        }
        for r in range(n_rep):
            ph = sample_null_half_phases(rng, w_all, fp, kind, kap)
            seed1 = (tid * 1000000 + r * 10) + 1
            s1 = eval_stage1_all(lib, ph[:n_tr], w_tr, draws=b1, seed=seed1, include_d=True)
            if s1["p_t2"] <= 0.001 + 1e-12:
                c["s1_t2_001"] += 1
            if s1["p_t2"] <= 0.05 + 1e-12:
                c["s1_t2_05"] += 1
            if s1["p_d"] <= 0.001 + 1e-12:
                c["s1_d_001"] += 1
            if s1["p_d"] <= 0.05 + 1e-12:
                c["s1_d_05"] += 1
            if s1["p_t10"] <= 0.001 + 1e-12:
                c["s1_t10_001"] += 1
            if s1["h5_half_gt_rep"]:
                c["s1_h5_gt"] += 1
            if s1["d_gt_zero"]:
                c["s1_d_gt0"] += 1

            # Evaluate Stage 2 whenever either Stage-1 rule passes relaxed 0.05 gate
            pass_t2_05 = (s1["p_t2"] <= 0.05 + 1e-12)
            pass_d_05 = (s1["p_d"] <= 0.05 + 1e-12)
            if pass_t2_05 or pass_d_05:
                _, p_dir, _, p_omn = eval_stage2_pair(lib, ph[n_tr:], w_ho, s1["beta6"], draws=b2, seed=seed1 + 5)
                if pass_t2_05:
                    c["sel05_t2_n"] += 1
                    if p_dir <= 0.05 + 1e-12: c["sel05_t2_dir_05"] += 1
                    if p_dir <= 0.01 + 1e-12: c["sel05_t2_dir_01"] += 1
                    if p_dir <= 0.001 + 1e-12: c["sel05_t2_dir_001"] += 1
                    if p_omn <= 0.05 + 1e-12: c["sel05_t2_omni_05"] += 1
                    if p_omn <= 0.01 + 1e-12: c["sel05_t2_omni_01"] += 1
                    if p_omn <= 0.001 + 1e-12: c["sel05_t2_omni_001"] += 1
                    if s1["p_t2"] <= 0.001 + 1e-12:
                        if p_dir <= 0.001 + 1e-12: c["joint_t2_dir_001"] += 1
                        if p_omn <= 0.001 + 1e-12: c["joint_t2_omni_001"] += 1
                if pass_d_05:
                    c["sel05_d_n"] += 1
                    if p_dir <= 0.05 + 1e-12: c["sel05_d_dir_05"] += 1
                    if p_dir <= 0.01 + 1e-12: c["sel05_d_dir_01"] += 1
                    if p_dir <= 0.001 + 1e-12: c["sel05_d_dir_001"] += 1
                    if p_omn <= 0.05 + 1e-12: c["sel05_d_omni_05"] += 1
                    if p_omn <= 0.01 + 1e-12: c["sel05_d_omni_01"] += 1
                    if p_omn <= 0.001 + 1e-12: c["sel05_d_omni_001"] += 1
                    if s1["p_d"] <= 0.001 + 1e-12:
                        if p_dir <= 0.001 + 1e-12: c["joint_d_dir_001"] += 1
                        if p_omn <= 0.001 + 1e-12: c["joint_d_omni_001"] += 1
        return c

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        cells = list(pool.map(worker, tasks))

    def agg(sub):
        keys = [k for k in cells[0].keys() if k not in ("kind", "bg_key", "kappa")]
        tot = {k: sum(x[k] for x in sub) for k in keys}
        n = tot["n"]
        nt2 = tot["sel05_t2_n"]
        nd = tot["sel05_d_n"]
        return {
            **tot,
            "s1_t2_001_rate": round(tot["s1_t2_001"] / n, 6),
            "s1_t2_001_ci95": wilson_ci(tot["s1_t2_001"], n),
            "s1_d_001_rate": round(tot["s1_d_001"] / n, 6),
            "s1_d_001_ci95": wilson_ci(tot["s1_d_001"], n),
            "s1_t10_001_rate": round(tot["s1_t10_001"] / n, 6),
            "s1_h5_gt_rate": round(tot["s1_h5_gt"] / n, 6),
            "s1_d_gt0_rate": round(tot["s1_d_gt0"] / n, 6),
            "sel05_t2_dir_05_rate": round(tot["sel05_t2_dir_05"] / max(1, nt2), 6),
            "sel05_t2_dir_01_rate": round(tot["sel05_t2_dir_01"] / max(1, nt2), 6),
            "sel05_t2_dir_001_rate": round(tot["sel05_t2_dir_001"] / max(1, nt2), 6),
            "sel05_t2_omni_05_rate": round(tot["sel05_t2_omni_05"] / max(1, nt2), 6),
            "sel05_t2_omni_01_rate": round(tot["sel05_t2_omni_01"] / max(1, nt2), 6),
            "sel05_t2_omni_001_rate": round(tot["sel05_t2_omni_001"] / max(1, nt2), 6),
            "sel05_d_dir_05_rate": round(tot["sel05_d_dir_05"] / max(1, nd), 6),
            "sel05_d_dir_001_rate": round(tot["sel05_d_dir_001"] / max(1, nd), 6),
        }

    out = {
        "draws_stage1": b1,
        "draws_stage2": b2,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "overall": agg(cells),
        "by_kind": {k: agg([x for x in cells if x["kind"] == k]) for k in ("sym050", "single_1x")},
        "cells": cells,
    }
    print(f"[S1] {out['overall']['n']:,} nulls in {out['elapsed_s']}s | "
          f"T2@1e-3={out['overall']['s1_t2_001']}/{out['overall']['n']} ({out['overall']['s1_t2_001_rate']:.5f}) | "
          f"D@1e-3={out['overall']['s1_d_001']}/{out['overall']['n']} ({out['overall']['s1_d_001_rate']:.5f}) | "
          f"D>0={out['overall']['s1_d_gt0_rate']:.4f} | joint={out['overall']['joint_t2_dir_001']} | "
          f"postSel05 Dir@0.05={out['overall']['sel05_t2_dir_05']}/{out['overall']['sel05_t2_n']}", flush=True)
    return out


def run_s2_exposure_modulation(lib, bgs: dict, n_rep: int = 1024, workers: int = 8):
    """
    S2: Deliberately break half-cycle sign symmetry via coherent exposure modulation
    P(detect | phi_half) proportional to 1 + eps * cos(2*pi*phi_half - psi) on an exact-symmetric
    (0.50, 50/50, kappa=14) null pulsar across J1823 (bright) and J0039 (moderate).
    Also measures real Fermi-LAT timestamp Fourier exposure amplitude at pulsar frequencies (1..500 Hz).
    """
    t0 = time.monotonic()
    eps_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35]
    b1 = 9999
    b2 = 9999
    tasks = []
    tid = 0
    for bg_key in ("u1_J1823", "u3_J0039"):
        for eps in eps_grid:
            tid += 1
            tasks.append((tid, bg_key, eps))

    def worker(task):
        tid, bg_key, eps = task
        w_tr, w_ho, fp = bgs[bg_key]["w_train1420"], bgs[bg_key]["w_hold500"], bgs[bg_key]["fp"]
        w_all = np.r_[w_tr, w_ho]
        n_tr = len(w_tr)
        n_all = len(w_all)
        rng = np.random.default_rng(2026123400 + tid * 10000)

        s1_t2 = s1_d = s2_dir_joint = s2_omni_joint = s2_dir_all = 0
        mean_z = 0.0
        for r in range(n_rep):
            psi = float(rng.uniform(0.0, 2.0 * math.pi))
            # Start from exact-symmetric null phases, then rejection-resample each photon's
            # half-cycle parity with exact acceptance ratio (1 + eps*cos(2pi*phi - psi))!
            # Under exact emission symmetry, p(phi) = p(phi+0.5), so conditional on doubled phase,
            # P(keep phi vs phi+0.5) = (1 + eps*cos(2pi*phi - psi)) / 2!
            ph = sample_null_half_phases(rng, w_all, fp, "sym050", 14.0)
            if eps > 0.0:
                cval = np.cos(2.0 * math.pi * ph - psi)
                p_keep = 0.5 * (1.0 + eps * cval)
                flip = rng.random(n_all) >= p_keep
                ph = np.mod(ph + 0.5 * flip, 1.0)
            seed1 = (tid * 100000 + r * 10) + 1
            s1 = eval_stage1_all(lib, ph[:n_tr], w_tr, draws=b1, seed=seed1, include_d=True)
            z, p_dir, _, p_omn = eval_stage2_pair(lib, ph[n_tr:], w_ho, s1["beta6"], draws=b2, seed=seed1 + 5)
            mean_z += z
            p1_t2 = s1["p_t2"] <= 0.001 + 1e-12
            p1_d = s1["p_d"] <= 0.001 + 1e-12
            if p1_t2: s1_t2 += 1
            if p1_d: s1_d += 1
            if p_dir <= 0.001 + 1e-12: s2_dir_all += 1
            if p1_t2 and p_dir <= 0.001 + 1e-12: s2_dir_joint += 1
            if p1_t2 and p_omn <= 0.001 + 1e-12: s2_omni_joint += 1

        return {
            "bg_key": bg_key, "bg_tag": v3.V3_BACKGROUNDS[bg_key]["tag"],
            "eps": eps, "n": n_rep,
            "s1_t2_001": s1_t2, "s1_t2_rate": round(s1_t2 / n_rep, 5),
            "s1_d_001": s1_d, "s1_d_rate": round(s1_d / n_rep, 5),
            "joint_dir_001": s2_dir_joint, "joint_dir_rate": round(s2_dir_joint / n_rep, 5),
            "joint_omni_001": s2_omni_joint, "joint_omni_rate": round(s2_omni_joint / n_rep, 5),
            "uncond_dir_001": s2_dir_all, "mean_Z": round(mean_z / n_rep, 4),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker, tasks))

    # Measure actual Fermi-LAT exposure harmonic amplitudes at pulsar frequencies (1..500 Hz) vs orbital/precession
    # For N unweighted arrival times t_i, a coherent fractional rate modulation eps gives E[|sum e^{i2pi f t}| / N] ~ eps/2
    rng_f = np.random.default_rng(2026123499)
    test_freqs = rng_f.uniform(1.0, 500.0, size=2000)
    real_lat = {}
    for bg_key in v3.BG_ORDER:
        t_sec = bgs[bg_key]["t_sec"]
        n = len(t_sec)
        # Estimate 2 * |sum e^{i2pi f t}| / N across 2,000 random pulsar frequencies (null baseline ~ sqrt(pi)/sqrt(N) = 0.040)
        amps = []
        for f in test_freqs:
            c = np.exp((2j * np.pi * f) * t_sec).mean()
            amps.append(2.0 * abs(c))
        amps = np.array(amps)
        # Compare against 53.4-day Fermi precession frequency (1 / (53.4 * 86400)) and 96-min orbital (~1/5730 Hz)
        f_prec = 1.0 / (53.4 * 86400.0)
        f_orb = 1.0 / 5730.0
        amp_prec = float(2.0 * abs(np.exp((2j * np.pi * f_prec) * t_sec).mean()))
        amp_orb = float(2.0 * abs(np.exp((2j * np.pi * f_orb) * t_sec).mean()))
        # Rayleigh Z^2_1 = 2 * N * |mean(e^{i2pi f t})|^2 should have mean 2.0 under uniform phase
        z1_mean = float(np.mean(0.5 * n * (amps ** 2)))
        real_lat[v3.V3_BACKGROUNDS[bg_key]["tag"]] = {
            "mean_Z2_1_pulsar_band_1_500Hz": round(z1_mean, 4),
            "median_2abs_c_pulsar_band": round(float(np.median(amps)), 5),
            "max_2abs_c_pulsar_band": round(float(np.max(amps)), 5),
            "amp_precession_53d": round(amp_prec, 5),
            "amp_orbital_96m": round(amp_orb, 5),
        }

    out = {"draws": b1, "elapsed_s": round(time.monotonic() - t0, 1), "rows": rows, "real_fermi_timestamps": real_lat}
    print(f"[S2] Exposure-modulation stress test done in {out['elapsed_s']}s | "
          f"J1823 joint Dir@1e-3: " + ", ".join(f"eps={r['eps']}:{r['joint_dir_rate']:.3f}" for r in rows if r["bg_key"] == "u1_J1823"), flush=True)
    return out


def run_s3_correlated_events(lib, bgs: dict, n_rep: int = 1024, workers: int = 8):
    """
    S3: Violate independence of half-cycle signs by forcing a fraction rho of photons to share
    identical half-cycle parity in adjacent pairs (simulating unremoved duplicate / burst-paired events).
    """
    t0 = time.monotonic()
    rho_grid = [0.0, 0.05, 0.10, 0.25, 0.50]
    b1 = 9999
    b2 = 9999
    tasks = [(i + 1, bg_key, rho) for i, (bg_key, rho) in enumerate(
        [(bg, rh) for bg in ("u1_J1823", "u3_J0039") for rh in rho_grid]
    )]

    def worker(task):
        tid, bg_key, rho = task
        w_tr, w_ho, fp = bgs[bg_key]["w_train1420"], bgs[bg_key]["w_hold500"], bgs[bg_key]["fp"]
        n_tr, n_ho = len(w_tr), len(w_ho)
        rng = np.random.default_rng(2026123500 + tid * 10000)

        s1_t2 = s1_d = s2_dir_uncond = s2_omni_uncond = joint_dir = 0
        for r in range(n_rep):
            # Sample independent exact-symmetric null phases, then copy phase of neighbor (same cycle parity!)
            # for fraction rho of adjacent pairs within train and within holdout (plus cross-split pairs!)
            ph_all = sample_null_half_phases(rng, np.r_[w_tr, w_ho], fp, "sym050", 14.0)
            if rho > 0.0:
                # Within-split pairing (adjacent weight-ranked photons share exact phase & parity)
                n_pairs_tr = int(round(0.5 * rho * n_tr))
                if n_pairs_tr > 0:
                    idx_p = rng.choice(n_tr // 2, size=n_pairs_tr, replace=False) * 2
                    ph_all[idx_p + 1] = ph_all[idx_p]
                n_pairs_ho = int(round(0.5 * rho * n_ho))
                if n_pairs_ho > 0:
                    idx_h = rng.choice(n_ho // 2, size=n_pairs_ho, replace=False) * 2
                    ph_all[n_tr + idx_h + 1] = ph_all[n_tr + idx_h]
            seed1 = (tid * 100000 + r * 10) + 1
            s1 = eval_stage1_all(lib, ph_all[:n_tr], w_tr, draws=b1, seed=seed1, include_d=True)
            _, p_dir, _, p_omn = eval_stage2_pair(lib, ph_all[n_tr:], w_ho, s1["beta6"], draws=b2, seed=seed1 + 5)
            p1_t2 = s1["p_t2"] <= 0.001 + 1e-12
            if p1_t2: s1_t2 += 1
            if s1["p_d"] <= 0.001 + 1e-12: s1_d += 1
            if p_dir <= 0.001 + 1e-12: s2_dir_uncond += 1
            if p_omn <= 0.001 + 1e-12: s2_omni_uncond += 1
            if p1_t2 and p_dir <= 0.001 + 1e-12: joint_dir += 1

        return {
            "bg_key": bg_key, "bg_tag": v3.V3_BACKGROUNDS[bg_key]["tag"],
            "rho_paired": rho, "n": n_rep,
            "s1_t2_001": s1_t2, "s1_t2_rate": round(s1_t2 / n_rep, 5),
            "s1_d_001": s1_d, "s1_d_rate": round(s1_d / n_rep, 5),
            "uncond_dir_001": s2_dir_uncond, "uncond_dir_rate": round(s2_dir_uncond / n_rep, 5),
            "uncond_omni_001": s2_omni_uncond, "uncond_omni_rate": round(s2_omni_uncond / n_rep, 5),
            "joint_dir_001": joint_dir, "joint_dir_rate": round(joint_dir / n_rep, 5),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker, tasks))

    out = {"draws": b1, "elapsed_s": round(time.monotonic() - t0, 1), "rows": rows}
    print(f"[S3] Correlated-pair stress test done in {out['elapsed_s']}s | "
          f"J1823 T2@1e-3: " + ", ".join(f"rho={r['rho_paired']}:{r['s1_t2_rate']:.4f}" for r in rows if r["bg_key"] == "u1_J1823"), flush=True)
    return out


def run_s4_timing_drift(lib, bgs: dict, n_rep: int = 1024, workers: int = 8):
    """
    S4: Systematic timing-drift comparison: weight-rank-interleaved confirm_odd500 vs
    chronological holdout (last 500 photons in time among lower-1000? Or last 25% in time overall!).
    Specifically, compare splitting the exact same lower-1000 photons into:
      - Rank-interleaved: lower_even500 (train) vs confirm_odd500 (holdout)
      - Chronological:    earliest 500 of lower1000 (train) vs latest 500 of lower1000 (holdout)
      (plus pure chronological: earliest 1,420 of all 1,920 vs latest 500 of all 1,920!)
    Under systematic half-frequency phase drift dphi(t) = drift_cyc * (t - t_mid) / T_span.
    """
    t0 = time.monotonic()
    drift_grid = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]
    b2 = 9999
    configs = [
        ("u1_J1823", "asym_048_k25", 0.48, 0.52, 25.0),
        ("u3_J0039", "asym_048_k25", 0.48, 0.52, 25.0),
        ("u1_J1823", "null_050_k14", 0.50, 0.50, 14.0),
    ]
    tasks = []
    tid = 0
    for bg_key, label, sep, w1, kap in configs:
        for dr in drift_grid:
            tid += 1
            tasks.append((tid, bg_key, label, sep, w1, kap, dr))

    def worker(task):
        tid, bg_key, label, sep, w1, kap, drift_cyc = task
        bg = bgs[bg_key]
        w_all = bg["w_1920"]
        t_norm = bg["t_norm_1920"]  # in [-0.5, +0.5] across mission span
        tr_inter, ho_inter = bg["idx_inter_tr"], bg["idx_inter_ho"]
        tr_chron, ho_chron = bg["idx_chron_tr"], bg["idx_chron_ho"]
        fp = bg["fp"]
        n_all = len(w_all)
        rng = np.random.default_rng(2026123600 + tid * 10000)

        inter_dir = inter_omni = chron_dir = chron_omni = 0
        sum_z_inter = sum_z_chron = 0.0
        for r in range(n_rep):
            # Sample true spin phases for double peak (sep, w1, kap)
            is_p = rng.random(n_all) < (w_all * fp)
            ph = rng.random(n_all)
            npul = int(is_p.sum())
            if npul > 0:
                c1 = rng.random(npul) < w1
                n1 = int(c1.sum())
                p_pul = np.empty(npul)
                p_pul[c1] = rng.vonmises(0.0, kap, size=n1) / (2.0 * math.pi)
                p_pul[~c1] = sep + rng.vonmises(0.0, kap, size=npul - n1) / (2.0 * math.pi)
                ph[is_p] = np.mod(p_pul, 1.0)
            # Apply systematic linear frequency mismatch drift_cyc across T_span (in true spin cycles)
            ph_drifted = np.mod(ph + drift_cyc * t_norm, 1.0)

            seed1 = (tid * 100000 + r * 10) + 1
            # 1) Rank-interleaved holdout
            s1_i = eval_stage1_all(lib, ph_drifted[tr_inter], w_all[tr_inter], draws=0, seed=seed1, include_d=False)
            zi, pdi, _, poi = eval_stage2_pair(lib, ph_drifted[ho_inter], w_all[ho_inter], s1_i["beta6"], draws=b2, seed=seed1 + 2)
            sum_z_inter += zi
            if pdi <= 0.001 + 1e-12: inter_dir += 1
            if poi <= 0.001 + 1e-12: inter_omni += 1

            # 2) Chronological holdout (earliest 1,420 train -> latest 500 holdout)
            s1_c = eval_stage1_all(lib, ph_drifted[tr_chron], w_all[tr_chron], draws=0, seed=seed1 + 4, include_d=False)
            zc, pdc, _, poc = eval_stage2_pair(lib, ph_drifted[ho_chron], w_all[ho_chron], s1_c["beta6"], draws=b2, seed=seed1 + 6)
            sum_z_chron += zc
            if pdc <= 0.001 + 1e-12: chron_dir += 1
            if poc <= 0.001 + 1e-12: chron_omni += 1

        return {
            "bg_key": bg_key, "bg_tag": v3.V3_BACKGROUNDS[bg_key]["tag"],
            "profile": label, "drift_cycles": drift_cyc, "n": n_rep,
            "interleaved_dir_001": inter_dir, "interleaved_dir_rate": round(inter_dir / n_rep, 5),
            "interleaved_omni_001": inter_omni, "interleaved_omni_rate": round(inter_omni / n_rep, 5),
            "interleaved_mean_Z": round(sum_z_inter / n_rep, 4),
            "chronological_dir_001": chron_dir, "chronological_dir_rate": round(chron_dir / n_rep, 5),
            "chronological_omni_001": chron_omni, "chronological_omni_rate": round(chron_omni / n_rep, 5),
            "chronological_mean_Z": round(sum_z_chron / n_rep, 4),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(worker, tasks))

    out = {"draws": b2, "elapsed_s": round(time.monotonic() - t0, 1), "rows": rows}
    print(f"[S4] Timing-drift split test done in {out['elapsed_s']}s | "
          f"J1823 asym_048_k25 mean_Z inter vs chron: " +
          ", ".join(f"d={r['drift_cycles']}:{r['interleaved_mean_Z']:+.2f}/{r['chronological_mean_Z']:+.2f}"
                    for r in rows if r["bg_key"] == "u1_J1823" and r["profile"] == "asym_048_k25"), flush=True)
    return out


def self_test(lib):
    import spin_sign_kernel as ssk
    rng = np.random.default_rng(20261233)
    ph = rng.random(200)
    w = rng.uniform(0.1, 1.0, size=200)
    tr, ho = np.arange(140), np.arange(140, 200)
    s1 = eval_stage1_all(lib, ph[tr], w[tr], draws=4095, seed=123, include_d=True)
    ref_t2 = ssk.odd_t2_test(ph[tr], w[tr], max_odd=5, draws=0)
    ref_d = ssk.bandwidth_matched_d_test(ph[tr], w[tr], draws=0)
    assert abs(s1["t2_obs"] - ref_t2["T2"]) < 1e-11
    assert abs(s1["d_obs"] - ref_d["D_obs"]) < 1e-10
    z, pd, t2h, po = eval_stage2_pair(lib, ph[ho], w[ho], s1["beta6"], draws=4095, seed=456)
    v_ref, _, _ = ssk.predict_direction_k(ph, w, tr, ho, max_odd=5)
    ref_h = ssk.odd_t2_test(ph[ho], w[ho], max_odd=5, draws=0)
    assert abs(z - float(v_ref.sum())) < 1e-11
    assert abs(t2h - ref_h["T2"]) < 1e-11
    print(f"PASS | stress_test_spin_id self-test (T2={s1['t2_obs']:.6f}, D={s1['d_obs']:.6f}, Z={z:.6f}, T2_h={t2h:.6f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--s1-per-cell", type=int, default=667)
    ap.add_argument("--s2-reps", type=int, default=1024)
    ap.add_argument("--s3-reps", type=int, default=1024)
    ap.add_argument("--s4-reps", type=int, default=1024)
    ap.add_argument("--out-json", default="results/spin_id_stress_tests.json")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    lib = _get_slib()
    if args.self_test:
        self_test(lib)
        return

    bgs = {}
    for k in v3.BG_ORDER:
        info = v3.V3_BACKGROUNDS[k]
        p = repo / info["file"]
        n, a0, d0, ep, w, mjd, S, sha = bpi.load_bary_bin(p)
        o = np.argsort(-w, kind="stable")
        # Fixed representative exclusion of 80 of top 120 (ranks 0..79 excluded -> 80..999 = 920)
        # keeping exact 1,420 train / 500 holdout partition structure!
        use920 = np.sort(o[80:1000])
        lower_even = np.sort(o[1000::2])
        confirm_odd = np.sort(o[1001::2])
        train1420 = np.r_[use920, lower_even]
        all1920 = np.r_[train1420, confirm_odd]
        t_sec = S[1, :]
        t_1920 = t_sec[all1920]
        t_norm = (t_1920 - 0.5 * (t_1920.min() + t_1920.max())) / max(1.0, (t_1920.max() - t_1920.min()))
        t_ord = np.argsort(t_1920, kind="stable")
        bgs[k] = {
            "tag": info["tag"],
            "sha256": sha,
            "fp": info["fp_base"],
            "t_sec": t_sec,
            "w_train1420": w[train1420],
            "w_hold500": w[confirm_odd],
            "w_1920": w[all1920],
            "t_norm_1920": t_norm,
            "idx_inter_tr": np.arange(1420, dtype=np.int64),
            "idx_inter_ho": np.arange(1420, 1920, dtype=np.int64),
            "idx_chron_tr": t_ord[:1420],
            "idx_chron_ho": t_ord[1420:],
        }

    t_all = time.monotonic()
    s1 = run_s1_high_n_null(lib, bgs, n_per_cell=args.s1_per_cell, workers=args.workers)
    s2 = run_s2_exposure_modulation(lib, bgs, n_rep=args.s2_reps, workers=args.workers)
    s3 = run_s3_correlated_events(lib, bgs, n_rep=args.s3_reps, workers=args.workers)
    s4 = run_s4_timing_drift(lib, bgs, n_rep=args.s4_reps, workers=args.workers)

    out = {
        "benchmark": "fermi_spin_id_stress_tests_v3",
        "elapsed_total_s": round(time.monotonic() - t_all, 1),
        "backgrounds": {bgs[k]["tag"]: {"sha256": bgs[k]["sha256"], "fp": bgs[k]["fp"]} for k in v3.BG_ORDER},
        "S1_high_n_null_calibration": s1,
        "S2_exposure_modulation": s2,
        "S3_correlated_events": s3,
        "S4_timing_drift_splits": s4,
    }
    out_path = repo / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved all 4 stress-test experiments -> {out_path} ({out['elapsed_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
