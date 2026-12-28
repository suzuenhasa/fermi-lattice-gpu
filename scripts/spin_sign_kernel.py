#!/usr/bin/env python3
"""
spin_sign_kernel.py — High-Throughput Bit-Packed Conditional Rademacher Sign-Flip Engine.

Supports:
  1. Stage 1 / Omnibus rank-aware T^2_odd (m = 1, 3, 5 -> 6D)
  2. Stage 1 / Omnibus rank-aware T^2_odd,10 (m = 1, 3, 5, 7, 9 -> 10D)
  3. Conditionally calibrated matched-bandwidth contrast D = H_10(R/2) - H_5(R),
     holding even harmonics fixed and flipping whole rows of odd harmonics m = 1,3,5,7,9.
  4. Stage 2 1-DOF directional holdout statistic Z = 1^T v (m = 1,3,5 or m = 1,3,5,7,9).

Every call runs a bit-packed compiled C++ LUT kernel (8 independent Rademacher signs per byte)
and automatically spot-checks the first 12 simulated draws against direct NumPy evaluation.
"""

import ctypes
import hashlib
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2, norm

_CPP_SRC = r"""
#include <cstdint>
#include <cmath>
#include <algorithm>

extern "C" {

// Generic rank-k (k <= 16) LUT sum for bit-packed Rademacher sign vectors:
// tab: [nblocks, 256, k] contiguous double
// bits: [ndraws, nblocks] contiguous uint8
// out: [ndraws, k] contiguous double
void lut_sum_k(const double* __restrict__ tab,
               const uint8_t* __restrict__ bits,
               int ndraws,
               int nblocks,
               int k,
               double* __restrict__ out) {
    const int block_stride = 256 * k;
    for (int i = 0; i < ndraws; ++i) {
        double acc[16];
        for (int c = 0; c < k; ++c) acc[c] = 0.0;
        const uint8_t* row = bits + (size_t)i * (size_t)nblocks;
        for (int b = 0; b < nblocks; ++b) {
            const double* p = tab + (size_t)b * (size_t)block_stride + (size_t)row[b] * (size_t)k;
            for (int c = 0; c < k; ++c) acc[c] += p[c];
        }
        double* dst = out + (size_t)i * (size_t)k;
        for (int c = 0; c < k; ++c) dst[c] = acc[c];
    }
}

// Fast 1D LUT sum for directional Z = sum_i s_i u_i:
// tab: [nblocks, 256] contiguous double
// bits: [ndraws, nblocks] contiguous uint8
// out: [ndraws] contiguous double
void lut_sum_1d(const double* __restrict__ tab,
                const uint8_t* __restrict__ bits,
                int ndraws,
                int nblocks,
                double* __restrict__ out) {
    for (int i = 0; i < ndraws; ++i) {
        double s = 0.0;
        const uint8_t* row = bits + (size_t)i * (size_t)nblocks;
        for (int b = 0; b < nblocks; ++b) {
            s += tab[(size_t)b * 256u + (size_t)row[b]];
        }
        out[i] = s;
    }
}

} // extern "C"
"""

_LIB_CACHE = None
_SIGNS_256 = 2.0 * np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1) - 1.0


def _get_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    h = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:16]
    so_path = Path(tempfile.gettempdir()) / f"fermi_spin_sign_kernel_{h}.so"
    if not so_path.exists():
        tmp_cpp = Path(tempfile.gettempdir()) / f"fermi_spin_sign_kernel_{h}.cpp"
        tmp_so = Path(tempfile.gettempdir()) / f"fermi_spin_sign_kernel_{h}.tmp.{subprocess.os.getpid()}.so"
        tmp_cpp.write_text(_CPP_SRC)
        subprocess.run(
            ["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", str(tmp_cpp), "-o", str(tmp_so)],
            check=True,
        )
        tmp_so.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.lut_sum_k.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.lut_sum_k.restype = None
    lib.lut_sum_1d.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.lut_sum_1d.restype = None
    _LIB_CACHE = lib
    return lib


def odd_design_matrix(phases_half, weights, max_odd: int = 5) -> np.ndarray:
    """Return N x (2*K) matrix [w cos(2pi m phi), w sin(2pi m phi)] for m = 1, 3, ..., max_odd."""
    p = np.asarray(phases_half, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (p.ndim != 1 or p.shape != w.shape or len(p) == 0 or
            not np.isfinite(p).all() or not np.isfinite(w).all() or
            np.any(w < 0.0) or not np.any(w > 0.0)):
        raise ValueError("Supply finite 1D phases and nonnegative weights with positive total weight")
    odds = np.arange(1, max_odd + 1, 2, dtype=np.float64)
    ang = p[:, None] * (2.0 * np.pi * odds)
    return w[:, None] * np.hstack((np.cos(ang), np.sin(ang)))


def orthonormal_odd_basis(phases_half, weights, max_odd: int = 5) -> np.ndarray:
    """Rank-revealing orthonormal column basis U for odd harmonics m = 1, 3, ..., max_odd."""
    x = odd_design_matrix(phases_half, weights, max_odd=max_odd)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    tol = max(x.shape) * np.finfo(np.float64).eps * s[0]
    return np.ascontiguousarray(u[:, s > tol], dtype=np.float64)


def odd_t2_test(phases_half, weights, *, max_odd: int = 5, draws: int = 1048576,
                seed: int = 4171, chunk: int = 8192, spot_check: bool = True) -> dict:
    """Rank-aware odd-harmonic T^2 test with conditional Rademacher sign randomization."""
    u = orthonormal_odd_basis(phases_half, weights, max_odd=max_odd)
    n, r = u.shape
    t_obs = float(np.sum(u.sum(axis=0) ** 2))
    lev = np.sum(u * u, axis=1)
    res = {
        "n": int(n),
        "rank": int(r),
        "max_odd": int(max_odd),
        "T2": t_obs,
        "chi2_asymptotic_p": float(chi2.sf(t_obs, r)),
        "conditional_variance": float(2.0 * r - 2.0 * float(lev @ lev)),
        "max_leverage": float(lev.max()),
    }
    if draws <= 0:
        return res

    lib = _get_lib()
    pad = (-n) % 8
    blocks = np.pad(u, ((0, pad), (0, 0))).reshape(-1, 8, r)
    nblocks = blocks.shape[0]
    # tab[b, code, c] = sum_{j=0}^7 sign(code, j) * blocks[b, j, c]
    tab = np.ascontiguousarray(np.einsum("aj,bjc->bac", _SIGNS_256, blocks), dtype=np.float64)

    rng = np.random.default_rng(seed)
    ge = 0
    ge_001 = 0
    thresh_001 = float(chi2.isf(0.001, r))
    out_buf = np.empty((min(chunk, draws), r), dtype=np.float64)

    for start in range(0, draws, chunk):
        sz = min(chunk, draws - start)
        bits = np.ascontiguousarray(rng.integers(256, size=(sz, nblocks), dtype=np.uint8))
        buf = out_buf[:sz]
        lib.lut_sum_k(tab.ctypes.data, bits.ctypes.data, sz, nblocks, r, buf.ctypes.data)
        vals = np.einsum("ij,ij->i", buf, buf)
        if spot_check and start == 0:
            k_chk = min(12, sz)
            labels = _SIGNS_256[bits[:k_chk]].reshape(k_chk, -1)[:, :n]
            direct = np.sum((labels @ u) ** 2, axis=1)
            np.testing.assert_allclose(vals[:k_chk], direct, atol=1e-9, rtol=0.0)
        ge += int((vals >= t_obs - 1e-10).sum())
        ge_001 += int((vals >= thresh_001).sum())

    ci = binomtest(ge, draws).proportion_ci()
    res.update({
        "seed": int(seed),
        "draws": int(draws),
        "ge_observed": int(ge),
        "sign_mc_p": float((ge + 1) / (draws + 1)),
        "tail_CI_low": float(ci.low),
        "tail_CI_high": float(ci.high),
        "ge_nominal_001": int(ge_001),
    })
    return res


def bandwidth_matched_d_test(phases_half, weights, *, draws: int = 1048576,
                             seed: int = 4171, chunk: int = 8192, spot_check: bool = True) -> dict:
    """
    Conditionally calibrated matched-bandwidth statistic D = H_10(R/2) - H_5(R),
    plus paired 10-component T^2_odd,10 (m = 1, 3, 5, 7, 9) using the identical sign draws.

    Holds all even harmonics (2, 4, 6, 8, 10 -> identical to harmonics 1..5 of reported spin R)
    strictly fixed while flipping whole rows of odd harmonics (1, 3, 5, 7, 9).
    """
    p = np.asarray(phases_half, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(p)
    harmonics = w[:, None] * np.exp((2j * np.pi) * p[:, None] * np.arange(1, 11, dtype=np.float64))
    sc = 2.0 / float(w @ w)

    # Even harmonics m = 2, 4, 6, 8, 10 (invariant under phi -> phi + 1/2)
    frozen_even = harmonics[:, 1::2].sum(axis=0)
    ev_pow = sc * (np.abs(frozen_even) ** 2)
    h5_rep = float(np.max(np.cumsum(ev_pow) - 4.0 * np.arange(5)))

    # For each k in 0..4 (covering harmonics 2k+1 and 2k+2), odd power cumulative sum up to 2k+1 is shared:
    #   branch 2k+1: cumsum(odd)[:k+1] + cumsum(even)[:k] - 4*(2k)
    #   branch 2k+2: cumsum(odd)[:k+1] + cumsum(even)[:k+1] - 4*(2k+1)
    # Maximum over the pair (2k+1, 2k+2) is cumsum(odd)[:k+1] + base[k]
    cum_ev_prev = np.r_[0.0, np.cumsum(ev_pow)[:-1]]
    base = cum_ev_prev - 8.0 * np.arange(5) + np.maximum(0.0, ev_pow - 4.0)

    # Interleaved real/imag columns for odd harmonics m = 1, 3, 5, 7, 9 (N x 10)
    odd_mat = np.ascontiguousarray(harmonics[:, 0::2]).view(np.float64)
    # Rank-revealing SVD for T^2_odd,10 and QR for exact projection back to odd_mat
    u_svd, s_svd, vt_svd = np.linalg.svd(odd_mat, full_matrices=False)
    tol = max(odd_mat.shape) * np.finfo(np.float64).eps * s_svd[0]
    rank = int(np.sum(s_svd > tol))
    q = np.ascontiguousarray(u_svd[:, :rank], dtype=np.float64)
    # odd_mat = q @ r_map where r_map = diag(s[:rank]) @ vt[:rank]
    r_map = np.ascontiguousarray((s_svd[:rank, None]) * vt_svd[:rank, :], dtype=np.float64)

    def eval_batch(b_mat):
        # b_mat: (M, rank) = signs @ q -> signs @ odd_mat = b_mat @ r_map
        odd_sums = (b_mat @ r_map).reshape(-1, 5, 2)
        odd_pow = np.sum(odd_sums * odd_sums, axis=2) * sc
        h10 = np.max(np.cumsum(odd_pow, axis=1) + base[None, :], axis=1)
        t10 = np.einsum("ij,ij->i", b_mat, b_mat)
        return h10, t10

    b_obs = q.sum(axis=0)[None, :]
    h10_arr, t10_arr = eval_batch(b_obs)
    h10_obs = float(h10_arr[0])
    t10_obs = float(t10_arr[0])
    d_obs = h10_obs - h5_rep

    # Exact direct check of observed H10
    tot_obs = harmonics.sum(axis=0)
    h10_direct = float(np.max(sc * np.cumsum(np.abs(tot_obs) ** 2) - 4.0 * np.arange(10)))
    assert abs(h10_obs - h10_direct) < 1e-8, f"H10 mismatch: {h10_obs} vs {h10_direct}"

    res = {
        "n": int(n),
        "rank10": int(rank),
        "H5_rep": h5_rep,
        "H10_half": h10_obs,
        "D_obs": d_obs,
        "T10_obs": t10_obs,
        "T10_chi2_p": float(chi2.sf(t10_obs, rank)),
    }
    if draws <= 0:
        return res

    lib = _get_lib()
    pad = (-n) % 8
    blocks = np.pad(q, ((0, pad), (0, 0))).reshape(-1, 8, rank)
    nblocks = blocks.shape[0]
    tab = np.ascontiguousarray(np.einsum("aj,bjc->bac", _SIGNS_256, blocks), dtype=np.float64)

    rng = np.random.default_rng(seed)
    ge_d = 0
    ge_t10 = 0
    gt_zero = 0
    out_buf = np.empty((min(chunk, draws), rank), dtype=np.float64)

    for start in range(0, draws, chunk):
        sz = min(chunk, draws - start)
        bits = np.ascontiguousarray(rng.integers(256, size=(sz, nblocks), dtype=np.uint8))
        buf = out_buf[:sz]
        lib.lut_sum_k(tab.ctypes.data, bits.ctypes.data, sz, nblocks, rank, buf.ctypes.data)
        h10_sim, t10_sim = eval_batch(buf)
        if spot_check and start == 0:
            k_chk = min(12, sz)
            labels = _SIGNS_256[bits[:k_chk]].reshape(k_chk, -1)[:, :n]
            test_h = np.zeros((k_chk, 10), dtype=np.complex128)
            test_h[:, 1::2] = frozen_even[None, :]
            test_h[:, 0::2] = labels @ harmonics[:, 0::2]
            direct_h10 = np.max(sc * np.cumsum(np.abs(test_h) ** 2, axis=1) - 4.0 * np.arange(10), axis=1)
            direct_t10 = np.sum((labels @ q) ** 2, axis=1)
            np.testing.assert_allclose(h10_sim[:k_chk], direct_h10, atol=1e-8, rtol=0.0)
            np.testing.assert_allclose(t10_sim[:k_chk], direct_t10, atol=1e-8, rtol=0.0)
        ge_d += int((h10_sim >= h10_obs - 1e-10).sum())
        ge_t10 += int((t10_sim >= t10_obs - 1e-10).sum())
        gt_zero += int((h10_sim > h5_rep).sum())

    ci_d = binomtest(ge_d, draws).proportion_ci()
    ci_t = binomtest(ge_t10, draws).proportion_ci()
    res.update({
        "seed": int(seed),
        "draws": int(draws),
        "D_ge": int(ge_d),
        "D_sign_p": float((ge_d + 1) / (draws + 1)),
        "D_ci_low": float(ci_d.low),
        "D_ci_high": float(ci_d.high),
        "D_zero_rule_null_count": int(gt_zero),
        "D_zero_rule_null_rate": float(gt_zero / draws),
        "T10_ge": int(ge_t10),
        "T10_sign_p": float((ge_t10 + 1) / (draws + 1)),
        "T10_ci_low": float(ci_t.low),
        "T10_ci_high": float(ci_t.high),
    })
    return res


def predict_direction_k(phases_half, weights, train_idx, test_idx, max_odd: int = 5):
    """Fit beta = (X_tr^T X_tr)^+ X_tr^T 1 on train_idx and return unit-norm v on disjoint test_idx."""
    p = np.asarray(phases_half, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    tr = np.asarray(train_idx)
    te = np.asarray(test_idx)
    if tr.ndim != 1 or te.ndim != 1 or len(tr) == 0 or len(te) == 0:
        raise ValueError("train_idx and test_idx must be non-empty 1D index arrays")
    both = np.r_[tr, te]
    if (both.dtype.kind not in "iu" or np.unique(both).size != len(both) or
            both.min() < 0 or both.max() >= len(p)):
        raise ValueError("train_idx and test_idx must be unique, disjoint, in-range integer indices")
    x_tr = odd_design_matrix(p[tr], w[tr], max_odd=max_odd)
    beta, _, rank, _ = np.linalg.lstsq(x_tr, np.ones(len(x_tr), dtype=np.float64), rcond=None)
    x_te = odd_design_matrix(p[te], w[te], max_odd=max_odd)
    v = x_te @ beta
    nv = float(np.linalg.norm(v))
    if not np.isfinite(nv) or nv < 1e-12:
        raise ValueError("Zero holdout projection norm; no repeating direction to test")
    return v / nv, beta, int(rank)


def directional_test_fast(v, *, draws: int = 1048576, seed: int = 202612310,
                          chunk: int = 16384, spot_check: bool = True) -> dict:
    """Fast C++ bit-packed one-sided Rademacher sign-flip test for Z = sum(v)."""
    v = np.asarray(v, dtype=np.float64)
    nv = float(np.linalg.norm(v))
    if v.ndim != 1 or len(v) == 0 or not np.isfinite(v).all() or nv < 1e-12:
        raise ValueError("v must be a finite nonzero 1D vector")
    u = v / nv
    n = len(u)
    z_obs = float(u.sum())
    res = {
        "n_holdout": int(n),
        "direction_Z": z_obs,
        "norm_asymptotic_p": float(norm.sf(z_obs)),
        "max_abs_loading": float(np.max(np.abs(u))),
        "conditional_excess_kurtosis": float(-2.0 * np.sum(u ** 4)),
    }
    if draws <= 0:
        return res

    lib = _get_lib()
    pad = (-n) % 8
    blocks = np.pad(u, (0, pad)).reshape(-1, 8)
    nblocks = blocks.shape[0]
    tab = np.ascontiguousarray(blocks @ _SIGNS_256.T, dtype=np.float64)

    rng = np.random.default_rng(seed)
    ge = 0
    out_buf = np.empty(min(chunk, draws), dtype=np.float64)
    for start in range(0, draws, chunk):
        sz = min(chunk, draws - start)
        bits = np.ascontiguousarray(rng.integers(256, size=(sz, nblocks), dtype=np.uint8))
        buf = out_buf[:sz]
        lib.lut_sum_1d(tab.ctypes.data, bits.ctypes.data, sz, nblocks, buf.ctypes.data)
        if spot_check and start == 0:
            k_chk = min(12, sz)
            labels = _SIGNS_256[bits[:k_chk]].reshape(k_chk, -1)[:, :n]
            direct = labels @ u
            np.testing.assert_allclose(buf[:k_chk], direct, atol=1e-10, rtol=0.0)
        ge += int((buf >= z_obs - 1e-10).sum())

    ci = binomtest(ge, draws).proportion_ci()
    res.update({
        "dir_seed": int(seed),
        "dir_draws": int(draws),
        "dir_ge": int(ge),
        "dir_p": float((ge + 1) / (draws + 1)),
        "dir_ci_low": float(ci.low),
        "dir_ci_high": float(ci.high),
    })
    return res


def self_test():
    """Verify exact bit-for-bit parity with check_odd_spin, check_directional_spin, and 2^10 enumeration."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check_odd_spin as cos_ref
    import check_directional_spin as cds_ref

    rng = np.random.default_rng(20261232)
    ph = rng.random(123)
    w = rng.uniform(0.1, 1.0, size=123)

    # 1. Parity vs check_odd_spin.odd_probability
    ref_t2 = cos_ref.odd_probability(ph, w, draws=16384, seed=777)
    fast_t2 = odd_t2_test(ph, w, max_odd=5, draws=16384, seed=777, chunk=4096)
    assert abs(ref_t2["T2"] - fast_t2["T2"]) < 1e-11
    assert ref_t2["ge_observed"] == fast_t2["ge_observed"], f"{ref_t2['ge_observed']} != {fast_t2['ge_observed']}"

    # 2. Parity vs check_directional_spin.directional_sign_test
    tr, te = np.arange(80), np.arange(80, 123)
    v_ref, _, _ = cds_ref.predict_direction(ph, w, tr, te)
    v_fast, _, _ = predict_direction_k(ph, w, tr, te, max_odd=5)
    np.testing.assert_allclose(v_ref, v_fast, atol=1e-13)
    ref_dir = cds_ref.directional_sign_test(v_ref, draws=16384, seed=888, chunk=4096)
    fast_dir = directional_test_fast(v_fast, draws=16384, seed=888, chunk=4096)
    assert ref_dir["dir_ge"] == fast_dir["dir_ge"], f"{ref_dir['dir_ge']} != {fast_dir['dir_ge']}"

    # 3. Bandwidth-matched D = H10(R/2) - H5(R) exact 2^10 exhaustive check
    ph10 = rng.random(10)
    w10 = rng.uniform(0.2, 1.0, size=10)
    d_fast = bandwidth_matched_d_test(ph10, w10, draws=16384, seed=999)
    # Direct exhaustive average over 2^10 signs
    sc = 2.0 / float(w10 @ w10)
    hmat = w10[:, None] * np.exp((2j * np.pi) * ph10[:, None] * np.arange(1, 11))
    signs10 = np.array(list(itertools.product([-1.0, 1.0], repeat=10)))
    ev_sum = hmat[:, 1::2].sum(axis=0)
    h5_rep = float(np.max(sc * np.cumsum(np.abs(ev_sum) ** 2) - 4.0 * np.arange(5)))
    assert abs(h5_rep - d_fast["H5_rep"]) < 1e-12
    full_h = np.zeros((1024, 10), dtype=np.complex128)
    full_h[:, 1::2] = ev_sum[None, :]
    full_h[:, 0::2] = signs10 @ hmat[:, 0::2]
    h10_all = np.max(sc * np.cumsum(np.abs(full_h) ** 2, axis=1) - 4.0 * np.arange(10), axis=1)
    exact_p = float((h10_all >= d_fast["H10_half"] - 1e-10).mean())
    assert abs(d_fast["D_sign_p"] - exact_p) < 0.015, f"MC {d_fast['D_sign_p']} vs exact {exact_p}"

    print(
        f"PASS | spin_sign_kernel self-test (T2 exact match ge={fast_t2['ge_observed']}, "
        f"Dir exact match ge={fast_dir['dir_ge']}, D exact-2^10 p={exact_p:.4f} vs MC={d_fast['D_sign_p']:.4f})"
    )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        print("Use --self-test or import spin_sign_kernel")
