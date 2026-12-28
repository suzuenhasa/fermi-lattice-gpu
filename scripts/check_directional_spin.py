#!/usr/bin/env python3
"""
check_directional_spin.py — Frozen 1-DOF Directional Holdout Confirmation Test for
Repeating Odd-Harmonic Pulse Asymmetry (m = 1, 3, 5).

Protocol:
  1. Compute unwrapped half-frequency phases for all 2,000 photons under ONE frozen timing
     model (3-limb f72 p_f72, divisor = 2) and ONE shared phase origin before wrapping.
  2. Fit the 6D alternating-pulse template beta = (X_train^T X_train)^+ X_train^T 1
     via least squares on the training split (e.g., pooled1420 = scoring920 U lower_even500).
  3. Project each strictly disjoint reserved photon (confirm_odd500) onto beta:
         v = X_holdout @ beta / ||X_holdout @ beta||_2
     so that Z = sum(v) has conditional mean 0 and variance 1 under independent fair
     half-cycle parity flips on the reserved photons (given weights, doubled phases, and beta).
  4. Estimate the one-sided upper-tail probability via Rademacher sign flips (a reversed
     alternation pattern Z < 0 counts against replication).

Invariance:
  - Invariant to any global constant phase shift phi -> phi + delta applied identically
    to both splits.
  - Negates v -> -v if either split shifts by +0.5 cycle relative to the other; an
    arbitrary phase reset between splits is invalid.
"""

import argparse
import hashlib
import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm


def odd_features(phases_half, weights) -> np.ndarray:
    """Return N x 6 weighted odd-harmonic design matrix [w cos(2pi m phi), w sin(2pi m phi)], m=1,3,5."""
    p = np.asarray(phases_half, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (p.ndim != 1 or p.shape != w.shape or len(p) == 0 or
            not np.isfinite(p).all() or not np.isfinite(w).all() or
            np.any(w < 0.0) or not np.any(w > 0.0)):
        raise ValueError("Supply finite 1D phases and nonnegative weights with positive total weight")
    ang = p[:, None] * (2.0 * np.pi * np.array([1.0, 3.0, 5.0]))
    return w[:, None] * np.hstack((np.cos(ang), np.sin(ang)))


def predict_direction(phases_half, weights, train_idx, test_idx):
    """
    Fit beta on train_idx and return unit-norm holdout projection vector v on disjoint test_idx.
    Also returns beta (length 6) and the training rank.
    """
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

    x_tr = odd_features(p[tr], w[tr])
    beta, _, rank, _ = np.linalg.lstsq(x_tr, np.ones(len(x_tr), dtype=np.float64), rcond=None)
    x_te = odd_features(p[te], w[te])
    v = x_te @ beta
    nv = float(np.linalg.norm(v))
    if not np.isfinite(nv) or nv < 1e-12:
        raise ValueError("Zero holdout projection norm; no repeating direction to test")
    return v / nv, beta, int(rank)


def directional_sign_test(v, *, draws: int = 262144, seed: int = 202612310, chunk: int = 4096) -> dict:
    """
    One-sided upper-tail Rademacher sign-flip randomization test for Z = sum(v).
    Each random byte encodes 8 independent Rademacher signs via a 256-entry lookup table.
    """
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("v must be a finite non-empty 1D vector")
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        raise ValueError("v must have nonzero norm")
    u = v / nv
    z_obs = float(u.sum())
    max_abs = float(np.max(np.abs(u)))
    kurt_excess = float(-2.0 * np.sum(u ** 4))

    res = {
        "n_holdout": int(len(u)),
        "direction_Z": z_obs,
        "norm_asymptotic_p": float(norm.sf(z_obs)),
        "max_abs_loading": max_abs,
        "conditional_excess_kurtosis": kurt_excess,
    }
    if draws > 0:
        rng = np.random.default_rng(seed)
        q = np.pad(u, (0, (-len(u)) % 8)).reshape(-1, 8)
        signs = 2.0 * np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1) - 1.0
        table = q @ signs.T
        ix = np.arange(len(q))
        ge = 0
        for j in range(0, draws, chunk):
            sz = min(chunk, draws - j)
            bits = rng.integers(256, size=(sz, len(q)), dtype=np.uint8)
            sims = table[ix, bits].sum(axis=1)
            ge += int((sims >= z_obs - 1e-10).sum())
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


def holm_bonferroni(pvals: list) -> list:
    """Return Holm-Bonferroni step-down adjusted p-values in the original input order."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals, kind="stable")
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def self_test():
    """Run deterministic invariants, exact 2^10 sign enumeration, and error checks."""
    rng = np.random.default_rng(20261231)
    p = rng.random(73)
    w = rng.random(73) + 0.05
    tr = np.arange(44)
    te = np.arange(44, 73)

    v, _, r = predict_direction(p, w, tr, te)
    assert r == 6 and abs(np.linalg.norm(v) - 1.0) < 1e-13
    # Global phase-shift invariance
    v_shift, _, _ = predict_direction(p + 0.271828, w, tr, te)
    np.testing.assert_allclose(v_shift, v, atol=2e-14)
    # Relative half-cycle flip negates v
    p_flip = p.copy()
    p_flip[te] += 0.5
    v_flip, _, _ = predict_direction(p_flip, w, tr, te)
    np.testing.assert_allclose(v_flip, -v, atol=2e-14)

    # Reject overlapping / invalid indices
    for bad_tr, bad_te in [(tr, tr), (tr, np.r_[te, te]), (tr, np.array([-1]))]:
        try:
            predict_direction(p, w, bad_tr, bad_te)
            raise AssertionError("Expected ValueError on invalid split")
        except ValueError:
            pass

    # Exhaustive 2^10 = 1,024 Rademacher check on small holdout
    p10 = rng.random(30)
    w10 = rng.random(30) + 0.1
    v10, _, _ = predict_direction(p10, w10, np.arange(20), np.arange(20, 30))
    signs10 = np.array(list(itertools.product([-1.0, 1.0], repeat=10)))
    zs = signs10 @ v10
    assert abs(zs.mean()) < 1e-12
    assert abs(zs.var() - 1.0) < 1e-12
    # Check bit-packed sampler agrees exactly with direct unpacked signs
    out = directional_sign_test(v10, draws=4096, seed=77)
    bits = np.random.default_rng(77).integers(256, size=(4096, 2), dtype=np.uint8)
    full = 2.0 * np.unpackbits(bits, axis=1)[:, :10] - 1.0
    assert out["dir_ge"] == int((full @ v10 >= v10.sum() - 1e-10).sum())

    # Holm-Bonferroni check
    hb = holm_bonferroni([0.04, 0.001, 0.02, 0.50])
    np.testing.assert_allclose(hb, [0.08, 0.004, 0.06, 0.50], atol=1e-15)
    print("PASS | check_directional_spin self-test (invariants, overlap rejection, 2^10 enumeration, bit-packed sampler, Holm)")


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run built-in mathematical invariant tests and exit")
    ap.add_argument("--result", type=Path, default=repo / "results/prospective_odd_spin_benchmark.json")
    ap.add_argument("--case-id", default="P_049_J1639_k25")
    ap.add_argument("--draws", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=202612310)
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import benchmark_pulsar_injection as bpi
    import benchmark_paired_calibration as bpc

    data = json.loads(a.result.read_text())
    rows = [x for x in data["cases"] if x["case_id"] == a.case_id]
    if len(rows) != 1:
        ap.error("Supply a unique case_id")
    r = rows[0]
    if not r.get("locked_on") or np.shape(r.get("p_f72")) != (5, 3):
        ap.error("Locked solution with 5x3 p_f72 is required")

    with tempfile.TemporaryDirectory() as td:
        bg = repo / "results/bench_backgrounds" / (r["bg_tag"] + "_bary.bin")
        if hashlib.sha256(bg.read_bytes()).hexdigest() != r["bg_sha256"]:
            ap.error("Background hash mismatch")
        src = Path(td) / "inj.bin"
        bpc.inject_case(bg, r, src)
        n, _, _, _, w, _, S, sha = bpi.load_bary_bin(src)
    if n != 2000 or sha != r["injected_sha256"]:
        ap.error("Regenerated binary hash mismatch")

    order = np.argsort(-w, kind="stable")
    top = np.sort(order[:1000])
    sub = np.asarray(r["best_subset"])
    use920 = np.delete(top, sub)
    lower = order[1000:]
    train1420 = np.r_[use920, np.sort(lower[0::2])]
    confirm500 = np.sort(lower[1::2])

    p_half = bpi.eval_phases_decimal(r["p_vec"], S, p_f72=r["p_f72"], divisor=2)
    v, beta, rank = predict_direction(p_half, w, train1420, confirm500)
    out = directional_sign_test(v, draws=a.draws, seed=a.seed)
    out.update({
        "case_id": r["case_id"],
        "sha256": sha,
        "train_n": int(len(train1420)),
        "train_rank": rank,
        "beta": [float(x) for x in beta],
    })
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
