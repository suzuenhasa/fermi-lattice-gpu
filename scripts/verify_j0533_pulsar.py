#!/usr/bin/env python3
"""
verify_j0533_pulsar.py — Independent full-precision timing refinement, astrophysical verification,
and 4K diagnostic plate generator for 4FGL J0533.6+5945 (likely FAST PSR J0534+5945).

Reads results/J0533+5945_bary.bin and results/prime51_results.jsonl directly (pure NumPy + SciPy +
Matplotlib; no PINT or FT1/FT2 files required) and writes:
  - results/J0533+5945_timing_fit.json
  - results/J0533_5945_verification_4k.png (H-test diagnostics)
  - optional --out-par FILE (primary K=2 gamma-ray timing solution)
"""
import argparse
import hashlib
import json
import math
import os
import struct
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import i0e
from decimal import Decimal, localcontext
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def load_bary_bin(path):
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        ra0_hr, dec0_deg, epoch_mjd = struct.unpack("<ddd", f.read(24))
        w = np.frombuffer(f.read(n * 8), dtype="<f8").copy()
        mjd = np.frombuffer(f.read(n * 8), dtype="<f8").copy()
        S = np.frombuffer(f.read(5 * n * 8), dtype="<f8").reshape(5, n).copy()
    return n, ra0_hr, dec0_deg, epoch_mjd, w, mjd, S


def h_test(phases, weights, M=20):
    w2 = float(np.sum(weights ** 2))
    if w2 <= 0.0:
        return 0.0, 1, 0.0
    z2 = 0.0
    z2_1 = 0.0
    best_h = 0.0
    best_m = 1
    two_pi_p = 2.0 * np.pi * phases
    for m in range(1, M + 1):
        ang = m * two_pi_p
        c = float(np.dot(weights, np.cos(ang)))
        s = float(np.dot(weights, np.sin(ang)))
        term = 2.0 * (c * c + s * s) / w2
        if m == 1:
            z2_1 = term
        z2 += term
        h = z2 - 4.0 * m + 4.0
        if h > best_h:
            best_h = h
            best_m = m
    return best_h, best_m, z2_1


def phase_model(S, ra0_hr, dec0_deg, F0, F1, ra_hr, dec_deg, F2=0.0):
    # S[1]=dt_s, S[2]=0.5*dt_s^2, S[3]=d(Roemer_s)/d(RA_hr), S[4]=d(Roemer_s)/d(DEC_deg)
    # (exact PINT DE440s designmatrix units: s, s^2, s/hourangle, s/deg)
    p3 = F0 * (ra_hr - ra0_hr)
    p4 = F0 * (dec_deg - dec0_deg)
    ph = F0 * S[1] + F1 * S[2] + p3 * S[3] + p4 * S[4]
    if F2 != 0.0:
        ph = ph + (F2 / 6.0) * (S[1] ** 3)
    return ph


def fmt_hms(ra_hr):
    h = int(ra_hr)
    m = int((ra_hr - h) * 60.0)
    s = ((ra_hr - h) * 60.0 - m) * 60.0
    return f"{h:02d}:{m:02d}:{s:07.4f}"


def fmt_dms(dec_deg):
    sgn = "+" if dec_deg >= 0 else "-"
    a = abs(dec_deg)
    d = int(a)
    m = int((a - d) * 60.0)
    s = ((a - d) * 60.0 - m) * 60.0
    return f"{sgn}{d:02d}:{m:02d}:{s:06.3f}"


def par_angle(value, *, ra):
    """Round once, before splitting into fields, to carry 60 s and wrap 24 h."""
    unit = 10**9
    ticks = round(abs(value) * 3600 * unit)
    if ra:
        ticks = round((value % 24.) * 3600 * unit) % (24 * 3600 * unit)
    sign = "" if ra else ("-" if math.copysign(1., value) < 0 else "+")
    a, tail = divmod(ticks, 3600 * unit)
    m, tail = divmod(tail, 60 * unit)
    s, frac = divmod(tail, unit)
    return f"{sign}{a:02d}:{m:02d}:{s:02d}.{frac:09d}"


def primary_par_lines(k2, start, finish, binary_sha256):
    """Use the fitted numerical values, never the rounded display strings."""
    return [
        "PSRJ           J0534+5945",
        "C 4FGL J0533.6+5945. Gamma-ray timing, K=2 von Mises likelihood.",
        "C Likely radio association. No absolute radio phase alignment assumed.",
        f"C Photon binary SHA256 {binary_sha256}",
        f"RAJ            {par_angle(k2['RA_deg'] / 15., ra=True)}",
        f"DECJ           {par_angle(k2['DEC_deg'], ra=False)}",
        f"F0             {k2['F0_hz']:.17g}",
        f"F1             {k2['F1_hz_s']:.17g}",
        f"PEPOCH         {k2['epoch_mjd']:.17g}",
        f"POSEPOCH       {k2['epoch_mjd']:.17g}",
        f"START          {start:.17g}",
        f"FINISH         {finish:.17g}",
        "UNITS          TDB",
        "EPHEM          DE440s",
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default="results/J0533+5945_bary.bin")
    ap.add_argument("--survey", default="results/prime51_results.jsonl")
    ap.add_argument("--out-json", default="results/J0533+5945_timing_fit.json")
    ap.add_argument("--out-png", default="results/J0533_5945_verification_4k.png")
    ap.add_argument("--out-par", help="Also write the primary K=2 gamma-ray ephemeris to FILE", metavar="FILE")
    args = ap.parse_args()
    if args.out_par is not None:
        other_paths = [args.bin, args.survey, args.out_json, args.out_png]
        if os.path.realpath(args.out_par) in {os.path.realpath(p) for p in other_paths}:
            ap.error("--out-par must be distinct from the inputs, JSON and PNG outputs")

    n, ra0_hr, dec0_deg, epoch_mjd, w, mjd, S = load_bary_bin(args.bin)
    survey_rows = [json.loads(l) for l in open(args.survey) if l.strip()]
    lock = next(r for r in survey_rows if r.get("tag") == "J0533+5945")

    if n <= 1000 or lock.get("hstat_n", 1000) != 1000:
        raise ValueError("This diagnostic requires a 1,000-photon search and lower ranks")
    if abs(epoch_mjd - lock["epoch_mjd"]) > 5.1e-7:
        raise ValueError("Binary and survey have different reference epochs. Re-epoch the model first.")
    with open(args.bin, "rb") as f:
        binary_sha256 = hashlib.sha256(f.read()).hexdigest()
    ord_w = np.argsort(-w, kind="stable")
    if w[ord_w[999]] == w[ord_w[1000]]:
        raise ValueError("Tied weights at split. Supply the original search membership.")
    top500 = ord_w[:500]
    top1k = ord_w[:1000]
    bot1k = ord_w[1000:]

    F0_0, F1_0, ra_0, dec_0 = lock["F0"], lock["F1"], lock["RA_hr"], lock["DEC_deg"]
    ph0 = phase_model(S, ra0_hr, dec0_deg, F0_0, F1_0, ra_0, dec_0)
    raw_h_all, raw_m_all, _ = h_test(ph0, w, M=5)
    raw_h_top1k, _, _ = h_test(ph0[top1k], w[top1k], M=5)
    raw_h_unseen, _, _ = h_test(ph0[bot1k], w[bot1k], M=5)

    # 1. 4D maximum-H refinement on all available photons
    scales = np.array([1e-9, 1e-16, 1e-4, 1e-3])

    def neg_H(u, idx=None):
        F0 = F0_0 + u[0] * scales[0]
        F1 = F1_0 + u[1] * scales[1]
        ra = ra_0 + u[2] * scales[2]
        dec = dec_0 + u[3] * scales[3]
        ph = phase_model(S, ra0_hr, dec0_deg, F0, F1, ra, dec)
        if idx is None:
            return -h_test(ph, w, M=20)[0]
        return -h_test(ph[idx], w[idx], M=20)[0]

    r4 = minimize(neg_H, np.zeros(4), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-5, "maxiter": 5000})
    r4 = minimize(neg_H, r4.x, method="Powell", options={"xtol": 1e-7, "ftol": 1e-6, "maxiter": 5000})
    u_opt = r4.x
    F0_best = float(F0_0 + u_opt[0] * scales[0])
    F1_best = float(F1_0 + u_opt[1] * scales[1])
    ra_best = float(ra_0 + u_opt[2] * scales[2])
    dec_best = float(dec_0 + u_opt[3] * scales[3])
    ph_best = phase_model(S, ra0_hr, dec0_deg, F0_best, F1_best, ra_best, dec_best)

    H_best, M_best, Z1_best = h_test(ph_best, w, M=20)
    H_top1k, _, _ = h_test(ph_best[top1k], w[top1k], M=20)
    H_bot1k, _, _ = h_test(ph_best[bot1k], w[bot1k], M=20)
    H_unw500, _, _ = h_test(ph_best[top500], np.ones(len(top500)), M=20)
    H_unw1k, _, _ = h_test(ph_best[top1k], np.ones(len(top1k)), M=20)
    H_unw2k, _, _ = h_test(ph_best, np.ones(n), M=20)

    # 2. Fit only on the top 1,000 and score the remaining ranks
    rt1 = minimize(lambda u: neg_H(u, top1k), np.zeros(4), method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-5, "maxiter": 5000})
    ph_t1 = phase_model(S, ra0_hr, dec0_deg,
                        F0_0 + rt1.x[0] * scales[0], F1_0 + rt1.x[1] * scales[1],
                        ra_0 + rt1.x[2] * scales[2], dec_0 + rt1.x[3] * scales[3])
    H_unseen_strict, M_us, _ = h_test(ph_t1[bot1k], w[bot1k], M=20)
    H_unseen_strict_unw, _, _ = h_test(ph_t1[bot1k], np.ones(len(bot1k)), M=20)

    if not (r4.success and rt1.success):
        raise RuntimeError(f"Check fit convergence: full={r4.message}, top={rt1.message}")
    # 3. Exploratory 5D (+F2) fit on all photons
    def neg_H_5d(u):
        return -h_test(phase_model(S, ra0_hr, dec0_deg,
                                   F0_best + u[0] * 1e-9, F1_best + u[1] * 1e-16,
                                   ra_best + u[2] * 1e-4, dec_best + u[3] * 1e-3,
                                   F2=u[4] * 1e-24), w, M=20)[0]
    r5 = minimize(neg_H_5d, np.zeros(5), method="Nelder-Mead", options={"maxiter": 5000})
    H_5d = float(-r5.fun)
    F2_5d = float(r5.x[4] * 1e-24)

    # 3b. Smooth unbinned photon-level Poisson log-likelihood (Kerr 2019 / Pletsch & Clark 2015)
    # The upper envelope of continuous H branches can have cusps. The smooth
    # template likelihood also has multiple local maxima. Fit from many starts.
    ref_F0_m, ref_F1_m, ref_ra_m, ref_dec_m = F0_best, F1_best, ra_best, dec_best
    cosd_m = math.cos(math.radians(ref_dec_m))
    with localcontext() as ctx:
        ctx.prec = 52
        Df = Decimal.from_float
        cf = (Df(ref_F0_m), Df(ref_F1_m), Df(ref_F0_m) * (Df(ref_ra_m) - Df(ra0_hr)), Df(ref_F0_m) * (Df(ref_dec_m) - Df(dec0_deg)))
        x_mle0 = np.array([float(sum(c * Df(v) for c, v in zip(cf, S[1:, i])) % 1) for i in range(n)], dtype=np.float64)
    J_mle = np.vstack([
        1e-11 * (S[1] + (ref_ra_m - ra0_hr) * S[3] + (ref_dec_m - dec0_deg) * S[4]),
        1e-19 * S[2],
        (ref_F0_m / (54000.0 * cosd_m)) * S[3],
        (ref_F0_m / 3600.0) * S[4],
    ])

    def neg_ll_vm(z, K):
        ph = x_mle0 + z[:4] @ J_mle
        logits = np.concatenate([[0.0], np.clip(z[4:4 + K], -12.0, 12.0)])
        logits -= logits.max()
        a = np.exp(logits)
        a /= a.sum()
        f_phi = np.full_like(ph, a[0])
        for k in range(K):
            mu = z[4 + K + 2 * k]
            kap = math.exp(np.clip(z[4 + K + 2 * k + 1], -3.0, 5.5))
            f_phi += a[k + 1] * np.exp(kap * (np.cos(2.0 * np.pi * (ph - mu)) - 1.0)) / i0e(kap)
        return -float(np.sum(np.log(np.maximum(1e-30, (1.0 - w) + w * f_phi))))

    # Multi-start, box-constrained optimization. Each pulse is periodic in mu.
    # Keep the scalar evaluator above as an independent check at the best fit.
    from scipy.special import i1e, softmax

    unbinned_mle = {}
    for K, t_start in ((2, [0.5, 0.5, 0.16, 2.2, 0.34, 2.2]),
                       (3, [0.5, 0.5, 0.0, 0.15, 2.5, 0.25, 2.0, 0.36, 2.5])):
        # Scaled timing coordinates, logits, phases in cycles, log concentrations.
        weights_scale = np.array([2.5, 3., .4, .7] + [1.]*K + [.025, 1.]*K)
        mu_idx = slice(4+K, None, 2)
        kap_idx = slice(5+K, None, 2)
        bounds = [(None, None)]*4 + [(-12., 12.)]*K + [(None, None), (-3., 5.5)]*K

        def nll_grad(x):
            z = weights_scale*x
            a = softmax(np.r_[0., z[4:4+K]])
            kap = np.exp(z[kap_idx])
            phase = x_mle0 + z[:4] @ J_mle
            ang = 2*np.pi*(phase[None, :] - z[mu_idx, None])
            c = np.cos(ang)
            y = (a[1:]/i0e(kap))[:, None]*np.exp(kap[:, None]*(c-1))
            f = a[0] + y.sum(axis=0)
            prob = (1-w) + w*f
            u = w/prob
            r = y*u[None, :]
            dmu = (2*np.pi)*np.sin(ang)*r*kap[:, None]
            g = np.empty_like(x)
            g[:4] = J_mle @ dmu.sum(axis=0)
            g[4:4+K] = a[1:]*(u @ f) - r.sum(axis=1)
            g[mu_idx] = -dmu.sum(axis=1)
            g[kap_idx] = -kap*((r*c).sum(axis=1) - r.sum(axis=1)*i1e(kap)/i0e(kap))
            return -float(np.log(prob).sum()), g*weights_scale

        # Randomize both the timing and the template. Varying timing alone can
        # leave two starts in the same local optimum for the pulse template.
        seed = 2026
        rng = np.random.default_rng(seed)
        starts = [np.r_[np.zeros(4), t_start]/weights_scale]
        center = np.angle(np.dot(w, np.exp(2j*np.pi*x_mle0))) / (2*np.pi)
        for i in range(63):
            x = np.empty_like(weights_scale)
            x[:4] = rng.normal(size=4)*(.8, 1.5, 3., 6.)[i % 4]
            x[4:4+K] = rng.uniform(-2., .5, K)
            halfwidth = .5 if i % 5 == 0 else .18
            x[mu_idx] = (center + rng.uniform(-halfwidth, halfwidth, K))/.025
            x[kap_idx] = rng.uniform(.5, 5.45, K)
            starts.append(x)
        fits = []
        for i, start in enumerate(starts):
            opt = minimize(nll_grad, start, method="L-BFGS-B", jac=True, bounds=bounds,
                           options={"ftol": 1e-14, "gtol": 1e-7, "maxiter": 600,
                                    "maxls": 40, "maxcor": 18})
            if not (opt.success and np.isfinite(opt.fun) and np.all(np.isfinite(opt.jac))):
                continue
            projected = opt.jac.copy()
            active = []
            for j, (lo, hi) in enumerate(bounds):
                if lo is None:
                    continue
                if opt.x[j] <= lo+1e-7:
                    active.append(j)
                    projected[j] = min(0., projected[j])
                if opt.x[j] >= hi-1e-7:
                    active.append(j)
                    projected[j] = max(0., projected[j])
            norm = float(np.max(np.abs(projected)))
            if norm < 1e-4:
                fits.append((float(-opt.fun), i, opt.x, active, norm))
        if not fits:
            raise RuntimeError(f"No converged template for K={K}")
        value, start_id, x, active, norm = max(fits, key=lambda item: item[0])
        z = x*weights_scale
        if abs(value + neg_ll_vm(z, K)) > 1e-7:
            raise RuntimeError("Vector and scalar pulse likelihoods disagree")

        # Local Gaussian approximation only. Do not report symmetric errors at
        # an active bound or silently turn a negative variance into zero.
        step = 1e-4
        H = np.array([(nll_grad(x+v)[1]-nll_grad(x-v)[1])/(2*step)
                      for v in np.eye(len(x))*step])
        H = (H+H.T)*.5
        eigen = np.linalg.eigvalsh(H)
        cov = None
        if not active and eigen[0] > 1e-10*eigen[-1] and eigen[0] > 0:
            cov = np.linalg.inv(H)*np.outer(weights_scale, weights_scale)
        sig = [None]*4 if cov is None else (np.sqrt(np.diag(cov)[:4])*[1e-11, 1e-19, 1., 1.]).tolist()
        a = softmax(np.r_[0., z[4:4+K]])
        f = float(ref_F0_m + z[0]*1e-11)
        fd = float(ref_F1_m + z[1]*1e-19)
        ra = float(ref_ra_m*15. + z[2]/(3600.*cosd_m))
        dec = float(ref_dec_m + z[3]/3600.)
        unbinned_mle[f"von_mises_K{K}"] = {
            "logL": value, "AIC": 2*len(x)-2*value, "BIC": len(x)*math.log(n)-2*value,
            "epoch_mjd": epoch_mjd,
            "F0_hz": f, "F0_1sigma_hz": sig[0],
            "F1_hz_s": fd, "F1_1sigma_hz_s": sig[1],
            "RA_deg": ra, "RA_hms": fmt_hms(ra/15.), "east_1sigma_arcsec": sig[2],
            "DEC_deg": dec, "DEC_dms": fmt_dms(dec), "north_1sigma_arcsec": sig[3],
            "template": {"uniform": float(a[0]), "amplitudes": a[1:].tolist(),
                         "mu_cycles": (z[mu_idx] % 1.).tolist(), "kappa": np.exp(z[kap_idx]).tolist()},
            "fit_parameters": z.tolist(),
            "parameter_order": "dF0/1e-11, dF1/1e-19, east_arcsec, north_arcsec, K logits, K pairs (mu_cycles, log_kappa)",
            "reference": "refined_4d_ephemeris",
            "method": "best converged local fit, L-BFGS-B with analytic gradient",
            "seed": seed, "n_starts": len(starts), "n_converged": len(fits), "best_start": start_id,
            "converged_logL": {str(i): v for v, i, *_ in fits},
            "max_projected_gradient_scaled": norm,
            "active_bound_indices": active, "log_kappa_limits": [-3., 5.5],
            "hessian_eigenvalues_scaled": eigen.tolist(),
            "covariance": None if cov is None else cov.tolist(),
            "uncertainty": ("local inverse Hessian with free template, conditional on weights and K"
                            if cov is not None else "unavailable at constraints or unreliable curvature"),
        }

    # 4. Signed fixed-axis offsets. A change in H has no assumed sigma mapping.
    # Reduce the reference phase once. Apply small phase increments before
    # evaluating harmonics to avoid cancellation across billions of turns.
    x0 = np.remainder(ph_best, 1.0)
    axis = (S[1] + (ra_best-ra0_hr)*S[3] + (dec_best-dec0_deg)*S[4],
            S[2], F0_best*S[3]/(54000.0*math.cos(math.radians(dec_best))),
            F0_best*S[4]/3600.0)
    target = h_test(x0, w, M=20)[0] - 4.0

    def crossing(column, step):
        def residual(u):
            return h_test(x0 + (u*step)*column, w, M=20)[0] - target
        for j in range(1, 1001):
            if residual(j) <= 0:
                return step * brentq(residual, j-1, j, xtol=1e-9)
        raise RuntimeError("No delta-H crossing found in scan")

    widths = {}
    for name, v, size in zip(("F0_Hz", "F1_Hz_s", "east_arcsec", "north_arcsec"),
                             axis, (1e-12, 1e-20, 0.02, 0.02)):
        widths[name] = [crossing(v, -size), crossing(v, size)]

    # 5. 4-quarter & half-mission split-epoch coherence
    qs = np.linspace(mjd.min(), mjd.max(), 5)
    qid = np.searchsorted(qs[1:-1], mjd, side="right")
    quarters = []
    for qi in range(4):
        sel = qid == qi
        hq, mq, _ = h_test(ph_best[sel], w[sel], M=20)
        ang = 2.0 * np.pi * ph_best[sel]
        phi_pk = (math.atan2(float(np.dot(w[sel], np.sin(ang))), float(np.dot(w[sel], np.cos(ang)))) / (2 * math.pi)) % 1.0
        quarters.append({
            "quarter": qi + 1, "mjd_start": round(float(qs[qi]), 2), "mjd_end": round(float(qs[qi + 1]), 2),
            "n_photons": int(sel.sum()), "H": round(hq, 2), "M": int(mq), "fund_phase": round(phi_pk, 4),
        })
    half = mjd <= float(np.median(mjd))
    halves = {}
    for lbl, sel in (("first_half", half), ("second_half", ~half)):
        hh, mh, _ = h_test(ph_best[sel], w[sel], M=20)
        ang = 2.0 * np.pi * ph_best[sel]
        phi_pk = (math.atan2(float(np.dot(w[sel], np.sin(ang))), float(np.dot(w[sel], np.cos(ang)))) / (2 * math.pi)) % 1.0
        halves[lbl] = {"n_photons": int(sel.sum()), "H": round(hh, 2), "M": int(mh), "fund_phase": round(phi_pk, 4)}

    # 6. Sub-harmonic & harmonic check
    harmonics = {}
    for lbl, fac in (("F0/3", 1.0 / 3.0), ("F0/2", 0.5), ("F0", 1.0), ("2*F0", 2.0), ("3*F0", 3.0)):
        ph_f = phase_model(S, ra0_hr, dec0_deg, F0_best * fac, F1_best * fac, ra_best, dec_best)
        hf, mf, z1f = h_test(ph_f, w, M=20)
        harmonics[lbl] = {"freq_hz": round(F0_best * fac, 9), "H": round(hf, 2), "M": int(mf), "Z2_1": round(z1f, 2)}

    # 7. Sky-position Roemer-delay 1D offsets + 2D grid around FL16Y catalog center
    cosd = math.cos(math.radians(dec_best))
    roemer_offsets = []
    for dam in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0):
        ddeg = dam / 60.0
        h_ra = h_test(phase_model(S, ra0_hr, dec0_deg, F0_best, F1_best, ra_best + ddeg / (15.0 * cosd), dec_best), w)[0]
        h_dec = h_test(phase_model(S, ra0_hr, dec0_deg, F0_best, F1_best, ra_best, dec_best + ddeg), w)[0]
        roemer_offsets.append({"offset_arcmin": dam, "H_dRA": round(h_ra, 2), "H_dDEC": round(h_dec, 2)})

    # Derived pulsar physics
    ra_deg = ra_best * 15.0
    ra0_deg = ra0_hr * 15.0
    sep_cat_arcmin = 60.0 * math.hypot((ra_deg - ra0_deg) * math.cos(math.radians(dec0_deg)), dec_best - dec0_deg)
    P0_s = 1.0 / F0_best
    Pdot = -F1_best / (F0_best ** 2)
    tau_myr = (P0_s / (2.0 * Pdot)) / (365.25 * 86400.0 * 1e6)
    Bs_G = 3.2e19 * math.sqrt(P0_s * Pdot)
    Edot = 4.0 * math.pi ** 2 * 1e45 * F0_best * abs(F1_best)

    # The H-test maximum anchors the likelihood calculation and its own
    # diagnostics. The primary timing product follows the README's K=2 choice.
    primary_key = "von_mises_K2"
    primary = unbinned_mle[primary_key]
    par_lines = primary_par_lines(primary, mjd.min(), mjd.max(), binary_sha256)
    h_test_par_lines = [
        "PSRJ           J0534+5945",
        "C Likely radio association. No absolute radio phase alignment assumed.",
        f"RAJ            {fmt_hms(ra_best)}",
        f"DECJ           {fmt_dms(dec_best)}",
        f"F0             {F0_best:.17g}",
        f"F1             {F1_best:.17g}",
        f"PEPOCH         {epoch_mjd:.8f}",
        f"POSEPOCH       {epoch_mjd:.8f}",
        f"START          {float(mjd.min()):.6f}",
        f"FINISH         {float(mjd.max()):.6f}",
        "UNITS          TDB",
        "EPHEM          DE440s",
    ]

    fit_out = {
        "candidate_name": "4FGL J0533.6+5945",
        "likely_radio_counterpart": "PSR J0534+5945",
        "binary_sha256": binary_sha256,
        "unbinned_poisson_mle": unbinned_mle,
        "fixed_axis_delta_H4_offsets": widths,
        "offset_definition": "Signed offsets at Hmax minus 4 with other parameters fixed. No confidence calibration.",
        "top1000_only_fit": {
            "epoch_mjd": epoch_mjd, "F0_hz": F0_0 + rt1.x[0]*scales[0],
            "F1_hz_s": F1_0 + rt1.x[1]*scales[1], "RA_hr": ra_0 + rt1.x[2]*scales[2],
            "DEC_deg": dec_0 + rt1.x[3]*scales[3], "score_harmonic_limit": 20,
            "lower_rank_count": int(len(bot1k)), "lower_rank_best_m": int(M_us),
            "training_binary_rows_zero_based": top1k.tolist(),
        },
        "exploratory_full_fit_with_F2": {
            "converged": bool(r5.success), "epoch_mjd": epoch_mjd,
            "F0_hz": F0_best + r5.x[0]*1e-9, "F1_hz_s": F1_best + r5.x[1]*1e-16,
            "RA_hr": ra_best + r5.x[2]*1e-4, "DEC_deg": dec_best + r5.x[3]*1e-3,
            "F2_hz_s2": F2_5d, "H20": H_5d,
        },
        "catalog_source": "FL16Y J0533.7+5945 (4FGL J0533.6+5945)",
        "data_file": args.bin,
        "n_photons": int(n),
        "mjd_start": float(mjd.min()),
        "mjd_end": float(mjd.max()),
        "span_yr": round(float((mjd.max() - mjd.min()) / 365.25), 3),
        "catalog_position": {"ra_hr": ra0_hr, "ra_deg": ra0_deg, "dec_deg": dec0_deg, "r95_arcmin": lock.get("r95_arcmin", 2.34)},
        "search_lockon": {
            "raw_score_harmonic_limit": 5, "search_log_epoch_mjd": lock["epoch_mjd"],
            "trials_run": lock["trials_run"], "best_seed": lock["best_seed"],
            "search_H_heldout": lock["best_H"], f"raw_H_all{n}": round(raw_h_all, 2),
            "raw_H_top1000": round(raw_h_top1k, 2), f"raw_H_unseen_1001_{n}": round(raw_h_unseen, 2),
            "F0": F0_0, "F1": F1_0, "RA_hr": ra_0, "DEC_deg": dec_0,
        },
        "refined_4d_ephemeris": {
            "epoch_mjd": epoch_mjd,
            "F0_hz": F0_best,
            "F1_hz_s": F1_best,
            "RA_hr": ra_best, "RA_deg": ra_deg, "RA_hms": fmt_hms(ra_best),
            "DEC_deg": dec_best, "DEC_dms": fmt_dms(dec_best),
            "offset_from_fl16y_arcmin": round(sep_cat_arcmin, 3),
            "P0_ms": P0_s * 1000.0, "Pdot_s_s": Pdot,
            "tau_c_Myr": round(tau_myr, 3), "B_surf_G": float(f"{Bs_G:.3e}"), "Edot_erg_s": float(f"{Edot:.3e}"),
        },
        "verification": {
            "sky_map_center_H5_top1000": h_test(ph_best[top1k], w[top1k], M=5)[0],
            f"H_all{n}_weighted": round(H_best, 2), "M_best": int(M_best), "Z2_1": round(Z1_best, 2),
            "H_top1000_weighted": round(H_top1k, 2), f"H_unseen_1001_{n}_allfit": round(H_bot1k, 2),
            f"H_unseen_1001_{n}_strict_top1k_fit": round(H_unseen_strict, 2),
            f"H_unseen_1001_{n}_strict_unweighted": round(H_unseen_strict_unw, 2),
            f"H_unweighted_500_1000_{n}": [round(H_unw500, 2), round(H_unw1k, 2), round(H_unw2k, 2)],
            "H_5d_with_F2": round(H_5d, 2), "F2_hz_s2": float(f"{F2_5d:.4e}"),
            "quarters": quarters, "halves": halves,
            "harmonics": harmonics, "roemer_offsets": roemer_offsets,
        },
        "primary_ephemeris": f"unbinned_poisson_mle.{primary_key}",
        "par_ephemeris": par_lines,
        "h_test_par_ephemeris": h_test_par_lines,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(fit_out, f, indent=2)
    print(f"[saved] {args.out_json}")
    if args.out_par is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_par)), exist_ok=True)
        with open(args.out_par, "w", encoding="ascii", newline="\n") as f:
            f.write("\n".join(par_lines) + "\n")
        print(f"[saved] {args.out_par}")
    print(f"  4FGL J0533.6+5945 | Primary K=2 | F0={primary['F0_hz']:.17g} Hz | "
          f"F1={primary['F1_hz_s']:+.16e} Hz/s | RA={primary['RA_hms']} DEC={primary['DEC_dms']}")
    print(f"  H-test diagnostics | H({n})={H_best:.2f} (M={M_best}) | Unweighted H({n})={H_unw2k:.2f} | Lower ranks 1001–{n} H={H_unseen_strict:.2f}")

    # ========================================================================
    # 4K 4-Panel Verification & Discovery Plate
    # ========================================================================
    # Center pulse peak at phase 0.5 for crisp visual presentation
    ang1 = 2.0 * np.pi * ph_best
    phi_shift = 0.5 - (math.atan2(float(np.dot(w, np.sin(ang1))), float(np.dot(w, np.cos(ang1)))) / (2 * math.pi)) % 1.0
    ph_plot = (ph_best + phi_shift) % 1.0

    plt.rcParams.update({
        "figure.facecolor": "#0B0F17", "axes.facecolor": "#111827", "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0", "xtick.color": "#94A3B8", "ytick.color": "#94A3B8",
        "text.color": "#F1F5F9", "grid.color": "#1E293B", "font.family": "DejaVu Sans",
    })
    fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
    gs = gridspec.GridSpec(2, 2, hspace=0.33, wspace=0.22, left=0.06, right=0.965, top=0.885, bottom=0.075)

    fig.suptitle(
        "Blind gamma-ray pulsations from 4FGL J0533.6+5945 (likely FAST PSR J0534+5945)",
        fontsize=15.8, fontweight="bold", color="#F8FAFC", y=0.966
    )
    fig.text(
        0.5, 0.927,
        f"H-test fit  |  P0 = {P0_s*1000:.6f} ms (F0 = {F0_best:.10f} Hz)  |  F1 = {F1_best:+.3e} Hz/s  |  "
        f"RA = {fmt_hms(ra_best)}, DEC = {fmt_dms(dec_best)}  |  "
        f"H({n}) = {H_best:.1f}  |  τc = {tau_myr:.2f} Myr, Edot = {Edot:.1e} erg/s",
        ha="center", fontsize=9.8, color="#94A3B8"
    )

    # Panel A: 18.4-yr Phase-Time Waterfall + Folded Weighted Profile (sub-grid)
    gsA = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1.0, 2.2], hspace=0.06)
    axA_top = fig.add_subplot(gsA[0])
    axA_bot = fig.add_subplot(gsA[1], sharex=axA_top)
    bins = np.linspace(0.0, 2.0, 65)
    ph2 = np.concatenate([ph_plot, ph_plot + 1.0])
    w2_arr = np.concatenate([w, w])
    hist_w, edges = np.histogram(ph2, bins=bins, weights=w2_arr)
    axA_top.step(edges[:-1], hist_w, where="post", color="#38BDF8", lw=1.8)
    axA_top.fill_between(edges[:-1], hist_w, step="post", color="#38BDF8", alpha=0.28)
    axA_top.set_ylabel("Weighted\nCounts", fontsize=8.5)
    axA_top.set_title(f"A. 18.4-Year Phase-Coherent Pulse Profile & Waterfall (H({n}) = {H_best:.1f}, Unweighted = {H_unw2k:.1f})",
                      fontsize=10.5, fontweight="bold", pad=6)
    axA_top.grid(True, alpha=0.22, linestyle="--")
    plt.setp(axA_top.get_xticklabels(), visible=False)

    order_plot = np.argsort(w)
    sc_mjd = np.concatenate([mjd[order_plot], mjd[order_plot]])
    sc_ph = np.concatenate([ph_plot[order_plot], ph_plot[order_plot] + 1.0])
    sc_w = np.concatenate([w[order_plot], w[order_plot]])
    sca = axA_bot.scatter(sc_ph, sc_mjd, c=sc_w, cmap="plasma", s=7.0, alpha=0.85, vmin=0.05, vmax=0.95)
    axA_bot.set_xlim(0.0, 2.0)
    axA_bot.set_ylim(mjd.min() - 80, mjd.max() + 80)
    axA_bot.set_xlabel("Rotational Phase φ (2 full cycles shown)")
    axA_bot.set_ylabel("Arrival Time (MJD, 2008–2026)")
    axA_bot.grid(True, alpha=0.20, linestyle="--")
    cbar = fig.colorbar(sca, ax=[axA_top, axA_bot], fraction=0.032, pad=0.015)
    cbar.set_label("Photon Weight w", fontsize=8.0)

    # Panel B: 2D Sky-Position Roemer-Delay Localization Map
    axB = fig.add_subplot(gs[0, 1])
    g_ra = np.linspace(-1.2, 1.2, 61)
    g_dec = np.linspace(-1.2, 1.2, 61)
    cosd_0 = math.cos(math.radians(dec_best))
    Hmap = np.zeros((len(g_dec), len(g_ra)), dtype=np.float64)
    S1_1k, S2_1k, S3_1k, S4_1k, w_1k = S[1, top1k], S[2, top1k], S[3, top1k], S[4, top1k], w[top1k]
    base_ph = F0_best * S1_1k + F1_best * S2_1k
    w2_1k = float(np.sum(w_1k ** 2))
    for j, dy_am in enumerate(g_dec):
        dec_g = dec_best + dy_am / 60.0
        p4_g = F0_best * (dec_g - dec0_deg)
        ph_y = base_ph + p4_g * S4_1k
        for i, dx_am in enumerate(g_ra):
            ra_g = ra_best + (dx_am / 60.0) / (15.0 * cosd_0)
            ph_g = ph_y + (F0_best * (ra_g - ra0_hr)) * S3_1k
            tp = 2.0 * np.pi * ph_g
            z2 = 0.0; bh = 0.0
            for m in range(1, 6):
                c = float(np.dot(w_1k, np.cos(m * tp)))
                s = float(np.dot(w_1k, np.sin(m * tp)))
                z2 += 2.0 * (c * c + s * s) / w2_1k
                hv = z2 - 4.0 * m + 4.0
                if hv > bh: bh = hv
            Hmap[j, i] = bh
    imB = axB.imshow(Hmap, origin="lower", extent=[g_ra[0], g_ra[-1], g_dec[0], g_dec[-1]],
                     cmap="inferno", aspect="equal", vmin=0, vmax=max(300.0, Hmap.max()))
    axB.scatter([0.0], [0.0], s=140, facecolors="none", edgecolors="#22C55E", lw=2.0,
                label=f"Timing position (top 1,000, H5 = {Hmap[len(g_dec)//2, len(g_ra)//2]:.2f})")
    cbarB = fig.colorbar(imB, ax=axB, fraction=0.042, pad=0.02)
    cbarB.set_label("Top-1000 H-statistic (M <= 5)", fontsize=8.2)
    axB.set_xlabel("ΔRA · cos(δ) from Timing Solution (arcmin)")
    axB.set_ylabel("ΔDEC from Timing Solution (arcmin)")
    axB.set_title("B. Earth-Orbital Roemer-Delay Sky Lock (Collapses at 0.5')",
                  fontsize=10.3, fontweight="bold", pad=8)
    axB.legend(loc="upper right", fontsize=8.0, framealpha=0.90, facecolor="#0F172A", edgecolor="#334155")

    # Panel C: Quarterly profiles and lower-ranked photons
    axC = fig.add_subplot(gs[1, 0])
    q_cols = ["#38BDF8", "#22C55E", "#F59E0B", "#A78BFA"]
    pbins = np.linspace(0.0, 1.0, 25)
    pcent = 0.5 * (pbins[:-1] + pbins[1:])
    for qi in range(4):
        sel = qid == qi
        hvals, _ = np.histogram(ph_plot[sel], bins=pbins, weights=w[sel])
        hnorm = hvals / max(1e-6, hvals.mean())
        axC.step(np.concatenate([pcent, pcent + 1.0]), np.concatenate([hnorm, hnorm]),
                 where="mid", color=q_cols[qi], lw=1.8, alpha=0.92,
                 label=f"Q{qi+1} ({2008.6 + qi*4.6:.1f}–{2008.6 + (qi+1)*4.6:.1f}, N={sel.sum()}, H={quarters[qi]['H']:.1f})")
    # Fit on the upper ranks only. The figure shares one display phase shift.
    ph_t1_plot = (ph_t1 + phi_shift) % 1.0
    hu, _ = np.histogram(ph_t1_plot[bot1k], bins=pbins, weights=w[bot1k])
    hunorm = hu / max(1e-6, hu.mean())
    axC.step(np.concatenate([pcent, pcent + 1.0]), np.concatenate([hunorm, hunorm]),
             where="mid", color="#F43F5E", lw=2.3, ls="--",
             label=f"Ranks 1001–{n} (top-1k fit, H={H_unseen_strict:.1f})")
    axC.axhline(1.0, color="#64748B", ls=":", lw=1.0)
    axC.set_xlim(0.0, 2.0)
    axC.set_xlabel("Rotational Phase φ (2 full cycles shown)")
    axC.set_ylabel("Normalized Weighted Pulse Intensity")
    axC.set_title("C. Four time intervals and lower-ranked photons",
                  fontsize=10.5, fontweight="bold", pad=8)
    axC.grid(True, alpha=0.22, linestyle="--")
    axC.legend(loc="upper right", fontsize=7.6, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # Panel D: 51-Target Prime High-Lat Blind Survey H-Test Distribution
    axD = fig.add_subplot(gs[1, 1])
    rows_s = sorted(survey_rows, key=lambda r: r["best_H"], reverse=True)
    hs_all = [r["best_H"] for r in rows_s]
    xs_d = np.arange(1, len(rows_s) + 1)
    bar_cols = ["#22C55E" if r["tag"] == "J0533+5945" else ("#38BDF8" if r["tag"] == "J1622-7204" else "#475569")
                for r in rows_s]
    axD.bar(xs_d, hs_all, color=bar_cols, width=0.82, edgecolor="#0B0F17", lw=0.4)
    thresholds = {r.get("h_thresh") for r in rows_s}
    if len(thresholds) == 1:
        threshold = thresholds.pop()
        if threshold is None:
            threshold, origin = 75.0, "reported in README"
        else:
            origin = "logged"
        axD.axhline(threshold, color="#F43F5E", ls="--", lw=1.4,
                    label=f"Threshold H = {threshold:g} ({origin})")
    others = [r["best_H"] for r in rows_s if not r.get("locked_on")]
    if others:
        axD.axhline(max(others), color="#94A3B8", ls=":", lw=1.1,
                    label=f"Maximum over {len(others)} non-triggering targets (H = {max(others):.1f})")
    for rank, r in enumerate(rows_s, 1):
        if r["tag"] not in ("J0533+5945", "J1622-7204"):
            continue
        focus = r["tag"] == "J0533+5945"
        name = "4FGL J0533.6+5945" if focus else "PSR J1622-7204 (control)"
        text = f"{name}\nSearch H = {r['best_H']:.1f} (trial {r['trials_run']})"
        if focus:
            text += f"\nRefined H({n}) = {H_best:.1f}"
        col = bar_cols[rank-1]
        axD.annotate(text, xy=(rank, r["best_H"]), xytext=(7 if focus else 9, r["best_H"] + (-18 if focus else 6)),
                     fontsize=8.3, fontweight="bold", color=col,
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
                     bbox=dict(boxstyle="round,pad=0.28", facecolor="#0B0F17", edgecolor=col, lw=1.0))
    axD.set_xlim(0, len(rows_s) + 1)
    axD.set_ylim(0, max(hs_all) * 1.15)
    axD.set_xlabel(f"FL16Y target rank ({len(rows_s)} targets, {sum(r['trials_run'] for r in rows_s):,} trials)")
    axD.set_ylabel("Best search H (subset excluded)")
    axD.set_title(f"D. Blind Fermi-LAT survey ({len(rows_s)-len(others)} triggers in {len(rows_s)} targets)",
                  fontsize=10.3, fontweight="bold", pad=8)
    axD.grid(True, axis="y", alpha=0.22, linestyle="--")
    axD.legend(loc="upper right", fontsize=8.0, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    plt.savefig(args.out_png, dpi=200)
    plt.close(fig)
    print(f"[saved] {args.out_png}")


if __name__ == "__main__":
    main()
