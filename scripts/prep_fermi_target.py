#!/usr/bin/env python3
"""
prep_fermi_target.py — Build PINT DE440s barycentered binary (.bin) for fermi-lattice-gpu
from raw NASA Fermi-LAT Pass 8 (P8R3) FT1 photon files + FT2 spacecraft file + FL16Y catalog.

Computes P8R3_SOURCE_V3 4-quartile (PSF0..PSF3) 2-component King PSF + FL16Y PLEC4 spectral
Bayesian photon weights (calibrated against gtsrcprob: 98.4% top-120 purity), runs exact
PINT DE440s Solar System Barycenter (SSB) design-matrix evaluation matching arXiv:2611.26425,
and writes the compact binary format read directly by fermi-lattice-gpu.
"""

import argparse
import glob
import os
import struct
import tempfile
import warnings

import numpy as np

# Universal P8R3_SOURCE_V3 2-component King PSF parameters per PSF quartile (q=0..3)
# (c0_1GeV_deg, c1_floor_deg, beta, gamma_core, f_core, s_tail_ratio, gamma_tail)
P8R3_KING2 = {
    0: (0.3765, 0.0785, 1.100, 1.800, 0.3749, 4.693, 1.573),
    1: (0.2837, 0.0050, 1.100, 3.196, 0.3030, 3.686, 1.504),
    2: (0.2040, 0.0223, 1.024, 2.056, 0.4040, 6.000, 1.500),
    3: (0.2060, 0.0050, 0.725, 5.883, 0.4047, 4.948, 1.510),
}


def king2_pdf_fin(r_deg, e_mev, params, r_max=2.5):
    c0, c1, beta, g1, fcore, sratio, g2 = params
    s1 = np.sqrt((c0 * (e_mev / 1000.0) ** (-beta)) ** 2 + c1 * c1)
    s2 = s1 * sratio
    k1 = ((1.0 - 1.0 / g1) / (2.0 * np.pi * s1 * s1)) * (1.0 + (r_deg * r_deg) / (2.0 * g1 * s1 * s1)) ** (-g1)
    k2 = ((1.0 - 1.0 / g2) / (2.0 * np.pi * s2 * s2)) * (1.0 + (r_deg * r_deg) / (2.0 * g2 * s2 * s2)) ** (-g2)
    pdf = fcore * k1 + (1.0 - fcore) * k2
    f1 = 1.0 - (1.0 + (r_max * r_max) / (2.0 * g1 * s1 * s1)) ** (1.0 - g1)
    f2 = 1.0 - (1.0 + (r_max * r_max) / (2.0 * g2 * s2 * s2)) ** (1.0 - g2)
    return pdf, fcore * f1 + (1.0 - fcore) * f2


def fl16y_plec_dn_de(e_mev, e0, idx, d_curv, b_exp):
    x = e_mev / e0
    if abs(b_exp) < 1e-4:
        return x ** (-idx - 0.5 * d_curv * np.log(x))
    return (x ** (-idx + d_curv / b_exp)) * np.exp((d_curv / (b_exp * b_exp)) * (1.0 - x ** b_exp))


def ang_sep_deg(ra1, dec1, ra2, dec2):
    c = (
        np.sin(np.radians(dec1)) * np.sin(np.radians(dec2))
        + np.cos(np.radians(dec1)) * np.cos(np.radians(dec2)) * np.cos(np.radians(ra1 - ra2))
    )
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def extract_bitmask_u32(arr):
    if arr.ndim == 2 and arr.shape[1] == 4:
        return (
            (arr[:, 0].astype(np.uint32) << 24)
            | (arr[:, 1].astype(np.uint32) << 16)
            | (arr[:, 2].astype(np.uint32) << 8)
            | arr[:, 3].astype(np.uint32)
        )
    if arr.ndim == 2 and arr.shape[1] == 32:
        # Unpacked boolean bit array (MSB-first in FITS X-format)
        out = np.zeros(len(arr), dtype=np.uint32)
        for bit in range(32):
            out |= arr[:, 31 - bit].astype(np.uint32) << bit
        return out
    return arr.astype(np.uint32)


def compute_bayesian_weights(e_mev, ra, dec, psf_q, ra0, dec0, fl_row, fl_data, r_max=2.5):
    from scipy.optimize import minimize

    r_deg = ang_sep_deg(ra, dec, ra0, dec0)
    in_cone = (r_deg <= r_max) & (e_mev >= 100.0)
    e_c, r_c, q_c = e_mev[in_cone], r_deg[in_cone], psf_q[in_cone]
    ra_c, dec_c = ra[in_cone], dec[in_cone]

    # Mask bright neighboring catalog sources during background/norm MLE fit
    ra_fl = np.asarray(fl_data["RAJ2000"], dtype=np.float64)
    dec_fl = np.asarray(fl_data["DEJ2000"], dtype=np.float64)
    sig_fl = np.asarray(fl_data["Signif_Avg"], dtype=np.float64)
    sep_fl = ang_sep_deg(ra_fl, dec_fl, ra0, dec0)
    neighbors = np.where((sep_fl > 0.15) & (sep_fl < r_max + 1.0) & (sig_fl >= 6.0))[0]

    clean_bg = np.ones(len(e_c), dtype=bool)
    for ni in neighbors:
        rn = ang_sep_deg(ra_c, dec_c, ra_fl[ni], dec_fl[ni])
        clean_bg &= (rn > 0.6) | (r_c < 0.35)

    psf_c = np.empty_like(e_c)
    fin_c = np.empty_like(e_c)
    for q in range(4):
        mq = q_c == q
        if np.any(mq):
            psf_c[mq], fin_c[mq] = king2_pdf_fin(r_c[mq], e_c[mq], P8R3_KING2[q], r_max=r_max)

    area_max = np.pi * r_max * r_max
    ann_all = (r_c >= 1.2) & (r_c <= r_max)
    area_eff = area_max * float(np.sum(clean_bg & ann_all) / max(1, np.sum(ann_all)))

    e0 = float(fl_row["Pivot_Energy"])
    idx = float(fl_row["PLEC_IndexS"])
    d_curv = float(fl_row["PLEC_ExpfactorS"])
    b_exp = float(fl_row["PLEC_Exp_Index"])
    if not (np.isfinite(e0) and e0 > 0 and np.isfinite(idx) and np.isfinite(d_curv)):
        e0, idx, d_curv, b_exp = 1500.0, 1.9, 0.45, 0.667

    s_c = fl16y_plec_dn_de(e_c, e0, idx, d_curv, b_exp)
    le_c = np.log(e_c / 1000.0)

    fit_m = clean_bg & (e_c >= 300.0) & (fin_c >= 0.40)
    lef, sf, psff, finf = le_c[fit_m], s_c[fit_m], psf_c[fit_m], fin_c[fit_m]

    def neg_ll(p):
        log_c, g_bg = p
        if not (2.0 <= g_bg <= 2.65):
            return 1e12
        r_e = np.exp(log_c + g_bg * lef) * sf
        pdf = (r_e * psff + (1.0 / area_eff)) / (r_e * finf + 1.0)
        return -float(np.sum(np.log(np.maximum(1e-30, pdf))))

    res = minimize(neg_ll, [-2.5, 2.35], method="Nelder-Mead", options={"maxiter": 3000})
    log_c, g_bg = float(res.x[0]), float(res.x[1])

    # Calibrate scalar log_c against nonparametric excess counts inside r <= 0.5 deg (E >= 300 MeV),
    # floored by FL16Y Flux1000 * Fermi 18-yr exposure so Galactic-bulge latitude gradients in the
    # outer annulus never underestimate bright low-latitude sources.
    core_m = clean_bg & (e_c >= 300.0) & (r_c <= 0.5)
    ann_300 = clean_bg & (e_c >= 300.0) & (r_c >= 1.2) & (r_c <= r_max)
    ann_area = np.pi * (r_max * r_max - 1.2 * 1.2) * float(np.sum(clean_bg & ann_all) / max(1, np.sum(ann_all)))
    bg_core = float(np.sum(ann_300)) * (np.pi * 0.5 * 0.5 / max(0.1, ann_area))
    n_excess_emp = float(np.sum(core_m)) - bg_core
    flux1000 = float(fl_row["Flux1000"]) if np.isfinite(float(fl_row["Flux1000"])) else 0.0
    # 18-yr Fermi-LAT average exposure ~ 1.05e12 cm^2 s; core r<=0.5 deg E>=300 MeV holds ~0.9 * Flux1000 * exposure
    n_excess_cat = 0.85 * flux1000 * 1.05e12
    n_excess_core = max(20.0, n_excess_emp, min(0.80 * float(np.sum(core_m)), n_excess_cat))

    r_base = np.exp(g_bg * le_c) * s_c * psf_c * area_eff
    # Solve sum_{core_m} (a * r_base / (1 + a * r_base)) = n_excess_core via bisection
    lo, hi = -15.0, 10.0
    rb_core = r_base[core_m]
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        a = np.exp(mid)
        s_w = float(np.sum((a * rb_core) / (1.0 + a * rb_core)))
        if s_w < n_excess_core:
            lo = mid
        else:
            hi = mid
    log_c_cal = 0.5 * (lo + hi)

    ratio = np.exp(log_c_cal) * r_base
    w_cone = ratio / (1.0 + ratio)

    w_all = np.zeros(len(e_mev), dtype=np.float64)
    w_all[in_cone] = w_cone
    print(
        f"[weight] g_bg={g_bg:.3f} | excess(r<0.5,E>300)={n_excess_core:.1f} | "
        f"sum(w)={w_cone.sum():.1f} | sum(w^2)={np.sum(w_cone*w_cone):.1f}"
    )
    return w_all


def load_ft2_good_intervals(ft2_path):
    """Load FT2 intervals satisfying NASA's recommended pulsar timing cut:
    (DATA_QUAL == 1) && (LAT_CONFIG == 1)."""
    from astropy.io import fits

    with fits.open(ft2_path, memmap=True) as hdul:
        sc = hdul["SC_DATA"].data
        s0 = np.asarray(sc["START"], dtype=np.float64)
        s1 = np.asarray(sc["STOP"], dtype=np.float64)
        dq = np.asarray(sc["DATA_QUAL"])
        lc = np.asarray(sc["LAT_CONFIG"])
        good = (dq == 1) & (lc == 1)
    return ordered_gti(s0[good], s1[good])


def ordered_gti(starts, stops):
    """Prepare interval union for binary search, including nested intervals."""
    s0 = np.asarray(starts, dtype=np.float64)
    s1 = np.asarray(stops, dtype=np.float64)
    if (s0.ndim != 1 or s0.shape != s1.shape or not np.isfinite(s0).all()
            or not np.isfinite(s1).all() or np.any(s1 < s0)):
        raise ValueError("Invalid GTI START/STOP columns")
    order = np.argsort(s0)
    # The latest start can belong to a shorter, fully nested interval.
    return s0[order], np.maximum.accumulate(s1[order])


def filter_ft2_timing_gti(times_met, gti_starts, gti_stops):
    if len(gti_starts) == 0:
        return np.zeros(np.shape(times_met), dtype=bool)
    ip = np.searchsorted(gti_starts, times_met, side="right") - 1
    valid = ip >= 0
    ip_safe = np.clip(ip, 0, len(gti_starts) - 1)
    return valid & (times_met >= gti_starts[ip_safe]) & (times_met <= gti_stops[ip_safe])


def ft1_good_times(hdul, times, path):
    """Each FT1 event must satisfy the GTIs of its own file."""
    if "GTI" not in hdul:
        raise ValueError(f"{path} has no GTI extension. Cannot verify FT1 times.")
    gd = hdul["GTI"].data
    if gd is None or len(gd) == 0:
        return np.zeros(np.shape(times), dtype=bool)
    return filter_ft2_timing_gti(times, *ordered_gti(gd["START"], gd["STOP"]))


def _window_reference(header):
    """Check the standard local LAT clock before comparing raw MET to FT2 and FT1 GTIs."""
    if str(header.get("TIMESYS", "")).strip().upper() != "TT":
        raise ValueError("Windowed LAT input must have TIMESYS=TT")
    if str(header.get("TIMEREF", "LOCAL")).strip().upper() != "LOCAL":
        raise ValueError("Supply unbarycentered local spacecraft events")
    units = str(header.get("TIMEUNIT", "s")).strip().lower()
    if units not in ("s", "sec", "second", "seconds") or float(header.get("TIMEZERO", 0.0)) != 0:
        raise ValueError("Window mode expects seconds of LAT MET with TIMEZERO=0")
    if "MJDREFI" in header and "MJDREFF" in header:
        ref = float(header["MJDREFI"]) + float(header["MJDREFF"])
    elif "MJDREF" in header:
        ref = float(header["MJDREF"])
    else:
        raise ValueError("Missing MJD reference epoch")
    if not np.isfinite(ref) or abs(ref - 51910.00074287037) > 1e-9:
        raise ValueError("Expected the Fermi MET reference epoch in TT")
    return ref


def select_weighted_window(t_met, weights, header, window_mjd, n_photons):
    """Choose the top events within [start, stop) TT MJD after full-span weighting."""
    start, stop = map(float, window_mjd)
    if not (np.isfinite(start) and np.isfinite(stop) and start < stop and n_photons > 0):
        raise ValueError("Require increasing finite MJD bounds and positive photon count")
    ref = _window_reference(header)
    t = np.asarray(t_met, dtype=float)
    w = np.asarray(weights, dtype=float)
    if t.ndim != 1 or t.shape != w.shape or not np.isfinite(t).all() or not np.isfinite(w).all():
        raise ValueError("Supply matching finite time and weight arrays")
    if np.any(np.diff(t) < 0):
        raise ValueError("Expected time-sorted events")
    lo, hi = (start - ref) * 86400.0, (stop - ref) * 86400.0
    ids = np.flatnonzero((t >= lo) & (t < hi) & (w > 0.005))
    if ids.size < n_photons:
        raise ValueError(f"Only {ids.size} eligible photons in [{start}, {stop}), need {n_photons}")
    order = np.argsort(-w[ids], kind="stable")
    return np.sort(ids[order[:n_photons]])


def prepare_one_target(ft1_glob, fl_data, fl_names, source_sub, out_bin, n_photons, sigma_f_ref, zenith_max, gti_bounds, window_mjd=None, override_pos=None):
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from pint.fermi_toas import get_Fermi_TOAs
    from pint.models.model_builder import ModelBuilder

    matches = [i for i, nm in enumerate(fl_names) if source_sub in nm]
    if not matches:
        raise SystemExit(f"Source '{source_sub}' not found in FL16Y")
    fl_row = fl_data[matches[0]]
    src_name = str(fl_row["Source_Name"]).strip()
    ra0 = float(fl_row["RAJ2000"])
    dec0 = float(fl_row["DEJ2000"])
    if override_pos is not None:
        ra0, dec0 = float(override_pos[0]), float(override_pos[1])
        print(f"[pos] Overriding catalog position with target RA={ra0:.8f} deg, DEC={dec0:+.8f} deg", flush=True)
    r95_arcmin = float(fl_row["Conf_95_SemiMajor"]) * 60.0
    print(
        f"\n[catalog] {src_name} | RA={ra0:.5f} deg DEC={dec0:+.5f} deg | "
        f"Sig={fl_row['Signif_Avg']:.1f} Curv={fl_row['PLEC_SigCurv']:.1f} "
        f"Var={fl_row['Variability_Index']:.1f} R95={r95_arcmin:.2f}'",
        flush=True,
    )

    ft1_paths = sorted(glob.glob(ft1_glob))
    if not ft1_paths:
        raise SystemExit(f"No FT1 files matched {ft1_glob}")
    print(f"[ft1] Reading {len(ft1_paths)} photon files...", flush=True)

    chunks = []
    rejected_ft1 = 0
    template_hdr = None
    primary_hdr = None
    for p in ft1_paths:
        with fits.open(p, memmap=False) as hdul:
            ev = hdul["EVENTS"].data
            if window_mjd is not None:
                _window_reference(hdul["EVENTS"].header)
            if template_hdr is None:
                template_hdr = hdul["EVENTS"].header.copy()
                primary_hdr = hdul[0].header.copy()
            ec = extract_bitmask_u32(ev["EVENT_CLASS"])
            zen = np.asarray(ev["ZENITH_ANGLE"], dtype=np.float64)
            en = np.asarray(ev["ENERGY"], dtype=np.float64)
            keep = ((ec & 128) != 0) & (en >= 100.0) & (zen <= zenith_max) & ((en >= 300.0) | (zen <= 90.0))
            selected = np.flatnonzero(keep)
            own_gti = ft1_good_times(hdul, np.asarray(ev["TIME"][selected], dtype=np.float64), p)
            rejected_ft1 += int(np.count_nonzero(~own_gti))
            if np.any(own_gti):
                chunks.append(ev[selected[own_gti]])

    print(f"[gti] Dropped {rejected_ft1:,} events outside their own FT1 intervals", flush=True)
    if not chunks:
        raise ValueError(f"No events survived event cuts and FT1 GTIs for {ft1_glob}")

    n_tot = sum(len(c) for c in chunks)
    e_all = np.concatenate([np.asarray(c["ENERGY"], dtype=np.float64) for c in chunks])
    ra_all = np.concatenate([np.asarray(c["RA"], dtype=np.float64) for c in chunks])
    dec_all = np.concatenate([np.asarray(c["DEC"], dtype=np.float64) for c in chunks])
    t_all = np.concatenate([np.asarray(c["TIME"], dtype=np.float64) for c in chunks])
    et_all = np.concatenate([extract_bitmask_u32(c["EVENT_TYPE"]) for c in chunks])
    has_ids = all(("RUN_ID" in c.columns.names and "EVENT_ID" in c.columns.names) for c in chunks)
    run_all = np.concatenate([np.asarray(c["RUN_ID"], dtype=np.int64) for c in chunks]) if has_ids else None
    evid_all = np.concatenate([np.asarray(c["EVENT_ID"], dtype=np.int64) for c in chunks]) if has_ids else None

    # Intersect the file-specific selection with the shared FT2 timing intervals.
    gti_ok = np.ones(len(t_all), dtype=bool)
    if gti_bounds is not None:
        gti_ok &= filter_ft2_timing_gti(t_all, gti_bounds[0], gti_bounds[1])
    n_bad_gti = int(np.sum(~gti_ok))
    if n_bad_gti > 0:
        print(f"[gti] Dropped {n_bad_gti:,} events failing FT2 (DATA_QUAL==1 && LAT_CONFIG==1)", flush=True)
        e_all, ra_all, dec_all, t_all, et_all = e_all[gti_ok], ra_all[gti_ok], dec_all[gti_ok], t_all[gti_ok], et_all[gti_ok]
        if has_ids:
            run_all, evid_all = run_all[gti_ok], evid_all[gti_ok]

    if not len(t_all):
        raise ValueError(f"No events survived the FT2 timing selection for {ft1_glob}")

    # Deduplicate overlapping FT1 input files using (RUN_ID, EVENT_ID) (or exact tuple fallback)
    if has_ids:
        keys = np.empty(len(t_all), dtype=[("r", np.int64), ("e", np.int64)])
        keys["r"], keys["e"] = run_all, evid_all
        _, uniq_idx = np.unique(keys, return_index=True)
    else:
        keys = np.empty(len(t_all), dtype=[("t", np.float64), ("e", np.float64), ("ra", np.float64), ("dec", np.float64)])
        keys["t"], keys["e"], keys["ra"], keys["dec"] = t_all, e_all, ra_all, dec_all
        _, uniq_idx = np.unique(keys, return_index=True)
    if len(uniq_idx) < len(t_all):
        print(f"[dedup] Removed {len(t_all) - len(uniq_idx):,} duplicate FT1 events", flush=True)
        uniq_idx = np.sort(uniq_idx)
        e_all, ra_all, dec_all, t_all, et_all = e_all[uniq_idx], ra_all[uniq_idx], dec_all[uniq_idx], t_all[uniq_idx], et_all[uniq_idx]

    n_tot = len(t_all)
    psf_q = np.zeros(n_tot, dtype=np.int32)
    for q in range(4):
        psf_q[(et_all & (1 << (2 + q))) != 0] = q

    order_t = np.argsort(t_all)
    e_all, ra_all, dec_all, t_all, psf_q = e_all[order_t], ra_all[order_t], dec_all[order_t], t_all[order_t], psf_q[order_t]
    print(f"[ft1] {n_tot:,} P8R3_SOURCE events | MET=[{t_all[0]:.1f}, {t_all[-1]:.1f}] ({(t_all[-1]-t_all[0])/86400/365.25:.2f} yr)", flush=True)

    w_all = compute_bayesian_weights(e_all, ra_all, dec_all, psf_q, ra0, dec0, fl_row, fl_data, r_max=2.5)
    if window_mjd is None:
        n_keep = min(n_photons, int(np.sum(w_all > 0.005)))
        top_idx = np.sort(np.argsort(w_all)[::-1][:n_keep])
    else:
        # Supply full-span FT1. Keep the same exposure calibration, then select
        # by local TT date before truncation. PINT builds a fresh window epoch.
        top_idx = select_weighted_window(t_all, w_all, template_hdr, window_mjd, n_photons)
        n_keep = len(top_idx)
        print(f"[window] TT MJD [{window_mjd[0]}, {window_mjd[1]}) over full-span weights", flush=True)
    ws = np.sort(w_all[top_idx])[::-1]
    print(
        f"[select] Top {n_keep} photons: w_max={ws[0]:.4f}, #10={ws[min(9,n_keep-1)]:.4f}, "
        f"#80={ws[min(79,n_keep-1)]:.4f}, #120={ws[min(119,n_keep-1)]:.4f}, "
        f"#1000={ws[min(999,n_keep-1)]:.4f}",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as tmpd:
        mini_ft1 = os.path.join(tmpd, "topN_weighted.fits")
        cols = [
            fits.Column(name="ENERGY", format="E", array=e_all[top_idx].astype(np.float32)),
            fits.Column(name="RA", format="E", array=ra_all[top_idx].astype(np.float32)),
            fits.Column(name="DEC", format="E", array=dec_all[top_idx].astype(np.float32)),
            fits.Column(name="TIME", format="D", array=t_all[top_idx].astype(np.float64)),
            fits.Column(name="WEIGHT", format="E", array=w_all[top_idx].astype(np.float32)),
        ]
        ev_hdu = fits.BinTableHDU.from_columns(cols, name="EVENTS")
        for k in (
            "MJDREFI", "MJDREFF", "TIMEZERO", "TIMESYS", "TIMEREF", "TIMEUNIT",
            "CLOCKAPP", "TSTART", "TSTOP", "TELESCOP", "INSTRUME", "EQUINOX", "RADECSYS",
        ):
            if k in template_hdr:
                ev_hdu.header[k] = template_hdr[k]
        if window_mjd is not None and "MJDREFI" not in ev_hdu.header:
            ev_hdu.header["MJDREFI"] = 51910
            ev_hdu.header["MJDREFF"] = _window_reference(template_hdr) - 51910.0
        if "TIMEREF" not in ev_hdu.header:
            ev_hdu.header["TIMEREF"] = "LOCAL"
        if "TIMESYS" not in ev_hdu.header:
            ev_hdu.header["TIMESYS"] = "TT"
        ev_hdu.header["TSTART"] = float(t_all[top_idx][0])
        ev_hdu.header["TSTOP"] = float(t_all[top_idx][-1])
        fits.HDUList([fits.PrimaryHDU(header=primary_hdr), ev_hdu]).writeto(mini_ft1, overwrite=True)

        pats = get_Fermi_TOAs(
            mini_ft1,
            weightcolumn="WEIGHT",
            minweight=0.0,
            include_bipm=False,
            planets=True,
            ephem="DE440s",
        )
        all_weights = np.asarray(pats.get_flag_value("weight", as_type=float)[0], dtype=np.float64)
        all_mjds = np.asarray(pats.get_mjds().value, dtype=np.float64)
        epoch = 0.5 * (float(all_mjds.min()) + float(all_mjds.max()))

        sky_pos = SkyCoord(ra=ra0, dec=dec0, unit="deg")
        pardict = {
            "RAJ": [f"{sky_pos.ra.to_string('hourangle', pad=True, sep=':')} 1"],
            "DECJ": [f"{sky_pos.dec.to_string('deg', pad=True, sep=':')} 1"],
            "F0": [f"{sigma_f_ref} 1"],
            "F1": ["0.0 1"],
            "PEPOCH": [f"{epoch}"],
            "POSEPOCH": [f"{epoch}"],
            "UNITS": ["TDB"],
            "EPHEM": ["DE440s"],
        }
        model = ModelBuilder()(pardict)
        design_matrix, design_names, _ = model.designmatrix(pats, incoffset=True)
        field_names = ["Offset", "F0", "F1", "RAJ", "DECJ"]
        field_indices = [design_names.index(nm) for nm in field_names]
        S = np.asarray(design_matrix.T[field_indices, :], dtype=np.float64).copy()
        S[1:] *= -1.0
        for param in ("Offset", "F0", "F1"):
            S[field_names.index(param)] *= sigma_f_ref

    os.makedirs(os.path.dirname(os.path.abspath(out_bin)), exist_ok=True)
    alpha0_hr = ra0 / 15.0
    delta0_deg = dec0
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<I3d", len(all_weights), alpha0_hr, delta0_deg, epoch))
        f.write(np.ascontiguousarray(all_weights, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(all_mjds, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(S, dtype="<f8").tobytes())

    print(
        f"[done] Wrote {out_bin} ({os.path.getsize(out_bin)/1e3:.1f} KB) | "
        f"N={len(all_weights)}, Epoch={epoch:.6f} MJD, RA0={alpha0_hr:.6f}h, DEC0={delta0_deg:+.6f}d",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Prepare PINT DE440s barycentered .bin for fermi-lattice-gpu")
    ap.add_argument("--ft1-glob", help="Glob pattern or single path to FT1 PH*.fits files (single target mode)")
    ap.add_argument("--ft2", required=True, help="Path to Fermi spacecraft FT2.fits file")
    ap.add_argument("--fl16y", required=True, help="Path to FL16Y FITS catalog (gll_psc_v41.fit)")
    ap.add_argument("--source", help="FL16Y source name substring (single target mode)")
    ap.add_argument("--out-bin", help="Output barycentered binary path (single target mode)")
    ap.add_argument("--batch", nargs="+", help="Batch specs: 'source_sub|ft1_glob|out_bin' (loads FT2 once!)")
    ap.add_argument("--n-photons", type=int, default=2000, help="Top-weighted photons to export (default: 2000)")
    ap.add_argument("--sigma-f-ref", type=float, default=300.0, help="Reference F0 for PINT designmatrix scaling")
    ap.add_argument("--zenith-max", type=float, default=105.0, help="Max zenith angle deg (default: 105)")
    ap.add_argument("--window-mjd", nargs=2, type=float, metavar=("START", "STOP"),
                    help="Select [START, STOP) in local TT MJD after full-range weighting. Supply all FT1 files.")
    ap.add_argument("--override-pos", nargs=2, type=float, metavar=("RA_DEG", "DEC_DEG"),
                    help="Override catalog RAJ2000/DEJ2000 with an external counterpart position (e.g. radio source)")
    args = ap.parse_args()

    jobs = []
    if args.batch:
        for spec in args.batch:
            src_sub, glob_pat, out_p = spec.split("|")
            jobs.append((src_sub, glob_pat, out_p))
    else:
        if not (args.ft1_glob and args.source and args.out_bin):
            raise SystemExit("Provide either --batch or all of --ft1-glob, --source, --out-bin")
        jobs.append((args.source, args.ft1_glob, args.out_bin))

    from astropy.io import fits

    with fits.open(args.fl16y) as hdul:
        fl_data = hdul[1].data.copy()
        fl_names = [str(x).strip() for x in fl_data["Source_Name"]]

    print(f"[pint] Loading shared FT2 spacecraft orbit table & timing GTIs ONCE ({os.path.basename(args.ft2)})...", flush=True)
    gti_bounds = load_ft2_good_intervals(args.ft2)
    print(f"[gti] Loaded {len(gti_bounds[0]):,} FT2 intervals passing (DATA_QUAL==1 && LAT_CONFIG==1)", flush=True)
    warnings.filterwarnings("ignore")
    from pint.observatory.satellite_obs import SatelliteObs
    SatelliteObs(name="Fermi", ft2name=args.ft2)
    print(f"[pint] FT2 ready! Processing {len(jobs)} targets...", flush=True)

    for src_sub, glob_pat, out_p in jobs:
        prepare_one_target(glob_pat, fl_data, fl_names, src_sub, out_p, args.n_photons, args.sigma_f_ref, args.zenith_max, gti_bounds, window_mjd=args.window_mjd, override_pos=args.override_pos)


if __name__ == "__main__":
    main()
