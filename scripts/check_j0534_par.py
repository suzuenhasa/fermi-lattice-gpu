#!/usr/bin/env python3
"""Check the primary PAR against the K=2 fit and its photon binary (NumPy only).

Run after verify_j0533_pulsar.py. Pass --par FILE to check a standalone export
from the same run as well. This reuses the saved timing design, not raw LAT TOAs.
"""
import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def angle(s):
    a, m, sec = s.lstrip("+-").split(":")
    if not (0 <= int(m) < 60 and 0 <= float(sec) < 60):
        raise ValueError("Invalid sexagesimal coordinate")
    return (-1 if s.startswith("-") else 1) * (int(a) + int(m)/60 + float(sec)/3600)


def check(doc, data, standalone=None):
    k2 = doc["unbinned_poisson_mle"]["von_mises_K2"]
    lines = doc["par_ephemeris"]
    if standalone is not None and standalone.splitlines() != lines:
        raise ValueError("Standalone PAR differs from the JSON export")
    p = dict(s.split(maxsplit=1) for s in lines if s.strip() and not s.startswith("C "))
    f, g = float(p["F0"]), float(p["F1"])
    r, d = angle(p["RAJ"]), angle(p["DECJ"])
    if (f != k2["F0_hz"] or g != k2["F1_hz_s"] or
            abs(15*r - k2["RA_deg"]) > 3e-12 or abs(d - k2["DEC_deg"]) > 3e-13):
        raise ValueError("Primary PAR spin or position differs from the K=2 fit")
    if doc.get("primary_ephemeris") != "unbinned_poisson_mle.von_mises_K2":
        raise ValueError("Incorrect primary ephemeris selector")
    if hashlib.sha256(data).hexdigest() != doc["binary_sha256"]:
        raise ValueError("Wrong photon binary")
    n, ra0, dec0, epoch = struct.unpack_from("<I3d", data)
    w, mjd, _, *design = np.frombuffer(data, "<f8", offset=28).reshape(7, n)
    if not (float(p["PEPOCH"]) == float(p["POSEPOCH"]) == epoch == k2["epoch_mjd"]
            and p["UNITS"] == "TDB" and p["EPHEM"].lower() == "de440s"
            and float(p["START"]) == mjd.min() and float(p["FINISH"]) == mjd.max()):
        raise ValueError("PAR epoch, timescale, ephemeris or data span mismatch")

    # Reconstruct phases from exported absolute spin and position, independently
    # of the fit's H-test reference and scaled parameter offsets.
    with localcontext() as ctx:
        ctx.prec = 52
        D = Decimal.from_float
        c = (D(f), D(g), D(f)*(D(r)-D(ra0)), D(f)*(D(d)-D(dec0)))
        phases = np.array([float(sum(a*D(float(x)) for a, x in zip(c, row)) % 1)
                           for row in zip(*design)])
    t = k2["template"]
    density = np.full_like(phases, t["uniform"])
    for amp, mu, kap in zip(t["amplitudes"], t["mu_cycles"], t["kappa"]):
        density += amp*np.exp(kap*np.cos(2*np.pi*(phases-mu))) / np.i0(kap)
    ll = float(np.log1p(w*(density-1)).sum())
    if not abs(ll - k2["logL"]) < 1e-6:
        raise ValueError(f"PAR refold logL {ll} differs from K=2 logL {k2['logL']}")
    print(f"PASS K=2 primary PAR | n={n} | refold logL={ll:.10f} | delta={ll-k2['logL']:+.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default="results/J0533+5945_timing_fit.json")
    parser.add_argument("--bin", type=Path, default="results/J0533+5945_bary.bin")
    parser.add_argument("--par", type=Path)
    args = parser.parse_args()
    check(json.loads(args.json.read_text(encoding="utf-8")), args.bin.read_bytes(),
          args.par.read_text(encoding="ascii") if args.par else None)
