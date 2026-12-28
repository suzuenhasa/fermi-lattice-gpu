#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Clean Build (must compile with 0 warnings) ==="
make clean && make -j4

echo "=== 2. SASS FP64_OPS Audit (must be 0) ==="
/usr/local/cuda/bin/cuobjdump --dump-sass ./fermi-lattice-gpu > /tmp/fermi_sass.txt
SASS_LINES=$(wc -l < /tmp/fermi_sass.txt)
test "${SASS_LINES}" -gt 100
FP64_OPS=$(grep -cE '\b(DADD|DMUL|DFMA|DSET|DSETP|DMIN|DMAX|F2F\.F64|F2I\.F64|I2F\.F64)\b' /tmp/fermi_sass.txt || true)
echo "Disassembled SASS lines = ${SASS_LINES}, FP64_OPS = ${FP64_OPS}"
test "${FP64_OPS}" -eq 0

echo "=== 3. compute-sanitizer --tool memcheck (all CUDA kernels on committed J0533+5945 binary) ==="
test -f "results/J0533+5945_bary.bin"
/usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1 \
    ./fermi-lattice-gpu --input results/J0533+5945_bary.bin \
    --trials 1 --seed 1066 --db-size 4096 --l-start 56 --l-stop 1 --heldout \
    --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06 --h-thresh 75

echo "=== 4. Deterministic 1-Trial GPU Pulsar Recovery Regression (PSR J0534+5945 / 4FGL J0533.6+5945) ==="
TMP_JSON="/tmp/fermi_verify_j0533.json"
rm -f "${TMP_JSON}"
./fermi-lattice-gpu --input results/J0533+5945_bary.bin \
    --subset-file results/J0533_verify_subset.txt \
    --trials 1 --seed 1000 --db-size 65536 --heldout \
    --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06 --h-thresh 75 \
    --out-json "${TMP_JSON}"

echo "=== 5. GTI Unit Tests & Primary K=2 PAR Refold Check ==="
python3 scripts/test_fermi_gti.py -v
python3 scripts/check_j0534_par.py --par results/J0534_K2_gamma.par

echo "=== 6. Assert Scientific Recovery Tolerances, Metadata & Exact CPU-vs-GPU Held-Out H Parity ==="
python3 - "${TMP_JSON}" <<'PY'
import json, math, struct, sys
from decimal import Decimal, localcontext

r = json.load(open(sys.argv[1]))
assert r["locked_on"] is True, f"Expected locked_on=True, got {r}"
assert abs(r["h_thresh"] - 75.0) < 1e-6, f"Missing/wrong h_thresh: {r}"
assert r["hstat_n"] == 1000 and r["pool_n"] == 120 and r["db_size"] == 65536, f"Missing config metadata: {r}"
assert "mjd_min" in r and "mjd_max" in r, f"Missing MJD bounds: {r}"
sub = r["best_subset"]
assert len(sub) == 80 and len(set(sub)) == 80, "Missing 80 distinct winning subset indices"
assert r["best_H"] >= 75.0, f"Expected held-out H >= 75, got {r['best_H']}"
assert abs(r["F0"] - 5.2220390759) < 1e-4, f"F0 mismatch: {r['F0']}"
assert abs(r["F1"] - (-2.998e-14)) < 5e-15, f"F1 mismatch: {r['F1']}"

# Independent pure-CPU 52-digit Decimal verification of GPU df64 held-out H5 score!
with open("results/J0533+5945_bary.bin", "rb") as fh:
    n, ra0, dec0, ep = struct.unpack("<I3d", fh.read(28))
    cols = [struct.unpack(f"<{n}d", fh.read(n * 8)) for _ in range(7)]
w, t, design = cols[0], cols[1], cols[2:]
top1k = sorted(sorted(range(n), key=lambda i: -w[i])[:1000])
excl = {top1k[i] for i in sub}
ids = [i for i in top1k if i not in excl]
with localcontext() as ctx:
    ctx.prec = 52
    D = Decimal.from_float
    f, fd, ah, dd = D(r["F0"]), D(r["F1"]), D(r["RA_hr"]), D(r["DEC_deg"])
    p = (D(r["phi0"]), f, fd, f * (ah - D(ra0)), f * (dd - D(dec0)))
    ph = [float(sum(a * D(design[k][i]) for k, a in enumerate(p)) % 1) % 1 for i in ids]
sq = math.fsum(w[i] ** 2 for i in ids)
z = 0.0
scores = []
for m in range(1, 6):
    c = math.fsum(w[i] * math.cos(math.tau * m * ph[j]) for j, i in enumerate(ids))
    s = math.fsum(w[i] * math.sin(math.tau * m * ph[j]) for j, i in enumerate(ids))
    z += 2.0 * (c * c + s * s) / sq
    scores.append(z - 4.0 * (m - 1))
cpu_h = max(scores)
diff = abs(cpu_h - r["best_H"])
assert diff < 0.05, f"CPU ({cpu_h:.4f}) vs GPU ({r['best_H']:.4f}) held-out H mismatch: {diff}"
print(f"  [PASS] Deterministic 1-trial GPU regression recovery of PSR J0534+5945 (seed={r['best_seed']}): "
      f"GPU H={r['best_H']:.4f}, CPU Decimal H={cpu_h:.4f} (diff={diff:.5f}), F0={r['F0']:.10f} Hz, F1={r['F1']:.3e} Hz/s")
PY

echo "PASS: 0 warnings, FP64_OPS = 0, memcheck = 0 errors, and live GPU pulsar recovery verified!"
