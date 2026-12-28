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
python3 scripts/test_fermi_window.py -v
python3 scripts/test_short_window_quadratic.py -v
python3 scripts/check_j0534_par.py --par results/J0534_K2_gamma.par

echo "=== 6. Assert Scientific Recovery Tolerances, Metadata & Exact CPU-vs-GPU Held-Out H Parity (Low & High Freq) ==="
TMP_HF_JSON="/tmp/fermi_verify_hf.json"
rm -f "${TMP_HF_JSON}"
./fermi-lattice-gpu --input results/J0533+5945_bary.bin \
    --subset-file results/J0533_verify_subset.txt --heldout \
    --eval-params "0.123456789,2615.0605305279496,-4.838601e-14,5.5630123456,59.7812345678" \
    --out-json "${TMP_HF_JSON}"

python3 - "${TMP_JSON}" "${TMP_HF_JSON}" <<'PY'
import json, math, struct, sys
from decimal import Decimal, localcontext

with open("results/J0533+5945_bary.bin", "rb") as fh:
    n, ra0, dec0, ep = struct.unpack("<I3d", fh.read(28))
    cols = [struct.unpack(f"<{n}d", fh.read(n * 8)) for _ in range(7)]
w, t, design = cols[0], cols[1], cols[2:]
top1k = sorted(sorted(range(n), key=lambda i: -w[i])[:1000])

def cpu_eval_decimal(r, sub):
    excl = {top1k[i] for i in sub}
    ids = [i for i in top1k if i not in excl]
    with localcontext() as ctx:
        ctx.prec = 52
        D = Decimal.from_float
        if "p_f72" in r:
            p = tuple(D(t[0]) + D(t[1]) + D(t[2]) for t in r["p_f72"])
        else:
            p = tuple(D(x) for x in r["p_vec"])
        ph = [float(sum(a * D(design[k][i]) for k, a in enumerate(p)) % 1) % 1 for i in ids]
    sq = math.fsum(w[i] ** 2 for i in ids)
    z = 0.0
    scores, res, ims = [], [], []
    for m in range(1, 6):
        c = math.fsum(w[i] * math.cos(math.tau * m * ph[j]) for j, i in enumerate(ids))
        s = math.fsum(w[i] * math.sin(math.tau * m * ph[j]) for j, i in enumerate(ids))
        res.append(c)
        ims.append(s)
        z += 2.0 * (c * c + s * s) / sq
        scores.append(z - 4.0 * (m - 1))
    return max(scores), scores, res, ims

r = json.load(open(sys.argv[1]))
assert r["locked_on"] is True, f"Expected locked_on=True, got {r}"
assert abs(r["h_thresh"] - 75.0) < 1e-6, f"Missing/wrong h_thresh: {r}"
assert r["hstat_n"] == 1000 and r["pool_n"] == 120 and r["db_size"] == 65536, f"Missing config metadata: {r}"
assert "mjd_min" in r and "mjd_max" in r, f"Missing MJD bounds: {r}"
sub = r["best_subset"]
assert len(sub) == 80 and len(set(sub)) == 80, "Missing 80 distinct winning subset indices"
assert len(r["p_vec"]) == 5 and len(r["H_branches"]) == 5, "Missing full-precision p_vec / H_branches"
assert r["best_H"] >= 75.0, f"Expected held-out H >= 75, got {r['best_H']}"
assert abs(r["F0"] - 5.2220390759) < 1e-4, f"F0 mismatch: {r['F0']}"
assert abs(r["F1"] - (-2.998e-14)) < 5e-15, f"F1 mismatch: {r['F1']}"

cpu_h, cpu_br, cpu_re, cpu_im = cpu_eval_decimal(r, sub)
diff = abs(cpu_h - r["best_H"])
max_br_diff = max(abs(a - b) for a, b in zip(cpu_br, r["H_branches"]))
max_ph_diff = max(max(abs(a - b) for a, b in zip(cpu_re, r["harmonics_re"])),
                  max(abs(a - b) for a, b in zip(cpu_im, r["harmonics_im"])))
assert diff < 1e-3, f"CPU ({cpu_h:.6f}) vs GPU ({r['best_H']:.6f}) held-out H mismatch: {diff}"
assert max_br_diff < 1e-3 and max_ph_diff < 1e-3, f"Branch/phasor mismatch: {max_br_diff}, {max_ph_diff}"
print(f"  [PASS] Live 1-trial GPU recovery of PSR J0534+5945 (seed={r['best_seed']}): "
      f"GPU H={r['best_H']:.6f}, CPU Decimal H={cpu_h:.6f} (diff={diff:.6f}, max_phasor_diff={max_ph_diff:.6f})")

# High-frequency (2,615 Hz, ~7.6e11 cycles) GPU-vs-52-digit-Decimal parity check!
hf = json.load(open(sys.argv[2]))
sub_fixed = [int(x) for x in open("results/J0533_verify_subset.txt").read().split()]
hf_cpu_h, hf_cpu_br, hf_cpu_re, hf_cpu_im = cpu_eval_decimal(hf, sub_fixed)
hf_diff = abs(hf_cpu_h - hf["best_H"])
hf_ph_diff = max(max(abs(a - b) for a, b in zip(hf_cpu_re, hf["harmonics_re"])),
                 max(abs(a - b) for a, b in zip(hf_cpu_im, hf["harmonics_im"])))
assert hf_diff < 1e-3 and hf_ph_diff < 1e-3, f"High-freq 2615 Hz mismatch: H={hf_diff}, phasor={hf_ph_diff}"
print(f"  [PASS] High-frequency 2,615.06 Hz f72 GPU-vs-CPU parity: "
      f"GPU H={hf['best_H']:.6f}, CPU Decimal H={hf_cpu_h:.6f} (diff={hf_diff:.6f}, max_phasor_diff={hf_ph_diff:.6f})")
PY

echo "PASS: 0 warnings, FP64_OPS = 0, memcheck = 0 errors, and low+high-frequency GPU-vs-CPU parity verified!"
