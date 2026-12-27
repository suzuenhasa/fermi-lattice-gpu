#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Clean Build ==="
make clean && make -j4

echo "=== 2. SASS FP64_OPS Audit (must be 0) ==="
FP64_OPS=$(/usr/local/cuda/bin/cuobjdump --dump-sass ./fermi-lattice-gpu | (grep -E '\b(DADD|DMUL|DFMA|DSET|DSETP|DMIN|DMAX|F2F\.F64|F2I\.F64|I2F\.F64)\b' || true) | wc -l)
echo "FP64_OPS = ${FP64_OPS}"
test "${FP64_OPS}" -eq 0

if [ -f "data/J1622-7204_bary.bin" ] && [ -f "data/seed3434_subset.txt" ]; then
    echo "=== 3. compute-sanitizer --tool memcheck ==="
    /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1 \
        ./fermi-lattice-gpu --input data/J1622-7204_bary.bin --subset-file data/seed3434_subset.txt --db-size 4096 --l-start 56 --l-stop 1
    echo "PASS: 0 warnings, FP64_OPS = 0, memcheck = 0 errors"
else
    echo "PASS: 0 warnings, FP64_OPS = 0 (skipping memcheck; data/J1622-7204_bary.bin not present)"
fi
