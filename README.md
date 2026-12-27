## Warning: work in progress, very earlyyyyy

# fermi-lattice-gpu

Pure-CUDA Tensor-Core implementation of lattice-based blind gamma-ray pulsar search in Fermi-LAT photon arrival times (following Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen, *Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)).

## Method

- **Exact `__float128` QR & 2-Stage LLL/BKZ Basis Preparation (`src/lattice_prep.cpp`):** Builds the `(n + 5) x 5` spin-down/astrometry design block `W = [S, eta]` for an `n = 80` photon subset, extracts the exact Cholesky lattice generator `L` and parameter map `fit_matrix` via `__float128` Householder QR without squaring the condition number, then applies 2-stage LLL (`delta = 0.75 -> 0.99`) and Schnorr-Euchner `BKZ-24` tracking exact unimodular `U` (`k = x * U`) and `UF = U * fit_matrix` (`p = x * UF`).
- **Dual-Tensor-Core `BGJ1` + Fused `3-Sieve` Pump-Up (`src/gpu_sieve.cuh`):** Runs progressively on GPU from projected sublattice `l = 42` down to `l = 1` (`dim = 79`), automatically eliminating ~`10x` duplicate `k + c * 1` shifts caused by the constant-phase vector (`||b_0|| = 0.10`), followed by a single Babai lift `l = 1 -> 0`. Uses `cublasGemmEx` (`CUDA_R_16F x CUDA_R_16F -> CUDA_R_16F`, `FP32` accumulation) with vectorized `half2` spherical-cap bucketing, an in-SMEM Turing `WMMA` (`16x16x16`) Tensor-Core kernel evaluating both 2-reductions (`u_a - u_b`) and center-anchored 3-reductions (`u_a + u_b - c`) at 2x occupancy (zero SMEM bank conflicts, stride `88`), incremental `yunit` normalization, race-free staged hash deduplication, and background-overlapped CPU basis prep (`FP64_OPS = 0` in SASS).
- **Pure-CUDA `df64` Weighted `H`-Statistic (`src/gpu_htest.cuh`, `src/df64.cuh`):** Filters monotonic rotation-count vectors (`k = x * U`), recovers `[phi0, F0, F1, F0*dRA, F0*dDEC]` in `FP32 Hi-Lo` (`df64`, ~48-bit mantissa), and evaluates the 5-harmonic weighted `H`-statistic across the top `1,000` photons (`~5.5 ms` for `65k` candidates, `FP64_OPS = 0` in SASS).

## Validation (`PSR J1622-7204`, *PRL* Nov 2026)

Reproduced on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8) using the Supplemental Material photon dataset for `4FGL J1622.2-7202` (`seed = 3434`, `n = 80` of top `120` photons, `M = 65,536` DB):

| Metric | *PRL* 137, 211201 (`G6K` CPU, 1 core) | `fermi-lattice-gpu` (RTX 2070) |
|---|---:|---:|
| Spin frequency `F0` | `260.8962080706956 Hz` | `260.8962080706892 Hz` |
| Spin-down `F1` | `-1.586641e-15 Hz/s` | `-1.586641e-15 Hz/s` |
| Position (`RA`, `DEC`) | `16.3712656120h`, `-72.0736895020 deg` | `16.3712656120h`, `-72.0736895018 deg` |
| 5-harmonic `H`-statistic | `231.39` | `231.63` |
| Sieve database size | `318,199` (`l = 0`) | `65,536` (`l = 1 -> 0`) |
| Sustained time per 80-photon trial | `90 - 300 s` | `~1.15 - 1.23 s` (`1.22 s` GPU sieve, `5.7 ms` GPU `H`-test, `0.55 s` prep overlapped) |
| Full 300-trial search (`95%` odds @ `p=1%`) | `7.5 - 25 CPU hr` | `~5.8 - 6.2 min` |

## Build & Run

```bash
# Clean build, FP64_OPS = 0 SASS audit, and compute-sanitizer memcheck
bash verify_repro.sh

# Single-trial verification on a prepared barycentered photon binary
./fermi-lattice-gpu --input data/J1622-7204_bary.bin --subset-file data/seed3434_subset.txt --db-size 65536 --verbose

# Blind multi-trial search (300 random 80-of-120 subsets -> ~95% detection probability at p=1%/trial)
./fermi-lattice-gpu --input data/source_bary.bin --trials 300 --seed 1000 --db-size 65536 --h-thresh 150
```

## License

MIT — see [LICENSE](LICENSE).
