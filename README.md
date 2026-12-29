## Warning: work in progress, very earlyyyyy

# fermi-lattice-gpu

Pure-CUDA Tensor-Core implementation of lattice-based blind gamma-ray pulsar search in *Fermi*-LAT photon arrival times, porting Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen (*Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)).

## How It Works

- **`__float128` QR & LLL/BKZ-24 Basis Prep (`src/lattice_prep.cpp`):** Builds the `(n + 5) × 5` spin-down/astrometry design block (`n = 80` photons), extracts the exact lattice generator via `__float128` Householder QR, and runs 2-stage LLL (`δ = 0.75 → 0.99`) + `BKZ-24` overlapped with GPU execution.
- **Dual-Tensor-Core `BGJ1` + Fused `3-Sieve` (`src/gpu_sieve.cuh`):** Progressive GPU pump-up from `l = 42 → 1` (`dim = 79`) + Babai lift `1 → 0` using FP16 `cublasGemmEx` bucketing and in-SMEM `WMMA` (`16×16×16`) 2- and 3-reductions (`FP64_OPS = 0` in SASS).
- **72-Bit Pure-FP32 (`f72`) Weighted `H`-Statistic (`src/gpu_htest.cuh`, `src/df64.cuh`):** Recovers `[phi0, F0, F1, F0·dRA, F0·dDEC]` in 3-limb FP32 straight from `__float128` `UF` and evaluates the held-out 5-harmonic weighted `H`-test on top-1,000 photons (`FP64_OPS = 0`, `≤ 1.46 × 10⁻⁶` relative parity vs exact CPU folding up to `9.8 kHz`).

## Timing Benchmarks & Validation

Validated against the *PRL* Supplemental Material search dataset for `PSR J1622-7204` (`4FGL J1622.2-7202`, `seed = 3434`, `n = 80` of top `120` photons):

| Setup | Time / 80-ph Trial | Full 300-Trial Target | `PSR J1622-7204` Recovery (`F0`, `H₅`) |
|---|---:|---:|---|
| *PRL* CPU `G6K` (1 core, `DB = 318k`) | `90 – 300 s` | `7.5 – 25 CPU hr` | `260.89620807070 Hz`, `H = 231.39` |
| **RTX 2070** (`sm_75`, `DB = 65k`) | **`~1.15 – 1.23 s`** | **`~6.0 min`** | `260.89620807069 Hz`, `H = 231.63` |
| **RTX 5090** (`sm_120`, `DB = 65k`) | **`287 ms` sieve (`290 ms` wall)** | **`86.9 s`** (`60` targets in `22.6 min` on `4× 5090`) | `FP64_OPS = 0`, `memcheck = 0` |

## Blind Survey Summary (`134` Unassociated `FL16Y` Targets)

Using 18.4 years of Pass 8 (`P8R3_SOURCE_V3`) *Fermi*-LAT data (GTI-clean `FT1 ∩ FT2`, PINT DE440s barycentering, held-out `H₅ >= 75` lock criterion):

| Campaign | Targets | Jobs / Trials | Hardware | Result |
|---|---:|---:|---|---|
| **Prime 51** (High-Lat) | `51` | `51` / `14,874` | `1× L4` (`3.76 hr`) | **2 blind recoveries:** `PSR J0534+5945` (`H = 456.82`, 18.4-yr gamma-ray detection & `K=2` ephemeris [`results/J0534_K2_gamma.par`](results/J0534_K2_gamma.par) matching FAST ATel #17382/#17383) and `PSR J1622-7204` (control) |
| **Tier 2** (Mid/High-Lat) | `61` | `61` / `18,300` | `4× RTX 5090` (`22.6 min`) | `0` additional threshold crossings (`max H = 50.25`) |
| **Tier 3A + 3B** (Plane + Mid) | `22` | `30` / `9,000` | `4× RTX 5090` (`14.1 min`) | `0` crossings (`max H = 45.99`, `max |ΔH| = 0.000033`) |
| **Short-Window W2/W4 & `ILT J0039`** | *(subset)* | `34` / `10,200` | `4× RTX 5090` | `0` crossings across `3.68-yr` windows & radio-centered `ILT J003904.45+625711.4` (`max H = 45.65`) |
| **Cumulative Total** | **`134`** | **`176` / `52,374`** | — | **`2` known pulsar recoveries · `0` false lock-ons** |

Detailed survey logs, synthetic injection-and-recovery sensitivity benchmarks, `PSR J0534+5945` timing verification, short-window calibrations, and v1–v3 double-peak spin-identification benchmarks are archived in [**`SCRATCHPAD.md`**](SCRATCHPAD.md) (with the standalone 8-page spin-ID methods writeup in [`paper/fermi-spin-methods.pdf`](paper/fermi-spin-methods.pdf)).

## Build, Verify & Run

```bash
# 1. Clean build (0 warnings), SASS FP64_OPS = 0 audit, compute-sanitizer memcheck,
#    deterministic PSR J0534+5945 GPU recovery, GTI/window/quadratic unit tests, and K=2 PAR refold
bash verify_repro.sh

# 2. Run a 300-trial blind held-out search on a prepared barycentered photon binary
./fermi-lattice-gpu \
  --input results/J0533+5945_bary.bin \
  --trials 300 --seed 1000 --db-size 65536 --heldout \
  --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06 --h-thresh 75 \
  --out-json out.json

# 3. Prepare a new Fermi-LAT target from FT1/FT2 FITS files (with optional --window-mjd or --override-pos)
python3 scripts/prep_fermi_target.py --help

# 4. Verify PSR J0534+5945 timing fit & refold primary K=2 .par
python3 scripts/verify_j0533_pulsar.py --out-par results/J0534_K2_gamma.par
python3 scripts/check_j0534_par.py --par results/J0534_K2_gamma.par
```

*(For RTX 5090 / Blackwell, build with `make ARCH=sm_120`; default `Makefile` targets `sm_75`.)*

## License

MIT — see [LICENSE](LICENSE).
