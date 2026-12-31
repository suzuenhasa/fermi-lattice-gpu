## Warning: work in progress, very earlyyyyy

# fermi-lattice-gpu

Pure-CUDA Tensor-Core implementation of lattice-based blind gamma-ray pulsar search in *Fermi*-LAT photon arrival times, porting Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen (*Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)).

## How It Works

- **Three 100% Pure-GPU Search Geometries (`--shape <sphere|ellipsoid|torus>`, `0` CPU threads, `FP64_OPS = 0`):**
  1. **`--shape sphere` (default):** *PRL* `80D` lattice with multi-SM `96-bit` pure-FP32 (`f96`) Householder QR + `2^32`-scaled LLL + 128-thread parallel-subtree `BKZ-24` (`src/gpu_lattice_prep.cuh`) and fused `INT8-IMMA` Tensor-Core `BGJ1` + `3-Sieve` (`src/gpu_sieve.cuh`, `~1.3–1.5 TOPS` sustained).
  2. **`--shape ellipsoid`:** Anisotropic probability-weighted pure-GPU `f96` ellipsoid lattice ($w_i^4$ Efraimidis–Spirakis subset sampling + Neyman–Pearson variance axes + 16-photon outlier slack), collapsing blind `5′–8′` unlocalized MSP sky regions while tolerating `50×` wider spin-down priors.
  3. **`--shape torus`:** Zero-Lattice unit-circle phase-torus (`S¹`) `268M`-point `C2R` `cuFFT` + 18-block `f72` semi-coherent zoom + `84-bit` Ozaki `INT8-IMMA` cone (`src/gpu_torus.cu`, `~500–760 Billion` FP32 FFT ops/s), using all `2,000` weighted photons (`30k–131k` pairs) with built-in **`5D (+F₂)` timing-noise** (`--torus-f2-max`) and **`7D` Spider-Binary MSP** (`--binary-pb`, `--binary-tasc`, `--binary-a1-*`) modes.
- **84-Bit Banded Modulo-1 Ozaki `INT8-IMMA` Tensor-Core `H`-Test (`src/gpu_ozaki_htest.cuh`, default `--htest ozaki`):** Evaluates 5 base-`128` fractional phase diagonals (`84` bits below the binary point) on `16×16×16` `INT8` Tensor Cores (`~14.0 Billion` 84-bit phases/s on RTX 2070 — **`5.1×–6.2×` faster** and **`3.2×` more accurate** than scalar `f72`, `max |H - f128| ≤ 0.000029` up to `7.85 kHz`), with bilinear extensions to `5D (+F₂)` and `7D` circular binary orbits.

## Timing Benchmarks & Validation

Validated against the *PRL* Supplemental Material search dataset for `PSR J1622-7204` (`4FGL J1622.2-7202`, `seed = 3434`, `n = 80` of top `120` photons):

| Setup | Time / Trial or Band | Full Target Budget | Real Pulsar Recovery (`PSR J1622-7204` / `PSR J0534+5945`) |
|---|---:|---:|---|
| *PRL* CPU `G6K` (1 core, `DB = 318k`) | `90 – 300 s` / trial | `7.5 – 25 CPU hr` | `260.89620807070 Hz`, `H = 231.39` (all-1k) |
| **RTX 2070 v1** (`sm_75`, `DB = 65k`, FP16 + 4-thread CPU prep) | `~1.20 s` / trial | `~6.0 min` (`300` tr) | `260.89620807069 Hz`, `H = 231.63` |
| **RTX 2070 v2.2 Pure-GPU Lattice** (`sphere` / `ellipsoid`, `f96` + `INT8-IMMA` + `84b` Ozaki) | **`~545 – 605 ms` / trial** (`11.3 ms` prefilter+Ozaki H) | **`2.7 – 3.0 min`** (`0` CPU threads) | Blind sky lock (`7.2′` offset + `F₁ = −2.5×10⁻¹³`); `J0534` `H = 201.51` held-out |
| **RTX 2070 v2.2 Pure-GPU Torus** (`--shape torus`, `C2R cuFFT` + `84b` Ozaki-TC, localized) | **`5.4 – 6.3 s` / band** (`+0.08 s` `5D F₂`; `11.8 s` `7D` Spider) | **`42 – 65 s`** full sweep (`0` random trials) | **`5.40 s` `J1622`** (`14.0σ → H = 238.8`), **`6.17 s` `J0534`** (`13.8σ → H = 325.2`), `5D F₂` & `7D` Spider locks |
| **`4× RTX 5090`** (`sm_120`, projected v2.2 multi-GPU) | **`~0.15 s` / band** (Torus) · **`~25 ms` / tr** (Lattice) | **`~1.2 – 7.5 s` / target** | `FP64_OPS = 0`, `memcheck = 0` |

## Blind Survey Summary (`134` Unassociated `FL16Y` Targets)

Using 18.4 years of Pass 8 (`P8R3_SOURCE_V3`) *Fermi*-LAT data (GTI-clean `FT1 ∩ FT2`, PINT DE440s barycentering, held-out `H₅ >= 75` lock criterion):

| Campaign | Targets | Jobs / Trials | Hardware | Result |
|---|---:|---:|---|---|
| **Prime 51** (High-Lat) | `51` | `51` / `14,874` | `1× L4` (`3.76 hr`) | **2 blind recoveries:** `PSR J0534+5945` (`H = 456.82`, 18.4-yr gamma-ray detection & `K=2` ephemeris [`results/J0534_K2_gamma.par`](results/J0534_K2_gamma.par) matching FAST ATel #17382/#17383) and `PSR J1622-7204` (control) |
| **Tier 2** (Mid/High-Lat) | `61` | `61` / `18,300` | `4× RTX 5090` (`22.6 min`) | `0` additional threshold crossings (`max H = 50.25`) |
| **Tier 3A + 3B** (Plane + Mid) | `22` | `30` / `9,000` | `4× RTX 5090` (`14.1 min`) | `0` crossings (`max H = 45.99`, `max |ΔH| = 0.000033`) |
| **Short-Window W2/W4 & `ILT J0039`** | *(subset)* | `34` / `10,200` | `4× RTX 5090` | `0` crossings across `3.68-yr` windows & radio-centered `ILT J003904.45+625711.4` (`max H = 45.65`) |
| **Cumulative Total** | **`134`** | **`176` / `52,374`** | — | **`2` known pulsar recoveries · `0` false lock-ons** |

Detailed survey logs, synthetic injection-and-recovery sensitivity benchmarks, `PSR J0534+5945` timing verification, short-window calibrations, v1–v3 double-peak spin-identification benchmarks, and the v2/v2.1 pure-GPU & `INT8-IMMA` engine benchmarks ([`results/engine_v2_benchmark.json`](results/engine_v2_benchmark.json), [`results/int8_vs_fp16_benchmark.json`](results/int8_vs_fp16_benchmark.json)) are archived in [**`SCRATCHPAD.md`**](SCRATCHPAD.md) (with the standalone 8-page spin-ID methods writeup in [`paper/fermi-spin-methods.pdf`](paper/fermi-spin-methods.pdf)).

## Build, Verify & Run

```bash
# 1. Clean build (0 warnings), SASS FP64_OPS = 0 audit, compute-sanitizer memcheck,
#    deterministic PSR J0534+5945 GPU recovery, GTI/window/quadratic unit tests, and K=2 PAR refold
bash verify_repro.sh

# 2. Blind unlocalized sky search: 100% pure-GPU Ellipsoid or Sphere Lattice + 84-bit Ozaki INT8 H-test
./fermi-lattice-gpu \
  --input results/J0533+5945_bary.bin \
  --shape ellipsoid --trials 300 --seed 1000 --db-size 65536 --heldout \
  --sigma-f 400 --sigma-fdot 5e-13 --sigma-pos 0.16 --h-thresh 75 \
  --out-json out_ellipsoid.json

# 3. Localized counterpart search: Zero-Lattice Torus C2R-cuFFT + 84-bit Ozaki INT8 (4D, 5D +F2, or 7D Spider Binary)
./fermi-lattice-gpu \
  --input results/J0533+5945_bary.bin \
  --shape torus --torus-f-min 0 --torus-f-max 64 \
  --torus-ra-hr 5.56206025 --torus-dec-deg 59.7937575 \
  --torus-f2-max 2.0e-24 --h-thresh 75 \
  --out-json out_torus.json

# 4. Reproduce v2/v2.1 speed, multi-SM scaling, INT8-vs-FP16 sensitivity & 52-digit Decimal parity suites
python3 scripts/benchmark_engine_v2.py
python3 scripts/benchmark_int8_vs_fp16.py

# 4. Prepare a new Fermi-LAT target from FT1/FT2 FITS files (with optional --window-mjd or --override-pos)
python3 scripts/prep_fermi_target.py --help

# 5. Verify PSR J0534+5945 timing fit & refold primary K=2 .par
python3 scripts/verify_j0533_pulsar.py --out-par results/J0534_K2_gamma.par
python3 scripts/check_j0534_par.py --par results/J0534_K2_gamma.par
```

*(For RTX 5090 / Blackwell, build with `make ARCH=sm_120`; default `Makefile` targets `sm_75`.)*

## License

MIT — see [LICENSE](LICENSE).
