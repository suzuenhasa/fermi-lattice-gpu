## Warning: work in progress, very earlyyyyy
This project is an experiment based on the paper below. It is not official, or endorsed, and should be seen as nothing more than a test in whether or not a GPU could improve speeds. Thank you!

# fermi-lattice-gpu

100% pure-CUDA (`0` CPU compute threads, `FP64_OPS = 0`) Tensor-Core blind gamma-ray pulsar hunter for *Fermi*-LAT photon arrival times. Implements both the `80D` lattice sieve of Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen (*Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)) and a zero-lattice `C2R cuFFT` + `84-bit` Ozaki `INT8` Tensor-Core phase-torus engine (`--shape torus`).

## Search Modes (Single-Pass, 100% GPU)

Every mode runs end-to-end in **one command** (coarse sweep $\rightarrow$ fine 18.4-year timing lock automatically on GPU):

- **`--shape torus` (Zero-Lattice `cuFFT` + `84-bit` Ozaki `INT8` Tensor-Core):** Uses all `2,000` weighted photons (`0` random trials) with multi-harmonic folding (`--torus-harmonics 1..4`, default `3`):
  - **Known candidate star (`--torus-ra-hr`, `--torus-dec-deg`):** Sweeps a known radio/optical/X-ray position in seconds (`--torus-deep` checks `262,144` coherent candidates for faint pulsars; `--torus-f2-max` adds `5D` `+F₂` timing-noise / braking).
  - **Blind sky blob (`--torus-sky-radius-deg`):** Tiles an unlocalized *Fermi* error circle with an `A₂` hexagonal honeycomb and zooms `(F₀, F₁, RA, Dec)` down to `0.01″–0.3″` sky precision with no counterpart coordinates needed.
  - **Spider binary (`--binary-pb`, `--binary-full-orbit`):** Demodulates `7D` circular binary orbits (`a₁ ∈ [--binary-a1-min, --binary-a1-max]`), either around an optical `T_asc` (`--binary-tasc`) or blindly across all `360°` of unknown orbital phase (`--binary-full-orbit`).
- **`--shape ellipsoid` / `--shape sphere` (`80D` Pure-GPU Lattice Sieve):** Multi-SM `96-bit` pure-FP32 (`f96`) basis reduction (`LLL` + `BKZ-24`) + fused `INT8-IMMA` Tensor-Core `BGJ1`/`3-Sieve` + `84-bit` Ozaki `H`-test. `sphere` reproduces the *PRL* `80D` lattice; `ellipsoid` adds $w_i^4$ photon-weight sampling and outlier slack for wide blind sky priors.

### Reading the Output

- **`H` (`H₅` test score):** Background space static scores `~30–50`. **`H >= 75`** flags a candidate rhythm (`H >= 150` default single-pass lock); `200–1,800+` is an unmistakable pulsar lock.
- **`F0` (`Hz`) & `F1` (`Hz/s`):** Spin frequency (rotations per second) and spin-down rate at the dataset epoch.
- **`RA` (`hr`) & `DEC` (`deg`):** Pinpointed sky coordinates of the pulsar from photon arrival times.

## Timing Benchmarks

| Engine / Hardware | Speed | Full Target Budget | Verified Recoveries |
|---|---:|---:|---|
| *PRL* CPU `G6K` baseline (1 core, `DB = 318k`) | `90 – 300 s` / trial | `7.5 – 25 CPU hr` | `PSR J1622-7204` (`260.89620807070 Hz`, `H = 231.39`) |
| **RTX 2070 Pure-GPU Torus** (`--shape torus`) | **`4.2 – 6.6 s` / band** (`11.8 s` `360°` `7D` Spider) | **`40 – 65 s`** localized (`0` random trials) | **`4.78 s` `J1622`** (`H = 238.9`), **`4.23 s` blind-sky `J0534`** (`H = 331.3`, `0.28″` sky err), `5D F₂` & `360°` `7D` Spider locks |
| **RTX 2070 Pure-GPU Lattice** (`ellipsoid` / `sphere`, `DB = 65k`) | **`~545 – 605 ms` / trial** (`11.3 ms` Ozaki `H`) | **`2.7 – 3.0 min`** (`300` trials) | `J1622` (`H = 231.40`), `J0534` (`H = 201.51` held-out), `7.2′` blind-sky MSP |
| **`4× RTX 5090`** (`sm_120`, multi-GPU) | **`~0.14 s` / band** · **`~25 ms` / trial** | **`~1.1 – 7.5 s` / target** | `FP64_OPS = 0`, `compute-sanitizer = 0` errors |

## Build & Run

```bash
# Build (default sm_75; use `make ARCH=sm_120` on RTX 5090) & run full verification suite
bash verify_repro.sh
```

### 1. Known Suspect Star Position (Fastest Single-Pass Search)

```bash
./fermi-lattice-gpu \
  --input data/J1622-7204_bary.bin \
  --shape torus --torus-f-min 0 --torus-f-max 320 \
  --torus-ra-hr 16.3712656 --torus-dec-deg -72.0736895 \
  --h-thresh 75 --out-json out_localized.json
```

*(Add `--torus-deep` for faint sharp-peaked pulsars, or `--torus-f2-max 2.0e-24` for young/glitchy pulsars with strong `F₂` timing noise.)*

### 2. Blind Mystery Blob — No Known Star Coordinates (`6D` Honeycomb Sky)

```bash
./fermi-lattice-gpu \
  --input results/J0533+5945_bary.bin \
  --shape torus --torus-sky-radius-deg 0.055 \
  --torus-f-min 0 --torus-f-max 64 \
  --torus-f1-min -4.0e-14 --torus-f1-max 2.0e-15 \
  --h-thresh 75 --out-json out_blind_sky.json
```

### 3. Spider Binary Orbit (`7D`, Full `360°` Unknown Orbital Phase)

```bash
./fermi-lattice-gpu \
  --input target_bary.bin \
  --shape torus --torus-f-min 150 --torus-f-max 500 \
  --torus-ra-hr <RA_HR> --torus-dec-deg <DEC_DEG> \
  --binary-pb 19440.0 --binary-a1-min 0.04 --binary-a1-max 0.12 --binary-full-orbit \
  --h-thresh 75 --out-json out_spider.json
```

*(If optical `T_asc` is already tightly known, omit `--binary-full-orbit` and pass `--binary-tasc <BARY_SEC>`.)*

### 4. Wide-Prior `80D` Lattice Sieve (`ellipsoid` or *PRL* `sphere`)

```bash
./fermi-lattice-gpu \
  --input results/J0533+5945_bary.bin \
  --shape ellipsoid --trials 300 --seed 1000 --db-size 65536 --heldout \
  --sigma-f 400 --sigma-fdot 5e-13 --sigma-pos 0.16 --h-thresh 75 \
  --out-json out_ellipsoid.json
```

### 5. Prepare a New *Fermi*-LAT Target from `FT1` / `FT2` FITS Files

```bash
python3 scripts/prep_fermi_target.py --help
```

## Blind Survey Summary (`134` Unassociated `FL16Y` Targets)

Using 18.4 years of Pass 8 (`P8R3_SOURCE_V3`) *Fermi*-LAT data (GTI-clean `FT1 ∩ FT2`, PINT DE440s barycentering, held-out `H₅ >= 75`):

| Campaign | Targets | Jobs / Trials | Hardware | Result |
|---|---:|---:|---|---|
| **Prime 51** (High-Lat) | `51` | `51` / `14,874` | `1× L4` (`3.76 hr`) | **2 blind recoveries:** `PSR J0534+5945` (`H = 456.82`, [`results/J0534_K2_gamma.par`](results/J0534_K2_gamma.par) matching FAST ATel #17382/#17383) & `PSR J1622-7204` |
| **Tier 2** (Mid/High-Lat) | `61` | `61` / `18,300` | `4× RTX 5090` (`22.6 min`) | `0` new crossings (`max H = 50.25`) |
| **Tier 3A + 3B** (Plane + Mid) | `22` | `30` / `9,000` | `4× RTX 5090` (`14.1 min`) | `0` crossings (`max H = 45.99`) |
| **Short-Window W2/W4 & `ILT J0039`** | *(subset)* | `34` / `10,200` | `4× RTX 5090` | `0` crossings across `3.68-yr` windows & `ILT J003904.45+625711.4` (`max H = 45.65`) |
| **Cumulative Total** | **`134`** | **`176` / `52,374`** | — | **`2` known pulsar recoveries · `0` false lock-ons** |

Historical engine benchmarks, synthetic injection-recovery calibrations, `PSR J0534+5945` timing checks, and double-peak spin-identification notes are archived in [**`SCRATCHPAD.md`**](SCRATCHPAD.md).

## License

MIT — see [LICENSE](LICENSE).
