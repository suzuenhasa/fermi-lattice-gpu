## Warning: work in progress, very earlyyyyy

# fermi-lattice-gpu

Pure-CUDA Tensor-Core implementation of lattice-based blind gamma-ray pulsar search in *Fermi*-LAT photon arrival times, porting Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen (*Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)).

## How It Works

- **100% Pure-GPU 96-Bit (`f96`) Batched Basis Prep (`src/gpu_lattice_prep.cuh`, default `--prep gpu`):** Power-of-2 column-scaled `85 × 5` + column-parallel `85 × 80` Householder QR in 4-limb pure-FP32 (`f96`, `FP64_OPS = 0`), 2-stage LLL (`δ = 0.75` in `f96` + `128-bit` integer `U128`, `δ = 0.99` in `f72`), and 128-thread parallel-subtree `BKZ-24` across all GPU SMs (`--prep cpu` retains async `__float128` host prep for parity audits).
- **Zero-Roundtrip `INT8-IMMA` / `FP16-WMMA` Tensor-Core `BGJ1` + Fused `3-Sieve` (`src/gpu_sieve.cuh`, default `--sieve int8`):** Device-resident `SieveDeviceCtrl` round loop (`~150` status checks/trial vs `~3,200` D2H syncs), once-per-level `d_htab` rebuild, fused early-exit `INT8` `IMMA` (`16×16×16` @ `120`–`838 TOPS`) spherical-cap bucketing (`0` `d_dots` DRAM traffic), L2-resident `5.2 MB` `int4` + `__dp4a` + `IMMA` 2- and 3-reductions, and exact FP32 + `int16` candidate verification (`FP64_OPS = 0` in SASS; `--sieve fp16` retains `cublasGemmEx` + `WMMA`).
- **72-Bit Pure-FP32 (`f72`) Weighted `H`-Statistic & Optional 4D Polish (`src/gpu_htest.cuh`, `src/df64.cuh`):** Enforces isotropic `cos(DEC0)` sky priors + physical `[min_f, max_f]` and celestial-sphere (`|DEC| <= 90°`, `|dSky| <= max_sky_deg`) prefiltering, evaluates full `f72` phase reduction on both `F0·t` and `0.5·F1·t²`, and supports optional top-16 sub-grid 4D GPU polish (`--polish`, `≤ 1.46 × 10⁻⁶` relative parity vs 52-digit Decimal CPU up to `9.84 kHz`).

## Timing Benchmarks & Validation

Validated against the *PRL* Supplemental Material search dataset for `PSR J1622-7204` (`4FGL J1622.2-7202`, `seed = 3434`, `n = 80` of top `120` photons):

| Setup | Time / 80-ph Trial | Full 300-Trial Target | `PSR J1622-7204` Recovery (`F0`, `H₅`) |
|---|---:|---:|---|
| *PRL* CPU `G6K` (1 core, `DB = 318k`) | `90 – 300 s` | `7.5 – 25 CPU hr` | `260.89620807070 Hz`, `H = 231.39` (all-1k) |
| **RTX 2070 v1** (`sm_75`, `DB = 65k`, FP16 + 4-thread CPU prep) | `1,155 ms` sieve (`~1.20 s` wall) | `~6.0 min` | `260.89620807069 Hz`, `H = 231.63` (all-1k) |
| **RTX 2070 v2.1 Pure-GPU** (`sm_75`, `DB = 65k`, 36-SM `f96` + `INT8-IMMA`) | **`499 ms` sieve (`630 ms` wall; `563 ms` hybrid)** | **`2.8 – 3.1 min`** (`0` CPU threads pure-GPU) | `260.89620807070 Hz`, `H = 231.40` all-1k / `127.21` held-out (`252.96` / `136.06` `--polish`) |
| **RTX 5090** (`sm_120`, `DB = 65k`, v1 FP16 sweep / v2.1 `INT8` proj.) | **`287 ms` v1 (`~150 ms` v2.1 proj.)** | **`86.9 s` v1 (`~45 s` v2.1 proj.)** | `FP64_OPS = 0`, `memcheck = 0` |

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

# 2. Run a 300-trial 100% pure-GPU INT8-IMMA blind held-out search (--prep gpu --sieve int8 are default)
./fermi-lattice-gpu \
  --input results/J0533+5945_bary.bin \
  --prep gpu --sieve int8 --trials 300 --seed 1000 --db-size 65536 --heldout \
  --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06 --h-thresh 75 \
  --out-json out.json

# 3. Reproduce v2/v2.1 speed, multi-SM scaling, INT8-vs-FP16 sensitivity & 52-digit Decimal parity suites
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
