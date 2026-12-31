# fermi-lattice-gpu — Research Scratchpad & Experiment Logs

Detailed survey logs, synthetic injection-and-recovery sensitivity calibrations, `PSR J0534+5945` timing diagnostics, short-window timing pilots, and double-peak spin-identification benchmarks moved out of [`README.md`](README.md) to keep the main README concise.

---

## 1. Engine Architecture & `PSR J1622-7204` Validation

- **Exact `__float128` QR & 2-Stage LLL/BKZ Basis Preparation (`src/lattice_prep.cpp`):** Builds the `(n + 5) × 5` spin-down/astrometry design block `W = [S, eta]` for an `n = 80` photon subset, extracts the exact Cholesky lattice generator `L` and parameter map `fit_matrix` via `__float128` Householder QR without squaring the condition number, then applies 2-stage LLL (`delta = 0.75 -> 0.99`) and Schnorr-Euchner `BKZ-24` tracking exact unimodular `U` (`k = x * U`) and `UF = U * fit_matrix` (`p = x * UF`).
- **Dual-Tensor-Core `BGJ1` + Fused `3-Sieve` Pump-Up (`src/gpu_sieve.cuh`):** Runs progressively on GPU from projected sublattice `l = 42` down to `l = 1` (`dim = 79`), automatically eliminating ~`10x` duplicate `k + c * 1` shifts caused by the constant-phase vector (`||b_0|| = 0.10`), followed by a single Babai lift `l = 1 -> 0`. Uses `cublasGemmEx` (`CUDA_R_16F x CUDA_R_16F -> CUDA_R_16F`, `FP32` accumulation) with vectorized `half2` spherical-cap bucketing, an in-SMEM Turing `WMMA` (`16×16×16`) Tensor-Core kernel evaluating both 2-reductions (`u_a - u_b`) and center-anchored 3-reductions (`u_a + u_b - c`) at 2× occupancy (zero SMEM bank conflicts, stride `88`), incremental `yunit` normalization, race-free staged hash deduplication, and background-overlapped CPU basis prep (`FP64_OPS = 0` in SASS).
- **Pure-CUDA 72-Bit (`f72`) Weighted `H`-Statistic (`src/gpu_htest.cuh`, `src/df64.cuh`):** Filters monotonic rotation-count vectors (`k = x * U`), recovers `[phi0, F0, F1, F0*dRA, F0*dDEC]` in exact 3-limb pure-FP32 (`f72`, ~72-bit mantissa straight from `__float128` `UF`), and evaluates the 5-harmonic weighted `H`-statistic across the top `1,000` photons using per-term modulo-1 phase reduction and a 0-FP64 degree-9/8 minimax `sincos` (`FP64_OPS = 0` in SASS; `≤ 1.46 × 10⁻⁶` max relative parity vs exact CPU folding across the archived suites up to `3,000 Hz`, with max absolute `|ΔH| = 0.000052` / rel `1.26 × 10⁻⁶` across the 61 historical Tier 2 noise winners in [`results/tier2_f72_eval_parity.csv`](results/tier2_f72_eval_parity.csv), `0.000478` / rel `6.66 × 10⁻⁷` on the first 52-case benchmark, `0.000446` / rel `1.46 × 10⁻⁶` on the 52-case paired calibration, and `0.000200` on the 96-case v3 unseen validation). Every JSON record exports full IEEE-754 double precision (`%.17g`), the exact 3-limb `p_f72` triplets, winning harmonic `best_m`, all 5 `H_branches`, and exact per-harmonic `re/im` sums.

Reproduced on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8) using the *PRL* Supplemental Material single-trial search dataset for `4FGL J1622.2-7202` (`seed = 3434`, `n = 80` of top `120` photons, `M = 65,536` DB), shown alongside the published *PRL* Table III full-archive final timing model (`15,905` weighted photons + proper motion):

| Metric | *PRL* Suppl. Search (`G6K` CPU, 1 core) | `fermi-lattice-gpu` (RTX 2070, search) | *PRL* Table III Final Timing (`15,905` ph + PM) |
|---|---:|---:|---:|
| Spin frequency `F0` | `260.8962080706956 Hz` | `260.8962080706892 Hz` | `260.89620807072(2) Hz` |
| Spin-down `F1` | `-1.586641e-15 Hz/s` | `-1.586641e-15 Hz/s` | `-1.5845(4)e-15 Hz/s` |
| Position (`RA`, `DEC`) | `16.3712656120h`, `-72.0736895020 deg` | `16.3712656120h`, `-72.0736895018 deg` | Ref. epoch + proper motion |
| 5-harmonic `H`-statistic | `231.39` | `231.63` | — |
| Sieve database size | `318,199` (`l = 0`) | `65,536` (`l = 1 -> 0`) | — |
| Sustained time per 80-photon trial | `90 - 300 s` | `~1.15 - 1.23 s` (`1.22 s` GPU sieve, `5.7 ms` GPU `H`-test, `0.55 s` prep overlapped) | — |
| Full 300-trial search (`95%` odds @ `p=1%`) | `7.5 - 25 CPU hr` | `~5.8 - 6.2 min` | — |

---

## 2. Blind Survey Logs (`134` Unassociated `FL16Y` Targets, `52,374` Trials)

### 2.1 Prime 51 High-Latitude Blind Survey (Colab L4, 18.4 yr Fermi-LAT)

Using `fermi-lattice-gpu` with blind survey settings (`--trials 300 --seed 1000 --db-size 65536 --hstat-n 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --h-thresh 75`, full mission `MJD [0, 1e9]`, per-target Gaussian positional prior `--sigma-pos` spanning `0.0266°–0.0600°` with `16/51` targets below `0.06°`), we scanned **51 unassociated pulsar-like high-latitude `FL16Y` sources** (`14,874 / 15,300` scored trials across `3.76 hr` wall time on a single NVIDIA L4; `426` trials saved by early stopping). Complete per-target results are in [`results/prime51_results.jsonl`](results/prime51_results.jsonl) and [`results/prime51_targets.json`](results/prime51_targets.json). *(Note: the Colab sweep predated adding `h_thresh`/`hstat_n`/`mjd_min`/`mjd_max` and full-precision `p_vec`/harmonic export to the JSON writer; `src/fermi_lattice.cu` now writes full configuration metadata, `%.17g` parameters, per-harmonic sums, and the 80 winning subset indices into every JSON output.)*

- **2 clean blind lock-ons (`H >= 75`), `0` false lock-ons across the remaining 49 targets** (other-target maxima `H = 35.81–49.35`, median `40.37`):
  1. **`PSR J0534+5945` (`FL16Y J0533.7+5945` / `4FGL J0533.6+5945`) — Blind Gamma-Ray Pulsation Detection & 18.4-Year Sub-Arcsecond Timing Solution:** independently recovered in gamma rays at **time-to-first-detection trial `67 / 300`** (`64 s` on L4, `search H = 218.00`; raw lock-on `H5(2000) = 388.47`, 4D-refined **`H(2000) = 456.82`**). Matches the FAST radio pulsar **PSR J0534+5945** discovered in `4FGL J0533.6+5945` by Tong Liu, Z. Pan, D. A. Smith et al. (10 Sep 2025, [ATel #17382](https://www.astronomerstelegram.org/?read=17382) / [ATel #17383](https://www.astronomerstelegram.org/?read=17383): `P = 191.496315(1) ms`, preliminary single-obs `Pdot = 2.0(4) × 10⁻¹⁵ s/s`), with no prior gamma-ray pulsation entry on the live SLAC Fermi-LAT Public List (updated 2026-11-18). Our 18.4-year phase-coherent gamma-ray ephemeris (`~3.032 billion` rotations) localizes the source to sub-arcsecond formal precision (`K=2` primary: `05:33:43.42, +59:47:37.5`) and measures `Pdot = 1.0994 × 10⁻¹⁵ s/s`. Illustratively extrapolating to FAST's 04 Mar 2025 detection date (`MJD 60738`) and applying an approximate first-order Earth-orbital correction from the `4FGL` center (`83.4175°, +59.7622°`) shifts our prediction from `191.496334 ms` → `191.496327 ms` (`+12.0 ns` remaining vs FAST's `1 ns` quoted uncertainty, as the ATel does not specify the radio reference epoch or barycentering coordinates) and apparent `Pdot` to `1.39 × 10⁻¹⁵ s/s` (within `~1.5σ` of ATel #17383). Confirming the exact radio epoch and coordinates with the FAST team is the key next step.
  2. **`PSR J1622-7204` (`FL16Y J1622.0-7204`) — Live Blind Positive Control:** independently rediscovered completely blind at **time-to-first-detection trial `107 / 300`** (`98.8 s` on L4, `search H = 116.71`, `F0 = 260.896208019 Hz`, `F1 = -1.586e-15 Hz/s`) using generic uniform blind priors on 18.4-yr live Fermi-LAT data.

![PSR J0534+5945 / 4FGL J0533.6+5945 Blind Gamma-Ray Discovery & Verification](results/J0533_5945_verification_4k.png)

### 2.2 Gamma-Ray Timing Ephemeris & Verification (`PSR J0534+5945` / `4FGL J0533.6+5945`)

Prepared barycentered photon binary ([`results/J0533+5945_bary.bin`](results/J0533+5945_bary.bin), `110 KB`; audited against raw FT1/FT2: `2,000 / 2,000` unique `(RUN_ID, EVENT_ID)` events with `0` duplicates, `2,000 / 2,000` inside the FT1 `GTI` extension, and `1,995 / 2,000` passing FT2 `(DATA_QUAL == 1) && (LAT_CONFIG == 1)`—none of those 5 rows `[716, 1855, 1906, 1910, 1913]` were in the top-120 candidate-generation pool, and removing them gives `H(1,995) = 456.18` fixed / `456.22` (`m=20`) or `456.29` (`m=9`), blind `H5(1,995) = 389.16`, unseen `H5(999) = 72.56`; `scripts/prep_fermi_target.py` enforces per-file FT1 `GTI` union + FT2 `(DATA_QUAL == 1 && LAT_CONFIG == 1)` intersection + `(RUN_ID, EVENT_ID)` deduplication, covered by `scripts/test_fermi_gti.py`), full-precision timing JSON ([`results/J0533+5945_timing_fit.json`](results/J0533+5945_timing_fit.json)), standalone primary `K = 2` TEMPO2/PINT `.par` ephemeris ([`results/J0534_K2_gamma.par`](results/J0534_K2_gamma.par)), and standalone verification + `.par` refolding scripts ([`scripts/verify_j0533_pulsar.py`](scripts/verify_j0533_pulsar.py), [`scripts/check_j0534_par.py`](scripts/check_j0534_par.py)) are committed for direct independent recalculation.

*Note on `H`-test harmonic cusps vs. multi-start unbinned Poisson likelihood:* Maximizing `max_m H_m` (`m = 1..20`) produces two competing local maxima `~1.39"` apart (`m = 20` at `RA = 83.43092°, DEC = +59.79412°` vs `m = 9` at `RA = 83.43111°, DEC = +59.79374°`; `H = 456.82` vs `456.80` on 2,000 photons, flipping to `456.22` vs `456.29` on 1,995 photons). Fitting a smooth **unbinned photon-level Poisson log-likelihood** (`∑ log[1 - w_i + w_i f(φ_i)]` using wrapped `K = 2` and `K = 3` von Mises templates across 64 randomized starts with analytic gradients and box bounds) narrows the astrometric ambiguity without claiming global uniqueness: the best-fitting `K = 2` (`logL = 210.0624`, best BIC `-344.12`) and `K = 3` (`logL = 220.3787`, best AIC `-414.76`, adding a narrow `~4.62 ms` FWHM / 6.0% component at phase `0.3643`) models agree to **`0.33"`** on the sky in the `m = 9` neighborhood. Because `K = 2` wins BIC (`ΔBIC = 2.17`) and retrospective 8-block temporal cross-validation (`6/8` blocks, combined predictive `logL = 176.26` vs `167.55`), **`K = 2` is retained as the primary ephemeris** and `K = 3` as an alternative pulse morphology. Inverse-Hessian uncertainties below are local, model-dependent estimates conditional on photon weights and `K`; independent radio astrometry from FAST remains the decisive external position test.

| Parameter / Independent Verification Check | Value (`18.38 yr`, MJD `54685.76–61397.69`, DE440s TDB) |
|---|---|
| **Associated Radio Pulsar / Gamma-Ray Source** | `PSR J0534+5945` ([ATel #17382](https://www.astronomerstelegram.org/?read=17382)/[#17383](https://www.astronomerstelegram.org/?read=17383)) · `FL16Y J0533.7+5945` / `4FGL J0533.6+5945` (`b = +14.17°`, `r95 = 2.34'`) |
| **Primary Ephemeris (`K=2` Poisson MLE, formal local Hessian)** | `RA = 05:33:43.4169` (`±0.414"` E), `DEC = +59:47:37.527` (`±0.718"` N) · `F0 = 5.222039075893(26) Hz` · `F1 = -2.998117(29) × 10⁻¹⁴ Hz/s` |
| **Alternative Morphology (`K=3` Poisson MLE, formal local Hessian)** | `RA = 05:33:43.4601` (`±0.249"` E), `DEC = +59:47:37.461` (`±0.485"` N) · `F0 = 5.222039075899(14) Hz` · `F1 = -2.998104(16) × 10⁻¹⁴ Hz/s` |
| **4D `H`-Test Peak (`m=20` branch; `ΔH=4` fixed-axis)** | `RA = 05:33:43.419` (`[-0.30", +0.31"]` E), `DEC = +59:47:38.81` (`[-0.59", +0.50"]` N); `F0 = 5.222039075885 Hz`, `F1 = -2.998125 × 10⁻¹⁴ Hz/s` |
| **Reference Epoch (`PEPOCH`)** | `MJD 58041.72202431` (`2.58'` from FL16Y center, `1.95'` from 4FGL-DR4) |
| **Derived Physics** | `P0 = 191.496078 ms` · `Pdot = 1.0994 × 10⁻¹⁵ s/s` · `τ_c = 2.76 Myr` · `B_surf = 4.64 × 10¹¹ G` · `Edot = 6.18 × 10³³ erg/s` (`~3.032B` rotations) |
| **4D Refined `H` (all 2,000 photons)** | **`456.82`** (`M = 20`, weighted; worst-case any-5-drop `>= 436.80`) / **`366.61`** unweighted |
| **Zero-Leakage Unseen `#1001..#2000`** | **`72.65`** (frozen raw lock-on, `H5`; worst-case any-5-drop `>= 67.30`) · **`83.65`** weighted / **`79.20`** unweighted (frozen top-1k fit) |
| **5D `(+F2)` Weak Red-Noise Check** | `H = 467.43` (`ΔH = +10.60`, `F2 = +7.67 × 10⁻²⁷ Hz/s²`) |
| **Split-Epoch Coherence (`2008–2026`)** | Thirds (frozen raw lock-on, `H5`): `115.27`, `131.76`, `141.17` · Quarters (4D fit): `104.28`, `111.82`, `81.36`, `114.85` |
| **Sub-Harmonic Check (`F0/2`, `F0/3`)** | `Z²_1(F0/2) = 0.43`, `Z²_1(F0/3) = 1.61` vs `Z²_1(F0) = 334.55` (true fundamental confirmed) |
| **Sky-Position Roemer-Delay Collapse** | `H = 456.82` at `0.0'` → **`5.81`** at `+0.5'` RA, **`5.26`** at `+1.0'` DEC (rules out non-astrophysical clocks) |

### 2.3 Tier 2 Expansion (`61` Additional GTI-Clean Targets, `4× RTX 5090`, `22.6 min`, `$0.93`)

Using the frozen GTI-clean pipeline (`--trials 300 --seed 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --h-thresh 75`, Gaussian `--sigma-pos` `0.060°–0.100°`), we swept **61 additional unassociated `FL16Y` pulsar-like sources** (`18` mid-latitude `3° <= |b| < 10°` + `43` high-latitude `|b| >= 10°`, all `Variability_Index < 25`, excluding Prime 51, `3PC`, and the live Nov 2026 SLAC public pulsar list): `18,300` blind trials (`1` target on Colab T4, `60` targets across **`4× NVIDIA RTX 5090`** `sm_120` in **`22.64 min`** at **`287.0 ms/trial`** median sieve time and **`289.75 ms/trial`** measured median wall time / **`86.925 s` per 300-trial target**, `FP64_OPS = 0`). Complete per-target records are in [`results/tier2_results.jsonl`](results/tier2_results.jsonl) and [`results/tier2_targets.json`](results/tier2_targets.json).

- **Zero additional threshold crossings (`H >= 75`) in Tier 2**, with Tier 2 held-out noise maxima `H = 36.98–50.25` (median `41.65`; `14/61` noise winners fall inside their catalog `r95` radius; combined `112`-target survey = `33,174` trials). Independent freezing and folding of the unseen lower-ranked `1,000` photons peaked at `H5 = 13.59` (`J1904-5927`, matched or exceeded in `19.7%` of `8,192` random-phase Monte Carlo surveys). *(Historical Tier 2 ran with 48-bit `df64` phase scoring, which introduced up to `0.34` `H`-test drift above `350 Hz`; upgrading to 72-bit `f72` cuts the worst-case discrepancy across all 61 saved winners up to `2,993 Hz` from `0.3412` to `0.000052` while keeping `FP64_OPS = 0`.)*

### 2.4 Tier 3A & 3B Full-Span Search + `3.68-yr` Short-Window Pilot (`4× RTX 5090`, `f72`)

Thirty additional unassociated steady `FL16Y` targets (`8` Galactic Plane `|b| < 3°` + `22` mid-latitude `3° <= |b| < 10°`, excluding Prime 51, Tier 2, `3PC`, and the live `344`-entry SLAC public pulsar list) were prepared with frozen GTI-clean `scripts/prep_fermi_target.py` ([`results/tier3_targets.json`](results/tier3_targets.json), [`results/tier3_manifest.tsv`](results/tier3_manifest.tsv)). All eight Galactic Plane targets (`mean_w120 = 0.822–0.975`) and 14 of 22 mid-latitude targets passed the initial `mean_w120 >= 0.66` weight screen; the eight screened-out targets have no search result ([`results/tier3_results.jsonl`](results/tier3_results.jsonl); unique row key `(tag, pass_name)`).

| Group | Sources | Prior widths `σ_f` (Hz), `σ_fdot` (Hz/s) | Trials | Best `H₅` range | Median best `H₅` |
|---|---:|---|---:|---:|---:|
| **3A Plane (Young)** | `8` | `50`, `5×10⁻¹⁴` | `2,400` | `36.88–45.99` | `40.01` |
| **3A Plane (MSP)** | `8` | `350`, `1×10⁻¹⁴` | `2,400` | `38.53–44.77` | `41.93` |
| **3B Mid (MSP)** | `14` | `350`, `1×10⁻¹⁴` | `4,200` | `37.76–45.94` | `40.46` |

No saved winner reached `H₅ >= 75` in `9,000` full-span trials (`max |ΔH| = 0.000033` up to `2,549.4 Hz`, max unseen-1,000 `H₅ = 8.73`).

To test whether strong spin-downs, cubic timing noise (`F₂`), or glitches broke 18.4-year coherence on the eight Galactic Plane targets, we added post-weight, pre-truncation TT windowing (`--window-mjd`, tested in [`scripts/test_fermi_window.py`](scripts/test_fermi_window.py)) and external counterpart positioning (`--override-pos`), rebuilt fresh 2,000-photon DE440s binaries for **Window W2** (`TT MJD [56026, 57370)`, Apr 2012 – Dec 2015, `8` Plane targets) and **Window W4** (`TT MJD [58714, 60058)`, Aug 2019 – Apr 2023, `6` Plane targets), and built dedicated binaries centered on the circularly polarized (`20.7%`) LOFAR pulsar candidate **`ILT J003904.45+625711.4`** (`9.76854167°, +62.95316667°`, `27.29"` from `FL16Y J0039.1+6257`; Sobey et al. 2022).

![Short-Window 3.68-yr Galactic Plane Calibration & Blind Search](results/pulsar_short_window_timing_4k.png)

- **Full-Span (`18.38 yr`) vs Short-Window (`3.68 yr` W2) Injection Calibration** ([`scripts/benchmark_short_window_timing.py`](scripts/benchmark_short_window_timing.py), [`results/short_window_timing_calibration.json`](results/short_window_timing_calibration.json); `16` runs on 13 distinct injected files, paired within each span, on `J1704-4030`, `F₀ = 12.42 Hz`, `fp = 0.88`, `κ = 12`, `0` false locks, `max |ΔH| = 0.000335`):
  - **Full `18.4 yr` (`σ_fdot = 5×10⁻¹⁴`):** recovered **`3 / 6`** (`t = 1` on `F₁ = −5×10⁻¹⁴` and `−1.5×10⁻¹³`, `t = 174` on moderate `F₂ = 2.4×10⁻²⁵`), missing `F₁ = −5×10⁻¹³`, `F₂ = 6×10⁻²⁵`, and midpoint glitch `ΔF = 1.48×10⁻⁸ Hz`.
  - **Short `3.68 yr` W2 (`σ_fdot = 5×10⁻¹⁴`):** recovered **`6 / 6`** (`t = 1` on `5/6`, `t = 12` on `F₁ = −5×10⁻¹³`; rescuing `F₂ = 6×10⁻²⁵` at `H = 2,035` and the midpoint glitch at `H = 1,553`).
  - **Short `3.68 yr` W2 Wide (`σ_fdot = 5×10⁻¹³`):** recovered **`4 / 4` at `trial 1`** up to **`|F₁| = 1.5×10⁻¹² Hz/s`** (`H = 1,956.5`, unseen `1,195.8`).
  - Full and W2 arms use different photons, realization seeds (994411 vs 994422), and search seeds (600000 vs 610000). Within W2, widening the prior on the same `F₁ = −5×10⁻¹³` file and seed moved recovery from trial 12 to trial 1. `p_best_quad` minimizes weighted squared unwrapped phase residual on top-1,000 photons (`test_short_window_quadratic.py`); scaling the time basis restores full rank (`H₅ = 77.25` on strong full-span `F₂`; base fold gives `171.64`, proving blind misses were search-recovery failures rather than total loss of coherence).
- **Real-Sky Short-Window & Radio-Centered Blind Passes** ([`results/tier3_short_window_results.jsonl`](results/tier3_short_window_results.jsonl); `34` jobs, `10,200` trials, `max |ΔH| = 0.000043` up to `9,840.6 Hz`; row key `(tag, window, pass_name)`):
  - **W2 (`16` jobs):** `0` locks (`best_H = 37.41–43.57`, median `38.63`).
  - **W4 (`12` jobs):** `0` locks (`best_H = 36.80–45.65`, median `39.11`).
  - **Radio-centered `ILT J003904.45+625711.4` (`σ_pos = 0.003°`, `6` jobs):** `0` locks (`best_H = 38.17–45.18`, median `39.00`).
  - Maximum lower-1,000 `H₅ = 6.64`. A single injected profile on one field cannot establish a population exclusion, discriminate binary from isolated systems, or calibrate a survey false-alarm rate.

---

## 3. Synthetic Injection-and-Recovery Sensitivity Calibration

### 3.1 Baseline 52-Case Sweep (`results/injection_recovery_benchmark.json`)

Injected synthetic gamma-ray pulsars via exact sub-period phase shifts (`|Δt| <= 0.5 / F0`) into 4 real GTI-clean Tier 2 null backgrounds (`J1639-5146`, `J1814+3134`, `J1526-3810`, `J0131-5347`, committed in [`results/bench_backgrounds/`](results/bench_backgrounds/)) and ran the production `300`-trial search on `4× RTX 5090` (`733.7 s`, `f72` `FP64_OPS = 0`).

![Synthetic Pulsar Injection-and-Recovery Benchmark](results/pulsar_injection_benchmark_4k.png)

| Sweep / Axis | Cases | Recovered (`Fund` + `2·F₀`) | Key Empirical Calibration Finding |
|---|---:|---:|---|
| **A. Pulsed Fraction × Weight** | `20` | `6 / 20` (`6 + 0`) | Sharp purity cliff at **`~75–80 / 120` pulsed photons in top-120 pool** (`0/14` below `68/120`, `6/6` at `>= 80/120`) |
| **B. Spin Frequency (`7–987 Hz`)** | `7` | **`7 / 7`** (`6 + 1`) | **100% recovery** up to `987.3 Hz` (`|GPU_f72 − CPU| <= 0.00017`) |
| **C. Spin-Down (`10⁻¹⁶–3×10⁻¹³`)** | `7` | `3 / 7` (`1 + 2`) | `3/3` recovered for `|F1| <= 1e-14`, `0/4` for `|F1| >= 3e-14` |
| **D. Sky Offset (`0.0'–9.0'`)** | `7` | **`6 / 7`** (`5 + 1`) | Recovers out to `9.0'` (`2.5× σ_pos`); only `7.2'` missed |
| **E. Pulse Morphology** | `7` | `4 / 7` (`3 + 1`) | Sharp/medium singles (`3/3`) and narrow two-pole (`2·F₀` lock-on); misses broad profiles (`κ = 3`) |
| **F. Unmodified Null Controls** | `4` | `0 / 4` false locks | **`0/52` false lock-ons** · Max `|GPU_f72 − CPU| = 0.000478` |

### 3.2 Paired Follow-Up Calibration & Matched-Seed Crossover (`results/paired_calibration_benchmark.json`)

Using [`scripts/benchmark_paired_calibration.py`](scripts/benchmark_paired_calibration.py) on `4× RTX 5090` (`601.8 s`, `FP64_OPS = 0`, `0/52` off-target locks, max `|ΔH| = 0.000446`) plus the 8-job matched-seed crossover ([`results/exp4_controls_crossover.json`](results/exp4_controls_crossover.json), `240.2 s`, `max |ΔH| = 0.00006`):

![Paired Controlled Calibration & Matched-Seed Crossover](results/pulsar_paired_calibration_4k.png)

| Experiment | Cases | Recovered | Key Finding |
|---|---:|---:|---|
| **Exp 1. `69–79` Gap + Weak Tail** | `24` | `10 / 24` (`8 + 2×2F₀`) | `0/5` at `≤ 69`, `5/13` at `70–79` (counts `74, 75, 79` unsampled), `5/6` at `≥ 80`; recovered `J1254-4517` at `p120 = 77` (`H = 91.50`) |
| **Exp 2. Paired Fixed-Realization Spin-Down** | `18` | `15 / 18` (`14 + 1×2F₀`) | `15/15` through `|F₁| ≤ 5 × 10⁻¹⁴ Hz/s` across both slow (`5.2 Hz`) and fast (`214 Hz`) rows, `0/3` at `1e-13` (despite true `H ≥ 1,087–1,623`) |
| **Exp 3. Prospective `F₀/2` Spin-ID** | `6` | `6 / 6` (`4/4` asym exact) | `H₅(F₀/2) > H₅(F₀)` drops from `98.7%` (`0.46`) → `72.2%` (`0.47`) → `14.2%` (`0.48`); odd-harmonic `T²_odd` (`m=1,3,5`) raises `0.48` recovery to `47.1%` ([`results/odd_harmonic_spin_id_sim.csv`](results/odd_harmonic_spin_id_sim.csv)) |
| **Exp 4. Matched-Seed `2×2` Crossover** | `4 + 8` | Matched outcomes | Widening `σ_fdot = 5e-14` on `|F₁| = 6e-14` gave `2/2` hits (`t = 70, 249`) vs `0/2` baseline; broad-peak `κ = 3` hit tracked seed (`104k`, `t = 33`) rather than `DB = 262k` |

---

## 4. Double-Peak Spin Identification & Directional Holdout Validation (`v1`, `v2`, `v3` + Stress Tests)

Standalone 8-page methods writeup: [**`paper/fermi-spin-methods.pdf`**](paper/fermi-spin-methods.pdf) (source [`paper/fermi-spin-methods.tex`](paper/fermi-spin-methods.tex), figures [`paper/figs/`](paper/figs/)).

### 4.1 Prospective Blind Odd-Harmonic Spin-ID (`v1`, `36` cases)

Run via [`scripts/benchmark_prospective_odd_spin.py`](scripts/benchmark_prospective_odd_spin.py) on `4× RTX 5090` (`305.8 s`, `29/36` locks, `max |ΔH| = 0.000206`; [`results/prospective_odd_spin_benchmark.json`](results/prospective_odd_spin_benchmark.json), [`scripts/check_prospective_summary.py`](scripts/check_prospective_summary.py)):
- Partitioned each 2,000-photon target into `pool_excl80`, `scoring920`, `lower_even500` (ranks `1001,1003..1999`), and strictly reserved `confirm_odd500` (`1002,1004..2000`).
- Stage 1 `T²_odd` on `pooled1420` (`262,144` Rademacher draws, `p < 0.001`) resolved **`10 / 15`** locked asymmetric doubles vs `7 / 15` for `H₅` (`4` gains, `1` loss; `0 / 3` spurious flags on exact-`0.50` controls; `11 / 11` on single-peak controls).
- Matched-FPR fixed-timing calibration ([`results/odd_spin_matched_fpr_sim.csv`](results/odd_spin_matched_fpr_sim.csv), `491,520` draws) confirmed `ΔH₅ > 0` is non-pivotal (`4.40%` / `1.83%` false flags on `κ = 8`, `0.50` null) while `T²_odd` won `6 / 6` cells at `sep = 0.48`.

![Prospective Blind End-to-End Odd-Harmonic Spin-ID Validation](results/pulsar_prospective_odd_spin_4k.png)

### 4.2 Prospective 2-Stage Directional Holdout Confirmation (`v2`, `48` cases, `4` fields)

Run via [`scripts/benchmark_prospective_directional.py`](scripts/benchmark_prospective_directional.py) + [`scripts/check_directional_spin.py`](scripts/check_directional_spin.py) on `4× RTX 5090` (`228.2 s`, `45/48` locks, `0` false locks, `max |ΔH| = 0.000239`; [`results/prospective_directional_v2_benchmark.json`](results/prospective_directional_v2_benchmark.json), [`scripts/check_prospective_v2_summary.py`](scripts/check_prospective_v2_summary.py)):
- **Stage 1 (`29` locked asymmetric doubles, all at `2F`):** `T²_odd` recovered **`22 / 29`** vs `9 / 29` for `H₅` (`13–0`) and `20 / 29` for post-hoc conditionally calibrated `D = H₁₀(R/2) − H₅(R)` (`0 / 14` false halvings on locked controls; `D2_049_J1814_k25_r1` is MC-sensitive at `258/262,145 → 0.001019` under `134M` draws).
- **Stage 2 (`24` Stage-1 selections on untouched `confirm_odd500`):** 1-DOF Directional confirmed **`11 / 24`** vs **`5 / 24`** Omnibus at `p < 0.001` (**`6–0`**, preserved under `4.19M` fresh draws), **`11 / 24` vs `3 / 24`** at `Holm < 0.01` (**`8–0`**), and **`14 / 24` vs `7 / 24`** at `Holm < 0.05` (**`7–0`**); `0 / 14` exploratory flags on locked null controls.

![Prospective 2-Stage Blind GPU Validation](results/pulsar_prospective_directional_v2_4k.png)

### 4.3 Pre-Registered Unseen-Background Validation (`v3`, `96` cases, `6` unseen fields) & Stress Tests (`S1–S4`)

Pre-registered at immutable git commit **`b977224`** (`2026-12-28T23:31:15Z`, [`results/v3_preregistration_protocol.json`](results/v3_preregistration_protocol.json)) across six completely unseen GTI-clean Fermi-LAT fields (`J1823-1340`, `J0854-4504`, `J0039+6257`, `J1317-6315`, `J1329-6109`, `J2117+3728` in [`results/bench_backgrounds_v3/`](results/bench_backgrounds_v3/)), run via [`scripts/benchmark_prospective_v3_unseen.py`](scripts/benchmark_prospective_v3_unseen.py) on `4× RTX 5090` (`1,141.7 s`, `B = 1,048,576`, `FP64_OPS = 0`, `96/96` SHA-256 verified, `max |ΔH| = 0.000200`; [`results/prospective_v3_unseen_benchmark.json`](results/prospective_v3_unseen_benchmark.json), [`scripts/check_v3_summary.py`](scripts/check_v3_summary.py)):

- **Controls:** `0 / 6` blank-sky false locks, `0` unrelated false locks, `0` unphysical sky flags on locks (`1` subthreshold miss `V3_048_J0039_k8_r1` flagged), and **`0 / 28` false halvings** on locked null controls for both `T²_odd` and calibrated `D` — vs **`3 / 28` (`10.7%`) live blind-search false halvings** for uncalibrated `D > 0`.
- **Stage 1 head-to-head (`34` locked asymmetric doubles out of `54` injected at moderate `f_p = 0.72–0.92`):** `T²_odd` **`17 / 34`** (`50.0%`; `31.5%` end-to-end) and `T²_odd,10` `17 / 34`, vs pre-registered calibrated `D` **`15 / 34`** (`3–1` paired margin, repeating v2's `3–1` → **`39 / 63` vs `35 / 63`** combined across 10 fields) vs `H₅` **`8 / 34`** (`17 / 63` combined). Unequal-width half-cycle arm (`δ = 0.50, 50/50, κ₁ = 10, κ₂ = 25`): `3 / 6` Stage-1 rescues vs `1 / 6` for `H₅`, with `V3_wa050_J0854_k10_25` confirmed on reserved photons (`dir_p = 9.44×10⁻⁵`).
- **Stage 2 head-to-head (`19` Stage-1 `T²_odd` selections):** Directional **`5 / 19`** vs Omnibus **`3 / 19`** at `p < 0.001` (**`2–0`**; `5` vs `2` at `Holm < 0.01`, `6` vs `5` at `Holm < 0.05`; `15 / 18` non-tied selections had smaller `dir_p`, median `5.12×` smaller; combined v2+v3: **`16 / 43` vs `8 / 43`** at `p < 0.001` [`8–0`], **`16 / 43` vs `5 / 43`** at `Holm < 0.01` [`11–0`]).
- **Companion Stress Tests (`S1–S4`, [`scripts/stress_test_spin_id.py`](scripts/stress_test_spin_id.py), [`results/spin_id_stress_tests.json`](results/spin_id_stress_tests.json)):**
  - **S1 (`24,012` exact nulls):** Stage-1 `T²_odd = 18 / 24,012` (`0.00075`), calibrated `D = 20 / 24,012` (`0.00083`), `T²_odd,10 = 24 / 24,012` (`0.00100`), uncalibrated `D > 0 = 8.12%`, joint Stage 1+2 false confirmations **`0 / 24,012`**, post-selection Stage 2 conditional on `p₁ ≤ 0.05`: **`58 / 1,145` (`0.0507`)** at `0.05`.
  - **S2 (Coherent half-spin exposure modulation):** Safe through `ε ≤ 0.05` (`0%` joint false confirmations), breaks down at `ε = 0.10–0.35` (`0.5%`, `34.4%`, `92.8%`). Real Fermi-LAT timestamps are white noise across `1–500 Hz` (`mean Z²_1 = 1.92–2.06`) but reach `0.087–0.176` at the 53.4-day spacecraft precession period.
  - **S3 (Same-parity event pairs):** Inflates Stage-1 `T²_odd` `23×` (`2.34%`) at `ρ = 0.50`, demonstrating why event deduplication is mandatory.
  - **S4 (Timing drift — rank-interleaved vs chronological holdout):** Under a `0.10`-cycle linear drift over 18.4 yr (`J1823`, `0.48`, `κ = 25`), chronological directional power drops `83.6% → 5.9%` (inverting to `E[Z] = −0.61` at `0.25` cyc) while **rank-interleaved `confirm_odd500` retains `32.3%` (`E[Z] = +2.64`, `5.5×` higher)** and stays positive (`+1.30`) at `0.25` cyc.

---

## 5. v2 Pure-GPU End-to-End Engine (`f96` Basis Prep + Zero-Roundtrip Sieve + 4D Polish)

Benchmarked on local `NVIDIA GeForce RTX 2070` (`36 SMs`, `8 GB VRAM`, `sm_75`, `FP64_OPS = 0`, `compute-sanitizer --tool memcheck = 0 errors`) via [`scripts/benchmark_engine_v2.py`](scripts/benchmark_engine_v2.py) ([`results/engine_v2_benchmark.json`](results/engine_v2_benchmark.json)):

- **100% Pure-GPU Multi-SM Basis Prep (`src/gpu_lattice_prep.cuh`, `--prep gpu`):** Power-of-2 column-scaled `85 × 5` + column-parallel `85 × 80` Householder QR in 4-limb FP32 (`f96`), `2^32`-scaled subnormal-free Stage-1 `f96` LLL + `128`-bit integer `U128`, Stage-2 `f72` LLL, and bank-conflict-free shared-memory 128-thread parallel-subtree `BKZ-24`. Scales across RTX 2070 SMs from `2,692.6 ms` (`1` SM) → `713.1 ms/trial` (`4` SMs) → `363.2 ms/trial` (`8` SMs) → `166.6 ms/trial` (`18` SMs) → **`104.5 ms/trial` (`36` SMs, `25.8×` scaling; `874.9–904.3 ms/trial` total end-to-end wall time with zero CPU worker threads)**.
- **Zero-Roundtrip Device-Controlled Sieve (`src/gpu_sieve.cuh`):** Eliminated all 4 per-round D2H `cudaMemcpy` syncs via `SieveDeviceCtrl`, cut `d_htab` rebuilds `18×` (verifying `n2 < target_n2` prior to `atomicCAS`), zero-sliced `cublasGemmEx`, and switched to 4-warp `128`-thread `WMMA` (`9` exact waves), dropping RTX 2070 sieve latency from `1,155 ms` (`1.01–1.49 s`) down to **`691–833 ms` (`~1.5×–1.7×` faster)**.
- **Precision & Bugfix Verifications (`src/gpu_htest.cuh`, `src/lattice_prep.cpp`, `src/fermi_lattice.cu`):**
  - Exact recovery parity between `--prep gpu` (`f96`) and `--prep cpu` (`__float128`) on `PSR J0534+5945` (`H = 201.511230`, `|ΔH| = 0.000014` vs 52-digit Decimal; `H = 203.550415` with `--polish`) and `PSR J1622-7204` (`H = 127.209503 == 127.209503`, `|ΔH| = 0.000010`; `H = 136.056793` with `--polish`), plus `|ΔH| ≤ 0.000012` at `9,840.12 Hz` and `|F₁| = 2.5 × 10⁻¹¹ Hz/s`.
  - Isotropic `cos(DEC0)` RA prior rescued a `618.42 Hz` MSP `4.5'` East at `DEC = -78.0°` (`0/6` locked under `--legacy-ra-prior`, `max H = 29.67` → **locked in 2 trials at `H = 1,949.94`**).
  - C++ `--mjd-min / --mjd-max` midpoint recentering (`58042.8 → 56800.029 MJD`) locked on trial 1 (`H = 457.2910`, `|ΔH| = 0.000020`).
  - Note on `--polish` during blind surveys: sub-grid 4D coordinate polish lifts raw null maxima on `J1814+3134` (`8` trials) from `H = 31.83` to `50.76`, so raw lattice scoring (`--no-polish`, default) is preserved for the `H >= 75` blind lock threshold while `--polish` is provided for post-candidate refinement.

### 5.1 v2.1 Fused `INT8-IMMA` Tensor-Core Sieve (`120 TOPS` RTX 2070 / `838 TOPS` RTX 5090)

Benchmarked head-to-head against `--sieve fp16` via [`scripts/benchmark_int8_vs_fp16.py`](scripts/benchmark_int8_vs_fp16.py) ([`results/int8_vs_fp16_benchmark.json`](results/int8_vs_fp16_benchmark.json); `FP64_OPS = 0`, `48` hardware `IMMA` SASS instructions, `compute-sanitizer --tool memcheck = 0 errors`):

- **Zero-`d_dots` Fused Early-Exit `INT8` Bucketing (`gpu_fused_bucket_imma_kernel`):** Pins 16 centers/block in `INT8` Tensor-Core register fragments, streams `80 B/vector` `d_yunit_i8` directly into `16×16×16` `IMMA` (`signed char -> int32_t`), thresholds spherical caps in shared memory (`0 GB` `d_dots` DRAM traffic vs `174 GB/trial` in FP16), and early-exits each block once all 16 centers collect `128` neighbors (`328.2 ms → 178.7 ms` in `nvprof`).
- **L2-Resident `5.2 MB` `int4` + `__dp4a` + `IMMA` Bucket Sieving (`gpu_sieve_buckets_imma_kernel`):** Eliminates `21 MB` `float d_y` reads during bucket screening (`172.8 ms → 83.3 ms`, `2.07×` faster than FP16 `WMMA`), while `gpu_stage_cands_kernel` verifies all survivors in exact FP32 + exact `int16`.
- **Measured RTX 2070 Throughput & Blind Sensitivity Parity (`DB = 65,536`, `BKZ-24`):**
  - **Sieve latency:** **`499.0 ms/trial`** across 36 blind trials (`375–437 ms` on `PSR J0534+5945`; `1.50×–1.71×` faster than v2 FP16 `750.4 ms` and **`2.31×–3.08×` faster than v1 `1,155 ms`**).
  - **Sustained 36-trial end-to-end:** **`629.7 ms/trial`** in 100% pure-GPU mode (`0` CPU threads, `3.15 min` / 300-trial target vs `880.9 ms/trial` in v2 FP16 and `~1,200 ms` in v1) and **`563.0 ms/trial`** in 4-core CPU + `INT8` GPU hybrid mode (`2.81 min` / 300-trial target — **`160×–533×` faster than *PRL* CPU `G6K`**).
  - **Accuracy & sensitivity:** Exact `H = 201.511230` (`203.542603` `--polish`, `|ΔH| = 10⁻⁶`) on `PSR J0534+5945`, `H = 127.209503` held-out / `231.40` all-1k (`252.96` `--polish`) on `PSR J1622-7204`, and **`4 / 7` vs `4 / 7` identical blind pulsar recoveries with `0` false positives** across the 8-case injection-recovery sweep.

### 5.2 v2.2 84-Bit Banded Modulo-1 Ozaki `INT8-IMMA` H-Test & Pure-GPU 3-Shape Shootout (`sphere` vs `ellipsoid` vs `torus` + `5D F₂` + `7D` Spider Binary)

Benchmarked 100% pure-GPU (`0` CPU prep/worker threads, `FP64_OPS = 0` across all `388,941` disassembled SASS lines, `compute-sanitizer --tool memcheck = 0 errors`) on local `NVIDIA GeForce RTX 2070` (`sm_75`):

- **84-Bit Ozaki `INT8-IMMA` Tensor-Core Phase Folding (`src/gpu_ozaki_htest.cuh`, default `--htest ozaki`):**
  - Slices candidate timing parameters and photon design columns into base-`128` (`7`-bit signed `[-64, 64]`) limbs and evaluates ONLY the `5` sub-integer diagonals `d = a + b ∈ {-1, -2, -3, -4, -5}` (`84` fractional bits below the binary point; integer cycles `d ≥ 0` drop out modulo 1 identically) on hardware `16×16×16` `INT8` Tensor Cores (`wmma::mma_sync → int32_t`).
  - Across `64,000` candidates × `1,000` `PSR J0534+5945` photons (`6.4 × 10⁷` phase folds up to `7,850 Hz` and `|F₁| = 2.5 × 10⁻¹¹ Hz/s` = `4.6 × 10¹²` cycles): drops `H`-test latency from `28.45 ms` (scalar CUDA-core `f72`) to **`4.57 ms` (`4`-diag `77`-bit, `6.22×` faster, `14.0 Billion` phases/s) and `5.58 ms` (`5`-diag `84`-bit, `5.10×` faster, `4,350 Billion` ops/s)** while cutting worst-case `max |H - f128|` **`3.2×` (`0.000093 → 0.000029`, median `0.000000`)**. Full lattice prefilter + Ozaki `H`-test + Top-K + detail readout completes in `11.3 ms` for `63,440` surviving candidates (`|ΔH| = 0.000014` vs 52-digit Decimal CPU on `PSR J0534+5945`).
- **100% Pure-GPU 3-Shape Geometry Shootout (`src/gpu_lattice_prep.cuh`, `src/gpu_torus.cu`):**
  - **Shape 1 (`--shape sphere`, *PRL* rigid `80D` unweighted sphere, `18` GPU trials, `~1.35–1.51 TOPS`):** Recovers `1 / 6` tough benchmark cases within an 18-trial (`~12.5 s`) budget (`7.2′` blind sky-offset MSP in `3.67 s` at `H = 809.0`), missing `58%`-pulsed fields (`n = 80` pigeonhole outlier trap), `F₁ = −2.5 × 10⁻¹³` (`σ_fdot = 10⁻¹⁴` prior wall), and broad double peaks.
  - **Shape 2 (`--shape ellipsoid`, probability-weighted $w_i^4$ + Neyman–Pearson variance axes + 16-photon outlier slack, `18` GPU trials):** Recovers `2 / 6` blindly without sky coordinates, rescuing both the `7.2′` blind sky-offset MSP (`8.36 s`, `H = 598.7`) and the `F₁ = −2.5 × 10⁻¹³` high-spin-down pulsar (`13.75 s`, `H = 511.2` at `3×F₀`).
  - **Shape 3 (`--shape torus`, Zero-Lattice `268M`-pt `C2R` `cuFFT` + `18×1-yr` `f72` zoom + `84-bit` Ozaki `INT8-IMMA`, `~502–763 Billion` FP32 FFT ops/s):** Recovers **`5 / 5` localized targets (`5 / 6` overall) at exact `1×F₀` fundamental in a single deterministic `5.4–6.3 s` pass**:
    1. Real `PSR J1622-7204` (`260.896208 Hz`, `194.2 d` MSP lag, `130,996` pairs): **`5.40 s`**, `14.02σ → Ozaki H = 238.76` at exact `260.896208 Hz`.
    2. Real `PSR J0534+5945` (`5.222039 Hz`, `48.55 d` lag, `29,366` pairs): **`6.17 s`**, `13.80σ → Ozaki H = 325.24` at exact `5.222039 Hz`.
    3. `58%`-Pulsed Pigeonhole Outlier Trap (`142.681235 Hz`): **`6.26 s`**, `16.34σ → Ozaki H = 762.24` at exact `142.681235 Hz`.
    4. High Spin-Down `F₁ = −2.5 × 10⁻¹³ Hz/s` (`38.642520 Hz`): **`6.27 s`**, `24.30σ → Ozaki H = 1,713.78` at exact `38.642520 Hz`.
    5. Broad Double-Peak (`κ = 6.0`, `sep = 0.48`, `62%` pulsed, `29.371845 Hz`): **`6.26 s`**, `11.33σ` on `2F₀ →` GPU sub-harmonic halving `→ Ozaki H = 226.13` at exact `29.371845 Hz`.
- **Higher-Dimensional Pure-GPU Scaling (`5D +F₂` & `7D` Spider-Binary MSPs in `src/gpu_torus.cu`):**
  - **`5D (+F₂)` Timing-Noise Mode (`--torus-f2-max`):** Because `|½ F₂ t̄² Δt| ≲ 0.1` cycle across `48.5 d` pairs for `|F₂| ≤ 1.5 × 10⁻²⁴ Hz/s²`, Stage 1 requires **`0` extra `cuFFT` passes**; orthogonal cubic Legendre decoupling + `K = 48` 6-column `84-bit` Ozaki `INT8-IMMA` adds just **`+0.077 s` (`77 ms`)**, recovering an `F₂ = +1.20 × 10⁻²⁴ Hz/s²` injection (`4D H₅ = 37.10`, `98%+` decohered) at **`H₅ = 1,466.27` (`|H_GPU - H_f128| = 0.00091`, `F₀` exact to 12 digits) in `5.68 s`** on RTX 2070.
  - **`7D` Spider-Binary MSP Mode (`--binary-pb`, `--binary-tasc`, `--binary-a1-*`):** Time-domain Roemer pair demodulation across unknown `a₁ ∈ [0.04, 0.13 lt-s]` (`18.24` rotations of Doppler wobble at `F₀ = 214.638512345 Hz`, `P_b = 5.4 hr`, `4D H₅ = 6.68`) + 18-block `7D` orbital zoom + `K = 48` 8-column bilinear `(sin ψ, cos ψ, τ cos ψ)` `84-bit` Ozaki `INT8-IMMA` polish recovers **`F₀ = 214.638512345 Hz` (12-digit exact), `a₁ = 0.08495 lt-s` (true `0.08500`), refined `(P_b, T_asc)`, and `H₅ = 1,386.95` in `11.84 s`** on RTX 2070 (`+0.090 s` 7D Ozaki zoom).

### 5.3 v2.3 Einstein@Home-Class Pure-GPU Torus Upgrades (`A₂` Honeycomb `6D` Blind Sky, Lag-Stretched Multi-Harmonic Folding, Deep `262k` Ozaki, & Full-`360°` Lost-Orbit `7D` Spider)

Verified 100% pure-GPU (`0` CPU compute threads, `FP64_OPS = 0` across all `394,257` disassembled SASS lines, `compute-sanitizer --tool memcheck = 0 errors` on both Lattice and `6D` Blind-Sky Torus) on local `NVIDIA GeForce RTX 2070` (`sm_75`):

- **Four Pure-GPU Architectural Upgrades (`src/gpu_torus.hpp`, `src/gpu_torus.cu`, `src/fermi_lattice.cu`):**
  1. **Tapered Lag-Stretched Multi-Harmonic Folding (`--torus-harmonics <1..4>`, default `3`):** Scatters stretched lags $\tau_m = m \Delta t \le W$ with heterodyne phase $+2\pi m (f_{\text{lo}} + f_1 \bar{t}) \Delta t$ and matched-filter taper $(1.0, 0.70, 0.35, 0.23)$, folding harmonics $m = 1..4$ (even when $m F_0$ exceeds the Nyquist rate) directly onto fundamental bin $F_0 - f_{\text{lo}}$ inside **one single `C2R` `cuFFT`**.
  2. **Deep Sub-Threshold Whisper Follow-Up (`--torus-deep`):** Expands Stage-1 promotion to `Top-128` chunks $\rightarrow$ `524,288` 4-harmonic 18-block points $\rightarrow$ `262,144` coherent 18.4-year `84-bit` Ozaki `INT8-IMMA` candidates (`~0.10 s` extra wall time).
  3. **`6D` Hexagonal (`A₂`) Honeycomb Blind-Sky Grid + Full-Orbit Sky Telescope (`--torus-sky-radius-deg <deg>`):** Pre-stores Roemer sky pair differences `(ds3, ds4)` so any hexagon shifts `dt` via one FMA with zero pair-rebuild overhead, followed by a 3-rung (`144 → 64 → 18 × 1.02-yr` full-Earth-orbit) telescope satisfying the universal annual Bessel non-aliasing bound $A_{\text{hex}} = 2.7 \times 10^6\,\text{s} / W_{\text{USE}}$ and a 4-pass joint `(F₀, F₁, RA, Dec)` `84-bit` Ozaki Tensor-Core polish.
  4. **Full-`360°` Lost-Orbit `7D` Spider-Binary Sweep (`--binary-full-orbit`, `--binary-orb-step`):** Parameterizes circular orbits in singularity-free Laplace–Lagrange coordinates `(X = a₁ cos ψ₀, Y = a₁ sin ψ₀)` over an `A₂` hexagonal annulus covering `[a₁_min, a₁_max]` and **all `360°` of unknown `T_asc`**, shifting pair lags via one FMA before 2-rung `(144 → 24 blk)` + 2-pass `7D` `84-bit` Ozaki polish.
- **Before (`v2.2`) vs After (`v2.3`) 4-Case Torture Shootout (`0 / 4 → 4 / 4` Locked on RTX 2070):**
  - **Case E1 (Faint sharp-peaked MSP, `118.426392 Hz`, `True H₅ = 402.06`):** `v2.2` `1.96 s`, `H₅ = 43.07` (`missed`) → **`v2.3` `2.06 s`, `H₅ = 390.76`, `F₀ = 118.426392 Hz` (`LOCKED`)**.
  - **Case E2 (Blind `1.4′` unknown sky + `58%`-pulsed noisy trap where both `80D` Lattice and `v2.2` Torus fail, `46.831925 Hz`, `True H₅ = 773.73`):** `v2.2` `H₅ = 1.04` (`missed`) → **`v2.3` (`301` hex pts) `6.63 s` (`0.30 s` zoom), `9.83σ → H₅ = 780.59`, `sky_err = 0.07″` (`LOCKED 6D SKY`)**.
  - **Case E3 (Blind `7.2′` wide unknown sky MSP, `187.421099 Hz`, `True H₅ = 1,887.98`):** `v2.2` `H₅ = 0.04` (`missed`) → **`v2.3` (`1,555` hex pts) `4.78 s` (`0.30 s` zoom), `13.48σ → H₅ = 1,793.87`, `sky_err = 0.01″` (`LOCKED 6D SKY`)**.
  - **Case E4 (`100%` lost-orbit `360°` unknown `T_asc` shifted `+7,412 s = +137.3°` on `5.4-hr` `7D` Spider binary MSP, `214.638512345 Hz`, `a₁ = 0.08500 lt-s`, `True H₅ = 1,616.20`):** `v2.2` `H₅ = 2.91` (`missed`) → **`v2.3` (`4,006` hex templates) `11.78 s` (`0.18 s` zoom), `12.90σ → H₅ = 1,376.14`, `F₀ = 214.638512345 Hz` (12-digit exact), `a₁ = 0.08502 lt-s`, `T_asc` error `+0.227 s` (`LOCKED 360° SPIDER`)**.
- **Live Real-Data Blind `6D` Sky Recovery of Uncentered `PSR J0534+5945` (`results/J0533+5945_bary.bin`, no counterpart coordinates):** Starting from the `4FGL` catalog center `2.55′` (`153″`) away, `--shape torus --torus-sky-radius-deg 0.055` locks onto `F₀ = 5.2220390758970 Hz`, `F₁ = −2.998083 × 10⁻¹⁴ Hz/s`, **`H = 331.2621` in `4.23 s`**, localizing the pulsar blindly to `RA = 5.56205987 hr, DEC = 59.79383459°` (**`0.28″`** from the FAST radio counterpart).
