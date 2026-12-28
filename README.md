## Warning: work in progress, very earlyyyyy

# fermi-lattice-gpu

Pure-CUDA Tensor-Core implementation of lattice-based blind gamma-ray pulsar search in Fermi-LAT photon arrival times (following Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen, *Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)).

## Method

- **Exact `__float128` QR & 2-Stage LLL/BKZ Basis Preparation (`src/lattice_prep.cpp`):** Builds the `(n + 5) x 5` spin-down/astrometry design block `W = [S, eta]` for an `n = 80` photon subset, extracts the exact Cholesky lattice generator `L` and parameter map `fit_matrix` via `__float128` Householder QR without squaring the condition number, then applies 2-stage LLL (`delta = 0.75 -> 0.99`) and Schnorr-Euchner `BKZ-24` tracking exact unimodular `U` (`k = x * U`) and `UF = U * fit_matrix` (`p = x * UF`).
- **Dual-Tensor-Core `BGJ1` + Fused `3-Sieve` Pump-Up (`src/gpu_sieve.cuh`):** Runs progressively on GPU from projected sublattice `l = 42` down to `l = 1` (`dim = 79`), automatically eliminating ~`10x` duplicate `k + c * 1` shifts caused by the constant-phase vector (`||b_0|| = 0.10`), followed by a single Babai lift `l = 1 -> 0`. Uses `cublasGemmEx` (`CUDA_R_16F x CUDA_R_16F -> CUDA_R_16F`, `FP32` accumulation) with vectorized `half2` spherical-cap bucketing, an in-SMEM Turing `WMMA` (`16x16x16`) Tensor-Core kernel evaluating both 2-reductions (`u_a - u_b`) and center-anchored 3-reductions (`u_a + u_b - c`) at 2x occupancy (zero SMEM bank conflicts, stride `88`), incremental `yunit` normalization, race-free staged hash deduplication, and background-overlapped CPU basis prep (`FP64_OPS = 0` in SASS).
- **Pure-CUDA 72-Bit (`f72`) Weighted `H`-Statistic (`src/gpu_htest.cuh`, `src/df64.cuh`):** Filters monotonic rotation-count vectors (`k = x * U`), recovers `[phi0, F0, F1, F0*dRA, F0*dDEC]` in exact 3-limb pure-FP32 (`f72`, ~72-bit mantissa straight from `__float128` `UF`), and evaluates the 5-harmonic weighted `H`-statistic across the top `1,000` photons using per-term modulo-1 phase reduction and a 0-FP64 degree-9/8 minimax `sincos` (`FP64_OPS = 0` in SASS; `≤ 1.46 × 10⁻⁶` max relative parity vs exact CPU folding across the archived suites up to `3,000 Hz`, with max absolute `|ΔH| = 0.000052` / rel `1.26 × 10⁻⁶` across the 61 historical Tier 2 noise winners in [`results/tier2_f72_eval_parity.csv`](results/tier2_f72_eval_parity.csv), `0.000478` / rel `6.66 × 10⁻⁷` on the first 52-case benchmark, and `0.000446` / rel `1.46 × 10⁻⁶` on the 52-case paired calibration). Every JSON record exports full IEEE-754 double precision (`%.17g`), the exact 3-limb `p_f72` triplets, winning harmonic `best_m`, all 5 `H_branches`, and exact per-harmonic `re/im` sums.

## Validation (`PSR J1622-7204`, *PRL* Nov 2026)

Reproduced on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8) using the Supplemental Material single-trial search dataset for `4FGL J1622.2-7202` (`seed = 3434`, `n = 80` of top `120` photons, `M = 65,536` DB), shown alongside the published *PRL* Table III full-archive final timing model (`15,905` weighted photons + proper motion):

| Metric | *PRL* Suppl. Search (`G6K` CPU, 1 core) | `fermi-lattice-gpu` (RTX 2070, search) | *PRL* Table III Final Timing (`15,905` ph + PM) |
|---|---:|---:|---:|
| Spin frequency `F0` | `260.8962080706956 Hz` | `260.8962080706892 Hz` | `260.89620807072(2) Hz` |
| Spin-down `F1` | `-1.586641e-15 Hz/s` | `-1.586641e-15 Hz/s` | `-1.5845(4)e-15 Hz/s` |
| Position (`RA`, `DEC`) | `16.3712656120h`, `-72.0736895020 deg` | `16.3712656120h`, `-72.0736895018 deg` | Ref. epoch + proper motion |
| 5-harmonic `H`-statistic | `231.39` | `231.63` | — |
| Sieve database size | `318,199` (`l = 0`) | `65,536` (`l = 1 -> 0`) | — |
| Sustained time per 80-photon trial | `90 - 300 s` | `~1.15 - 1.23 s` (`1.22 s` GPU sieve, `5.7 ms` GPU `H`-test, `0.55 s` prep overlapped) | — |
| Full 300-trial search (`95%` odds @ `p=1%`) | `7.5 - 25 CPU hr` | `~5.8 - 6.2 min` | — |

## 51-Target Prime High-Latitude Blind Survey (Colab L4, 18.4 yr Fermi-LAT)

Using `fermi-lattice-gpu` with blind survey settings (`--trials 300 --seed 1000 --db-size 65536 --hstat-n 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --h-thresh 75`, full mission `MJD [0, 1e9]`, per-target Gaussian positional prior `--sigma-pos` spanning `0.0266°–0.0600°` with `16/51` targets below `0.06°`), we scanned **51 unassociated pulsar-like high-latitude `FL16Y` sources** (`14,874 / 15,300` scored trials across `3.76 hr` wall time on a single NVIDIA L4; `426` trials saved by early stopping). Complete per-target results are published in [`results/prime51_results.jsonl`](results/prime51_results.jsonl) and [`results/prime51_targets.json`](results/prime51_targets.json). *(Note: the Colab sweep predated adding `h_thresh`/`hstat_n`/`mjd_min`/`mjd_max` and full-precision `p_vec`/harmonic export to the JSON writer; `src/fermi_lattice.cu` now writes full configuration metadata, `%.17g` parameters, per-harmonic sums, and the 80 winning subset indices into every JSON output.)*

- **2 clean blind lock-ons (`H >= 75`), `0` false lock-ons across the remaining 49 targets** (other-target maxima `H = 35.81–49.35`, median `40.37`):
  1. **`PSR J0534+5945` (`FL16Y J0533.7+5945` / `4FGL J0533.6+5945`) — Blind Gamma-Ray Pulsation Detection & 18.4-Year Sub-Arcsecond Timing Solution:** independently recovered in gamma rays at **time-to-first-detection trial `67 / 300`** (`64 s` on L4, `search H = 218.00`; raw lock-on `H5(2000) = 388.47`, 4D-refined **`H(2000) = 456.82`**). This source matches the FAST radio pulsar **PSR J0534+5945** discovered in `4FGL J0533.6+5945` by Tong Liu, Z. Pan, D. A. Smith et al. (10 Sep 2025, [ATel #17382](https://www.astronomerstelegram.org/?read=17382) / [ATel #17383](https://www.astronomerstelegram.org/?read=17383): `P = 191.496315(1) ms`, preliminary single-obs `Pdot = 2.0(4) × 10⁻¹⁵ s/s`), with no prior gamma-ray pulsation entry on the live SLAC Fermi-LAT Public List (updated 2026-11-18). Our 18.4-year phase-coherent gamma-ray ephemeris (`~3.032 billion` rotations) localizes the source to sub-arcsecond formal precision (`K=2` primary: `05:33:43.42, +59:47:37.5`) and measures `Pdot = 1.0994 × 10⁻¹⁵ s/s`. Illustratively extrapolating to FAST's 04 Mar 2025 detection date (`MJD 60738`) and applying an approximate first-order Earth-orbital correction from the `4FGL` center (`83.4175°, +59.7622°`) shifts our prediction from `191.496334 ms` → `191.496327 ms` (`+12.0 ns` remaining vs FAST's `1 ns` quoted uncertainty, as the ATel does not specify the radio reference epoch or barycentering coordinates) and apparent `Pdot` to `1.39 × 10⁻¹⁵ s/s` (within `~1.5σ` of ATel #17383). Confirming the exact radio epoch and coordinates with the FAST team is the key next step.
  2. **`PSR J1622-7204` (`FL16Y J1622.0-7204`) — Live Blind Positive Control:** independently rediscovered completely blind at **time-to-first-detection trial `107 / 300`** (`98.8 s` on L4, `search H = 116.71`, `F0 = 260.896208019 Hz`, `F1 = -1.586e-15 Hz/s`) using generic uniform blind priors on 18.4-yr live Fermi-LAT data.

### Tier 2 Expansion: 61 Additional GTI-Clean Targets (`4× RTX 5090` `sm_120`, `22.6 min`, `$0.93`)

Using the frozen GTI-clean pipeline (`FT1 per-file GTI ∩ FT2 DATA_QUAL==1 && LAT_CONFIG==1` + `(RUN_ID, EVENT_ID)` deduplication) and full metadata JSON logging (`--trials 300 --seed 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --h-thresh 75`, Gaussian positional prior `--sigma-pos` spanning `0.060°–0.100°`—a soft lattice prior, not a hard radius cut), we swept **61 additional unassociated `FL16Y` pulsar-like sources** (`18` mid-latitude `3° <= |b| < 10°` + `43` high-latitude `|b| >= 10°`, all `Variability_Index < 25`, excluding Prime 51, `3PC`, and the live Nov 2026 SLAC public pulsar list): `18,300` blind trials (`1` target on Colab T4, `60` targets across **`4× NVIDIA RTX 5090`** `sm_120` in **`22.64 min`** at **`287.0 ms/trial`** median sieve time and **`289.75 ms/trial`** measured median wall time / **`86.925 s` per 300-trial target**, `FP64_OPS = 0`). Complete per-target records are published in [`results/tier2_results.jsonl`](results/tier2_results.jsonl) and [`results/tier2_targets.json`](results/tier2_targets.json).

- **Two earlier recoveries in Prime 51 and zero additional threshold crossings (`H >= 75`) in Tier 2**, with Tier 2 held-out noise maxima `H = 36.98–50.25` (median `41.65`; `14/61` noise winners fall inside their catalog `r95` radius; combined `112`-target survey = `33,174` trials). Independent freezing and folding of the unseen lower-ranked `1,000` photons for all 61 winners peaked at `H5 = 13.59` (`J1904-5927`, matched or exceeded in `19.7%` of `8,192` random-phase Monte Carlo surveys). *(Note: the historical Tier 2 sweep ran with 48-bit `df64` phase scoring, which introduced up to `0.34` `H`-test drift on noise winners above `350 Hz`; upgrading to 72-bit `f72` per-term modulo-1 phase reduction cuts the worst-case discrepancy across all 61 saved Tier 2 winners up to `2,993 Hz` from `0.3412` to `0.000052` while keeping `FP64_OPS = 0`.)*

### Tier 3A and 3B · Full-Span Isolated-Pulsar Search (`4× RTX 5090`, `f72`, `14.1 min`, `$0.65`)

Thirty additional unassociated steady `FL16Y` targets (`8` Galactic Plane `|b| < 3°` + `22` mid-latitude `3° <= |b| < 10°`, excluding Prime 51, Tier 2, `3PC`, and the live `344`-entry SLAC public pulsar list) were prepared with frozen GTI-clean `scripts/prep_fermi_target.py` ([`results/tier3_targets.json`](results/tier3_targets.json), [`results/tier3_manifest.tsv`](results/tier3_manifest.tsv)). All eight Galactic Plane targets (`mean_w120 = 0.822–0.975`) and 14 of 22 mid-latitude targets passed the initial `mean_w120 >= 0.66` weight screen; the eight screened-out targets have no search result. Each Plane target was searched twice with different spin priors, and each eligible mid-latitude target once ([`results/tier3_results.jsonl`](results/tier3_results.jsonl); use `(tag, pass_name)` as the unique row key).

| Group | Sources | Prior widths `σ_f` (Hz), `σ_fdot` (Hz/s) | Trials | Best `H₅` range | Median best `H₅` |
|---|---:|---|---:|---:|---:|
| **3A Plane (Young)** | `8` | `50`, `5×10⁻¹⁴` | `2,400` | `36.88–45.99` | `40.01` |
| **3A Plane (MSP)** | `8` | `350`, `1×10⁻¹⁴` | `2,400` | `38.53–44.77` | `41.93` |
| **3B Mid (MSP)** | `14` | `350`, `1×10⁻¹⁴` | `4,200` | `37.76–45.94` | `40.46` |

No saved winner reached `H₅ >= 75` in `9,000` trials covering `22` distinct targets (cumulative campaign: **`134` distinct targets, `42,174` trials**). Across all `30` passes, independent CPU `f72` replay matched GPU `H₅` within **`max |ΔH| = 0.000033`** (rel `8.82×10⁻⁷`, up to `2,549.4 Hz`), median best `H₅` was `40.46`, and maximum unseen-1,000 `H₅` was `8.73`. This is a null result for the tested full-span priors, model, data selection, and trial budget without establishing a calibrated population upper limit.

#### Short-Window (`3.68 yr`) Galactic Plane Pilot, `ILT J003904.45+625711.4` Radio Follow-Up & Timing Calibration

To test whether strong young-pulsar spin-downs, cubic timing noise (`F₂`), or glitches broke 18.4-year coherence on the eight Galactic Plane targets, we added post-weight, pre-truncation TT windowing (`--window-mjd`, covered by [`scripts/test_fermi_window.py`](scripts/test_fermi_window.py)) and external counterpart positioning (`--override-pos`) to [`scripts/prep_fermi_target.py`](scripts/prep_fermi_target.py), rebuilt fresh 2,000-photon DE440s binaries for **Window W2** (`TT MJD [56026, 57370)`, Apr 2012 – Dec 2015, `8` Plane targets) and **Window W4** (`TT MJD [58714, 60058)`, Aug 2019 – Apr 2023, `6` Plane targets), and built dedicated binaries centered on the circularly polarized (`20.7%`) LOFAR pulsar candidate **`ILT J003904.45+625711.4`** (`9.76854167°, +62.95316667°`, `27.29"` from `FL16Y J0039.1+6257`; Sobey et al. 2022).

![Short-Window 3.68-yr Galactic Plane Calibration & Blind Search](results/pulsar_short_window_timing_4k.png)

- **Full-Span (`18.38 yr`) vs Short-Window (`3.68 yr` W2) Injection Calibration** ([`scripts/benchmark_short_window_timing.py`](scripts/benchmark_short_window_timing.py), [`results/short_window_timing_calibration.json`](results/short_window_timing_calibration.json); `16` runs on 13 distinct injected files, paired within each span, on real `J1704-4030` backgrounds in [`results/bench_backgrounds/`](results/bench_backgrounds/), `F₀ = 12.42 Hz`, `fp = 0.88`, `κ = 12`, `0` false locks, `max |ΔH| = 0.000335`):
  - **Full `18.4 yr` (`σ_fdot = 5×10⁻¹⁴`):** recovered **`3 / 6`** (`t = 1` on `F₁ = −5×10⁻¹⁴` and `−1.5×10⁻¹³`, `t = 174` on moderate `F₂ = 2.4×10⁻²⁵`), missing all three of `F₁ = −5×10⁻¹³`, strong cubic curvature `F₂ = 6×10⁻²⁵`, and midpoint glitch `ΔF = 1.48×10⁻⁸ Hz`.
  - **Short `3.68 yr` W2 (`σ_fdot = 5×10⁻¹⁴`):** recovered **`6 / 6`** (`t = 1` on `5/6`, `t = 12` on `F₁ = −5×10⁻¹³`; rescuing `F₂ = 6×10⁻²⁵` at `H = 2,035` and the midpoint glitch at `H = 1,553`).
  - **Short `3.68 yr` W2 Wide (`σ_fdot = 5×10⁻¹³`):** recovered **`4 / 4` at `trial 1`** up to **`|F₁| = 1.5×10⁻¹² Hz/s`** (`H = 1,956.5`, unseen `1,195.8`).
  - The full and W2 arms use different photons, realization seeds (994411 vs 994422) and search seeds (600000 vs 610000). Within W2, widening the prior on the same `F₁ = −5×10⁻¹³` file with the same seed moved recovery from trial 12 to trial 1. The curvature and glitch rows used the narrower prior only.
  - `p_best_quad` minimizes the weighted squared **unwrapped phase residual** on the top 1,000 photons. Scaling the time basis restores the intercept and gives `H₅ = 77.25` on the strong full-span curvature case. Even ignoring the cubic term and folding at the injected base parameters gives `H₅ = 171.64` on those photons. These truth-informed diagnostics do not measure blind search sensitivity.
- **Real-Sky Short-Window & Radio-Centered Blind Passes** ([`results/tier3_short_window_results.jsonl`](results/tier3_short_window_results.jsonl); `34` jobs, `10,200` blind `f72` trials across `4× RTX 5090`, `max |GPU_f72 − CPU_52digit| = 0.000043` up to `9,840.6 Hz`; use `(tag, window, pass_name)` as row key):
  - **W2 (`8` Plane targets × young `50 Hz / 5×10⁻¹³` + MSP `350 Hz / 10⁻¹⁴` = `16` jobs):** `0` locks (`best_H = 37.41–43.57`, median `38.63`).
  - **W4 (`6` Plane targets × `2` passes = `12` jobs):** `0` locks (`best_H = 36.80–45.65`, median `39.11`).
  - **Dedicated `ILT J003904.45+625711.4` radio-centered (`σ_pos = 0.003°` / `10.8"`, full + W4 + W2 = `6` jobs):** `0` locks (`best_H = 38.17–45.18`, median `39.00`).
  - The radio location centers a soft position prior. Its photon sets substantially overlap the catalog-centered sets. The maximum lower-1,000 `H₅` was `6.64` across the 34 jobs. The full campaign yielded two known pulsar detections and no other threshold crossings in **`52,374` trials**. The short-window result is a non-detection under the tested settings. A single injected profile on one field cannot establish a population exclusion, discriminate binary from isolated systems, or calibrate a survey false-alarm rate.

## Synthetic Pulsar Injection-and-Recovery Sensitivity Benchmark (`52` Cases × `300` Trials)

To calibrate end-to-end detection efficiency before running further blind sweeps, we injected synthetic gamma-ray pulsars via exact sub-period phase shifts (`|Δt| <= 0.5 / F0`, preserving real Fermi-LAT exposure gaps, GTI cadence, photon weights, and `S[2] = 0.5 * S[1]^2` geometry) into **4 real GTI-clean Tier 2 null backgrounds** spanning the survey weight range (`J1639-5146` `w2=735`, `J1814+3134` `w2=438`, `J1526-3810` `w2=154`, `J0131-5347` `w2=116`—committed in [`results/bench_backgrounds/`](results/bench_backgrounds/) for full reproducibility) and ran the exact production `300`-trial search (`--heldout --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06 --h-thresh 75`, `f72` `FP64_OPS = 0`) across `4× RTX 5090` (`733.7 s` total; complete per-case outputs with `p_f72`, `best_subset`, and per-harmonic sums committed in [`results/injection_recovery_benchmark.json`](results/injection_recovery_benchmark.json)).

![Synthetic Pulsar Injection-and-Recovery Benchmark](results/pulsar_injection_benchmark_4k.png)

| Sweep / Axis | Cases | Recovered (`Fund` + `2·F₀`) | Key Empirical Calibration Finding |
|---|---:|---:|---|
| **A. Pulsed Fraction × Weight** | `20` | `6 / 20` (`6 + 0`) | Razor-sharp purity cliff at **`~75–80 / 120` pulsed photons in top-120 pool** (`mean_w120 × f_p ≈ 0.65`): `0/14` below `68/120` (even up to `H_true = 1,429`), **`6/6`** at `>= 80/120` across all 4 backgrounds (`t = 1–211`) |
| **B. Spin Frequency (`7–987 Hz`)** | `7` | **`7 / 7`** (`6 + 1`) | **100% recovery** up to `987.3 Hz` (`2.8× σ_f`), with **`|GPU_f72 − CPU_52digit| <= 0.00017`** (`0.00001` at `987.3 Hz`) |
| **C. Spin-Down (`10⁻¹⁶–3×10⁻¹³`)** | `7` | `3 / 7` (`1 + 2`) | **Sharp horizon at `|F1| ≈ 1–3 × 10⁻¹⁴ Hz/s`:** `3/3` recovered for `|F1| <= 1e-14` (`1× σ_fdot`), `0/4` for `|F1| >= 3e-14` |
| **D. Sky Offset (`0.0'–9.0'`)** | `7` | **`6 / 7`** (`5 + 1`) | Recovers out to `9.0'` (`2.5× σ_pos`, far beyond typical `FL16Y` `r95 = 1'–3.6'`); only `7.2'` missed |
| **E. Pulse Morphology** | `7` | `4 / 7` (`3 + 1`) | Recovers sharp/medium single peaks (`κ = 8–18`, `3/3`) and narrow two-pole profiles via **`2·F₀` harmonic lock-on** (`t = 18`); misses broad profiles (`κ = 3`, `double_broad`) |
| **F. Unmodified Null Controls** | `4` | `0 / 4` false locks | **`0/52` false lock-ons overall** (null maxima `H = 37.4–44.7`, unseen `1.3–2.4`) |
| **Overall Accuracy & Precision** | `52` | **`26 / 48` inj · `0 / 4` null** | Blind fundamental accuracy: median `|ΔF0| = 7.1 × 10⁻¹¹ Hz`, median sky error `0.06"` · **Max `|GPU_f72 − CPU_52digit| = 0.000478`** across all 52 cases (`H` up to `2,430`) |

*Takeaway for interpreting Tier 2 & designing Tier 3:* Independent counterfactual replay shows **18/22 missed injections would have cleared `H = 75` on every reconstructed trial at their true timing** (up to `H > 1,200`, `16/22` mathematically for *every* possible 80-of-120 exclusion). The archived winners alone cannot identify the loss stage. Moreover, scaling all 5 unwrapped `p_f72` coefficients by `1/2` before modulo-1 reduction retrospectively resolved **5/5** doubled spins while preserving **21/21** fundamentals (`26/26` confirmed by the unseen 1,000 photons). Because `18/61` Tier 2 sources have weaker mean top-120 weights than our weakest benchmark field (`J0131-5347`), and real `PSR J0534+5945` (`|F1| = 2.998e-14 Hz/s`) proves spin-down sensitivity couples to frequency and pulsed fraction, we ran a paired follow-up calibration below before spending compute on Tier 3.

### Paired Follow-Up Calibration, Matched-Seed Crossover & Odd-Harmonic Spin-ID

Using [`scripts/benchmark_paired_calibration.py`](scripts/benchmark_paired_calibration.py) on `4× RTX 5090` (`601.8 s`, `FP64_OPS = 0`, `0/52` off-target locks, max `|GPU_f72 − CPU_52digit| = 0.000446`; full auditable JSON in [`results/paired_calibration_benchmark.json`](results/paired_calibration_benchmark.json)) plus the 8-job matched-seed crossover ([`results/exp4_controls_crossover.json`](results/exp4_controls_crossover.json), `240.2 s`, `max |ΔH| = 0.00006`), we directly tested all four open questions from the first benchmark:

![Paired Controlled Calibration & Matched-Seed Crossover](results/pulsar_paired_calibration_4k.png)

| Experiment | Cases | Recovered | Key Finding |
|---|---:|---:|---|
| **Exp 1. Filling `69–79` Gap + Weak Tail** | `24` | `10 / 24` (`8 + 2×2F₀`) | Added `14` draws inside `69–79` (`5/14` hits in `69–79`; `0/5` at `≤ 69`, **`5/13` at `70–79`** down to `p120 = 70`, `5/6` at `≥ 80`; counts `74, 75, 79` remain unsampled) plus weaker Tier 2 tail field `J1254-4517` (`w₂ = 80`, `mean w₁₂₀ = 0.662`, recovered at `p120 = 77`, `t = 29`, `H = 91.50`; note its lower-1,000 `w₂ = 2.06` yields `unseen H = 1.76`, providing minimal independent confirmation). |
| **Exp 2. Paired Fixed-Realization Spin-Down** | `18` | `15 / 18` (`14 + 1×2F₀`) | Holding sky, `F₀`, `φ₀`, pulse membership, template draws, and search seeds identical across `|F₁| = 1e-15..1e-13` (3 blocks sharing 2 distinct pulse realizations on `J1814+3134`): **`15/15` recovered through `|F₁| ≤ 5 × 10⁻¹⁴ Hz/s`** (`5× σ_fdot`) on both slow `J0534`-like (`5.2 Hz`) and fast MSP (`214 Hz`) rows, **`0/3` at `1e-13`** (despite true `H ≥ 1,087–1,623` on every trial). Reconciles real `PSR J0534+5945` (`|F₁| = 3.0e-14`) without claiming a population-wide cutoff. |
| **Exp 3. Prospective `F₀/2` Spin-ID & `0.48` Limit** | `6` | `6 / 6` (`4/4` asym exact) | Pre-registered `H₅(F₀/2) > H₅(F₀)` on the same 920 photons resolved **`4/4`** single-peak and asymmetric two-pole (`sep = 0.43, 0.45`) profiles (`0` false halvings), while near-symmetric (`sep = 0.48`, `52/48`) and exact-symmetric (`sep = 0.50`, `50/50`) stayed at `2·F₀`. Idealized 4,096-draw simulation shows `H₅` drops sharply from `98.7%` (`sep = 0.46`) → `72.2%` (`0.47`) → **`14.2%` (`0.48`)** in the tested two-peak model. The **covariance-whitened odd-harmonic test (`T²_odd`, `m = 1, 3, 5`, asymptotic `χ²_6`, [`scripts/test_odd_harmonic_spin_id.py`](scripts/test_odd_harmonic_spin_id.py) / [`results/odd_harmonic_spin_id_sim.csv`](results/odd_harmonic_spin_id_sim.csv))** gave `4/4,096` false halvings at nominal `10⁻³` and `0/4,096` at `10⁻⁴` in the fixed single-peak control. At the former cutoff, it raised recovery at `sep = 0.47` to **`96.2%`** and `sep = 0.48` to **`47.1%`** (`T²_odd = 19.52`, nominal `p = 0.0034` on the scoring 920 of the `0.48` case, above the `0.001` cutoff). |
| **Exp 4. Matched-Seed `2×2` Crossover** | `4 + 8` | Matched outcomes | Completing all 4 arms across both original (`36k/37k/8k/50k`) and new (`101k–104k`) seeds on byte-identical inputs gave two useful contrasts. Widening **`σ_fdot = 5e-14`** on `|F₁| = 6e-14` gave **`2/2` hits at `t = 70` and `t = 249`, versus `0/2` baseline hits**, whereas the broad-peak (`κ = 3`) hit at `DB = 262k` tracked the seed in this test (baseline `DB = 65k` locked on at the exact same trial `t = 33, H = 295.1` on seed `104k`, while both `DB = 65k` and `DB = 262k` missed on seed `50k`). The `3e-14` and mid-latitude 60% cases each had zero hits in four arms. The paired and crossover builds have different executable hashes. |

**Checking a saved spin candidate.** Run `python3 scripts/check_odd_spin.py --case-id E3_prosp_2pk_nearsym_048 --draws 1048576` with NumPy and SciPy. It reports fixed-model conditional sign-flip tails for the scoring and lower-ranked samples and their exploratory union. The lower ranks cannot serve as an independent confirmation if used in the decision. Calibration assumes independent fair cycle parities under the null. The statistic tests alternating-cycle asymmetry, and a weak result can leave the physical spin unresolved.

### Prospective blind odd-harmonic spin identification

The [36-case design](scripts/benchmark_prospective_odd_spin.py) uses four background fields and several pulse widths. The [archived run](results/prospective_odd_spin_benchmark.json) on four RTX 5090s took 305.8 s. It produced 29 locks, all at the injected frequency or twice that frequency. The maximum GPU–CPU H difference was 0.000206. All 36 cases contain signals. The single-peak and symmetric controls test spin assignment, and a separate blank-field benchmark would be needed to measure the search false-alarm rate.

For each winning trial the 2,000 photons partition into four disjoint groups. The discovery and primary scores share 920 photons. Ranks below start at 1.

- The winning trial uses 80 photons from the top 120 for candidate generation. The other 920 of the top 1,000 supply its discovery score (`H₅ ≥ 75`).
- The primary spin test adds ranks 1001, 1003, …, 1999 to those 920. It halves the reported frequency if `sign_mc_p < 0.001` on those 1,420 photons. The Monte Carlo test uses 262,144 sign draws conditional on fixed doubled phases and weights, assuming independent fair half-cycle signs.
- The remaining 500 photons at ranks 1002, 1004, …, 2000 enter neither decision. Their `H₅` measures periodicity. Their odd-harmonic p-value separately tests for differences between alternating pulses.

Among the 29 locks the median absolute frequency error was `3.38×10⁻¹¹ Hz` and the phase RMS had median `0.0125 cycles` **after choosing the harmonic using injection truth**. Median sky error was `0.047″`. With the actual primary choices, 21 of 26 identifiable locks yielded the injected frequency. The five others stayed at twice that frequency. Including missed searches gives 21 of 32 identifiable injections. Exactly symmetric profiles are tabulated separately.

![Prospective Blind End-to-End Odd-Harmonic Spin-ID Validation](results/pulsar_prospective_odd_spin_4k.png)

| Injection group | Locked | `H₅ (920)` | `H₅ (1420)` | `T²_odd (920)` | **Primary `T²_odd (1420)`** |
|---|---:|---:|---:|---:|---:|
| **A. Single-Peak Controls** (`4` bgs × `κ = 6, 14, 25`; `10` locked at `1×`, `1` at `2·F₀`) | `11 / 12` | `11 / 11` | `11 / 11` | `11 / 11` | **`11 / 11`** (`0/10` false halvings; `1/1` `2·F₀` rescued) |
| **B–C1. Asymmetric / Transition Two-Pole** (`sep = 0.45, 0.47`) | `5 / 8` | `5 / 5` | `5 / 5` | `5 / 5` | **`5 / 5`** |
| **C2. Near-Symmetric Two-Pole** (`sep = 0.48`, `52/48`, `κ = 8, 14, 25`) | `6 / 8` | `2 / 6` | `2 / 6` | `3 / 6` | **`4 / 6`** (`P_048_J1639_k14` crossed the threshold with pooling at `p = 0.0045 → 0.00014`) |
| **D. Extreme Near-Symmetric** (`sep = 0.49`, `52/48`, `κ = 14, 25`) | `4 / 4` | `0 / 4` | `0 / 4` | `1 / 4` | **`1 / 4`** (`P_049_J1639_k25`: `p1420 < 4×10⁻⁶`, `confirm500 H₅ = 420.5`) |
| **E. Exact-Symmetric Null Controls** (`sep = 0.50`, `50/50`) — *spurious flags* | `3 / 4` | `0 / 3` | `0 / 3` | `0 / 3` | **`0 / 3`** (`p1420 = 0.166, 0.386, 0.664`) |
| **Total Asymmetric Two-Pole (`B–D`, `sep = 0.45..0.49`)** | **`15`** | `7 / 15` | `7 / 15` | `9 / 15` | **`10 / 15`** (4 gains and 1 loss versus pooled `H₅`) |

**What the 500 reserved photons show.** On asymmetric double peaks, the pooled rules agreed on six correct spins and four unresolved doubles. The odd test alone resolved four, and `H₅` alone resolved `P_048_J1814_k8`. Counting the five missed searches gives 10/20 versus 7/20. On the four odd-only hits, the injection truth verifies the primary spin. Even harmonics let a strong doubled signal produce a high `H₅` at half the reported frequency too. None of these four reserved samples independently crossed the primary odd-test cutoff of 0.001. This comparison is diagnostic. The original protocol specified no second decision threshold.

| Odd-only hit | `H₅` at injected spin, 500 | `H₅` at doubled spin, 500 | Odd p, 500 |
|---|---:|---:|---:|
| `P_048_J1639_k14` | 222.1 | 234.2 | 0.34968 |
| `P_048_J1639_k25` | 408.3 | 465.9 | 0.00190 |
| `P_048_J1814_k25` | 212.0 | 247.3 | 0.02254 |
| `P_049_J1639_k25` | 420.5 | 503.4 | 0.06206 |

**Fixed-timing simulations at a target false-halving rate of 0.10%.** The [calibration table](results/odd_spin_matched_fpr_sim.csv) covers two fields and three widths with 16,384 draws per condition. At each field and width, each statistic uses the larger empirical 99.9th percentile of the single-peak and symmetric nulls. The higher in-sample null rate is therefore 17/16,384 by construction. These experiments use known timing, omit the 80 highest weights, and apply fitted statistic thresholds. The blind experiment uses a trial-specific exclusion and a conditional Monte Carlo p-value.

With a zero `ΔH₅` threshold, the symmetric null flags at 4.40% and 1.83% for `κ = 8` on J1814 and J1639 respectively. With calibrated thresholds the pooled `ΔH₅` cutoffs range from −292.7 to +14.0 and the pooled `T²_odd` cutoffs from 21.9 to 22.9. In separate alternative draws at separation 0.48, the pooled odd test wins in 6/6 cells. At `κ = 25` its recovery is 96.7% versus 35.4% on J1814 and about 100% versus 60.0% on J1639. At 0.49 on J1639 with `κ = 25` the comparison is 54.5% versus 2.2%, while on the broadest `κ = 8`, `0.49` profiles the odd-test advantage disappears (`1.9% vs 2.2%` on J1814 and `4.9% vs 5.1%` on J1639).

Reproduce the saved decision counts with `python3 scripts/check_prospective_summary.py`. Regenerate the figure with `python3 scripts/plot_prospective_odd_spin_4k.py`.

### Prospective 2-Stage Blind Validation: Frozen `T²_odd` + 1-DOF Directional Holdout Confirmation (`v2`)

To test whether the 500 reserved photons (`confirm_odd500`) can independently confirm alternating-pulse asymmetry at higher power than the 6-DOF omnibus test, we froze a **two-stage pipeline** in [`scripts/check_directional_spin.py`](scripts/check_directional_spin.py) and [`scripts/benchmark_prospective_directional.py`](scripts/benchmark_prospective_directional.py) prior to running **`48` brand-new blind GPU injections** on `4× RTX 5090` (`228.2 s`, `FP64_OPS = 0`, `45/48` on-target locks, `0` unrelated locks, `max |GPU_f72 − CPU_52digit| = 0.000239`; full archive in [`results/prospective_directional_v2_benchmark.json`](results/prospective_directional_v2_benchmark.json)):

- **Stage 1 (unchanged primary spin-ID):** Rank-aware `T²_odd` on `pooled1420` (`262,144` Rademacher draws, primary halving iff `sign_mc_p < 0.001`).
- **Stage 2 (frozen 1-DOF directional holdout confirmation, applied blindly to every Stage-1 primary halving without peeking at truth):** Using the single frozen winning 3-limb `p_f72` timing model and shared phase origin (`divisor = 2`, before wrapping; reserved events never enter discovery, Stage 1, or timing refinement), fit `β = (X_1420ᵀ X_1420)⁺ X_1420ᵀ 1` on `pooled1420`, project `confirm_odd500` onto `v = X_500 β / ‖X_500 β‖₂`, and test `Z = ∑ v_i` one-sided via `262,144` Rademacher flips (`dir_p < 0.001` per-candidate + Holm–Bonferroni across all Stage-1 halvings), paired head-to-head against the 6-DOF omnibus `confirm_odd500` test.

![Prospective 2-Stage Blind GPU Validation: T²_odd Spin-ID + 1-DOF Directional Holdout Confirmation](results/pulsar_prospective_directional_v2_4k.png)

| Blind Arm (`48` fresh injections; median `\|ΔF₀\| = 3.04×10⁻¹¹ Hz` truth-harmonic / `3.85×10⁻¹¹ Hz` primary, sky `0.037"`) | No Lock | Locked Unhalved | Stage 1 `H₅ (1420)` | **Stage 1 `T²_odd (1420)`** | Stage 2 Omni `<.001` (`Holm<.05`) | **Stage 2 Dir `<.001` (`Holm<.05`)** |
|---|---:|---:|---:|---:|---:|---:|
| **A. 1-Peak Controls** (`4` bgs × `κ = 8, 14, 25`; `9` at `1×`, `2` at `2·F₀`) | `1` | `9` | `11 / 11` | **`11 / 11`** (`0/9` false hlv; `2/2` `2F₀` rescued) | `0 / 2` (`1`) | **`1 / 2` (`1`)** |
| **B. Asymmetric Two-Pole** (`sep = 0.45`, `55/45`) | `1` | `0` | `3 / 3` | **`3 / 3`** | `2 / 3` (`2`) | **`3 / 3` (`3`)** |
| **C1. Transition Two-Pole** (`sep = 0.47`, `52/48`) | `0` | `0` | `3 / 4` | **`4 / 4`** | `1 / 4` (`2`) | **`3 / 4` (`4`)** |
| **C2. Near-Symmetric Two-Pole** (`sep = 0.48`, `52/48`, `J1639/J1814`) | `0` | `3` | `3 / 16` | **`13 / 16`** | `2 / 13` (`2`) | **`4 / 13` (`6`)** |
| **D. Extreme Near-Symmetric** (`sep = 0.49`, `52/48`, `J1639/J1814`) | `0` | `4` | `0 / 6` | **`2 / 6`** | `0 / 2` (`0`) | **`0 / 2` (`0`)** |
| **E. Exact-Symmetric Null Controls** (`sep = 0.50`, `50/50`) — *spurious* | `1` | `5` | `0 / 5` | **`0 / 5`** | `0 / 0` (`0`) | **`0 / 0` (`0`)** |
| **Paired Totals** (`29` asym locks; **`24` Stage-1 primary halvings**) | **`3`** | **`21`** | `9 / 29` | **`22 / 29`** (**`13–0`** vs `H₅`) | `5 / 24` (`7`) | **`11 / 24` (`14`)** (**`6–0` / `7–0`** vs Omni) |

- **Strict 4-category blind totals (`48` cases):** `3` `no_lock`, `21` `locked_unhalved` (`9` kept 1-peak fundamentals, `5` unresolved exact-`0.50` controls, `7` unresolved `0.48–0.49` doubles), `13` `primary_halved_unconfirmed` (all `13` true halvings per injection truth), and **`11` `independently_supported_spin`** (all `11` true halvings, passing both `dir_p < 0.001` and `dir_p_holm < 0.01`, vs `3/24` for omnibus at `Holm < 0.01` — **`8–0` paired gain**).
- **Blind null controls (`14` locked non-halved: `9` single-peak `1×` + `5` exact-`0.50`):** `0/14` Stage-1 false/spurious halvings, and `0/14` exploratory `confirm_odd500` directional flags at `< 0.001` (`min dir_p = 0.0488`, `median = 0.388`). All 48 cases contain injected signals, so these counts calibrate spin identification rather than blank-sky search false-alarm rate.
- The two holdout tests agreed on 5 confirmations and 13 non-confirmations at the per-candidate cutoff. Six more passed only the directional test. Four of 16 injections at separation 0.48 received directional support, all on J1639-5146. Neither 0.49 halving received support. The original decision for `D2_049_J1814_k25_r1` is Monte Carlo sensitive (258/262145 with the plus-one correction). The primary counts retain the original draws.
- Reproduce all v2 counts and Holm adjustments with `python3 scripts/check_prospective_v2_summary.py`, run invariant unit tests with `python3 scripts/check_directional_spin.py --self-test`, and regenerate the plate with `python3 scripts/plot_prospective_directional_v2_4k.py`.

![PSR J0534+5945 / 4FGL J0533.6+5945 Blind Gamma-Ray Discovery & Verification](results/J0533_5945_verification_4k.png)

### Gamma-Ray Timing Ephemeris & Verification (`PSR J0534+5945` / `4FGL J0533.6+5945`)

Prepared barycentered photon binary ([`results/J0533+5945_bary.bin`](results/J0533+5945_bary.bin), `110 KB`; audited against raw FT1/FT2: `2,000 / 2,000` unique `(RUN_ID, EVENT_ID)` events with `0` duplicates, `2,000 / 2,000` inside the FT1 `GTI` extension, and `1,995 / 2,000` passing FT2 `(DATA_QUAL == 1) && (LAT_CONFIG == 1)`—none of those 5 rows `[716, 1855, 1906, 1910, 1913]` were in the top-120 candidate-generation pool, and removing them gives `H(1,995) = 456.18` fixed / `456.22` (`m=20`) or `456.29` (`m=9`), blind `H5(1,995) = 389.16`, unseen `H5(999) = 72.56`; `scripts/prep_fermi_target.py` now enforces per-file FT1 `GTI` union + FT2 `(DATA_QUAL == 1 && LAT_CONFIG == 1)` intersection + `(RUN_ID, EVENT_ID)` deduplication, covered by `scripts/test_fermi_gti.py`), full-precision timing JSON ([`results/J0533+5945_timing_fit.json`](results/J0533+5945_timing_fit.json)), standalone primary `K = 2` TEMPO2/PINT `.par` ephemeris ([`results/J0534_K2_gamma.par`](results/J0534_K2_gamma.par)), and standalone verification + `.par` refolding scripts ([`scripts/verify_j0533_pulsar.py`](scripts/verify_j0533_pulsar.py), [`scripts/check_j0534_par.py`](scripts/check_j0534_par.py)) are committed for direct independent recalculation.

*Note on `H`-test harmonic cusps vs. multi-start unbinned Poisson likelihood:* Maximizing the upper envelope `max_m H_m` (`m = 1..20`) produces two competing local maxima `~1.39"` apart (`m = 20` at `RA = 83.43092°, DEC = +59.79412°` vs `m = 9` at `RA = 83.43111°, DEC = +59.79374°`; `H = 456.82` vs `456.80` on 2,000 photons, flipping to `456.22` vs `456.29` on 1,995 photons). Fitting a smooth **unbinned photon-level Poisson log-likelihood** (`∑ log[1 - w_i + w_i f(φ_i)]` using wrapped `K = 2` and `K = 3` von Mises templates across 64 randomized timing+template starts with analytic gradients and box bounds) substantially narrows the astrometric ambiguity without claiming global uniqueness: the best-fitting `K = 2` (`logL = 210.0624`, best BIC `-344.12`) and `K = 3` (`logL = 220.3787`, best AIC `-414.76`, adding a narrow `~4.62 ms` FWHM / 6.0% component at phase `0.3643`) models agree to **`0.33"`** on the sky in the `m = 9` neighborhood. Because `K = 2` wins BIC (`ΔBIC = 2.17`) and retrospective 8-block temporal cross-validation (`6/8` blocks, combined predictive `logL = 176.26` vs `167.55`), **`K = 2` is retained as the primary ephemeris** and `K = 3` as an alternative pulse morphology. Inverse-Hessian uncertainties below are local, model-dependent estimates conditional on photon weights and `K`; independent radio astrometry from FAST remains the decisive external position test.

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

## Build & Run

```bash
# Clean build, FP64_OPS = 0 SASS audit, and compute-sanitizer memcheck
bash verify_repro.sh

# Independently verify PSR J0534+5945 (4FGL J0533.6+5945) timing fit, export primary K=2 .par, and refold-check it
python3 scripts/verify_j0533_pulsar.py --out-par results/J0534_K2_gamma.par
python3 scripts/check_j0534_par.py --par results/J0534_K2_gamma.par

# Single-trial verification on a prepared barycentered photon binary
./fermi-lattice-gpu --input results/J0533+5945_bary.bin --trials 300 --seed 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06
```

## License

MIT — see [LICENSE](LICENSE).
