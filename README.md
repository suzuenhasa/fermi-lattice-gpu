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

### Prospective Blind End-to-End Odd-Harmonic Spin-ID Validation (Disjoint 3-Way Split)

To test the frozen `T²_odd` rule prospectively under **real blind search timing error**, multiple real backgrounds (`J1639-5146`, `J1814+3134`, `J1526-3810`, `J0131-5347`), and multiple pulse widths (`κ = 6/8, 14, 25`) *without* sacrificing independent confirmation, we pre-registered a **disjoint 3-way stratified photon partition** in [`scripts/benchmark_prospective_odd_spin.py`](scripts/benchmark_prospective_odd_spin.py) (`36` fresh blind GPU cases on `4× RTX 5090`, `305.8 s`, `FP64_OPS = 0`, `29/36` locked, `0/36` false locks, `max |GPU_f72 − CPU_52digit| = 0.000206`; full JSON in [`results/prospective_odd_spin_benchmark.json`](results/prospective_odd_spin_benchmark.json)):

- **Discovery (`scoring920`):** Ranks `#1..#1,000` minus the `80` lattice-excluded pool photons (standard `--heldout`, `H₅ ≥ 75`).
- **Pre-registered primary spin-ID split (`pooled1420`):** `scoring920 ∪ lower_even500` (even-ranked lower photons `#1001, #1003, ..., #1999`). Halves spin iff exact conditional sign-flip **`sign_mc_p < 0.001`** (`262,144` Rademacher draws via `scripts/check_odd_spin.py`).
- **Strictly untouched independent confirmation split (`confirm_odd500`):** Odd-ranked lower photons (`#1002, #1004, ..., #2000`), never seen by discovery or primary spin-ID.

![Prospective Blind End-to-End Odd-Harmonic Spin-ID Validation](results/pulsar_prospective_odd_spin_4k.png)

| Blind Arm (`36` fresh injections; median blind `\|ΔF₀\| = 3.38×10⁻¹¹ Hz`, sky `0.047"`, phase RMS `0.0125 cyc`) | Locked | `H₅ (920)` | `H₅ (1420)` | `T²_odd (920)` | **Primary `T²_odd (1420)`** |
|---|---:|---:|---:|---:|---:|
| **A. Single-Peak Controls** (`4` bgs × `κ = 6, 14, 25`; `10` locked at `1×`, `1` at `2·F₀`) | `11 / 12` | `11 / 11` | `11 / 11` | `11 / 11` | **`11 / 11`** (`0/10` false halvings; `1/1` `2·F₀` rescued) |
| **B–C1. Asymmetric / Transition Two-Pole** (`sep = 0.45, 0.47`) | `5 / 8` | `5 / 5` | `5 / 5` | `5 / 5` | **`5 / 5`** |
| **C2. Near-Symmetric Two-Pole** (`sep = 0.48`, `52/48`, `κ = 8, 14, 25`) | `6 / 8` | `2 / 6` | `2 / 6` | `3 / 6` | **`4 / 6`** (`P_048_J1639_k14` rescued solely by pooling: `p = 0.0045 → 0.00014`) |
| **D. Extreme Near-Symmetric** (`sep = 0.49`, `52/48`, `κ = 14, 25`) | `4 / 4` | `0 / 4` | `0 / 4` | `1 / 4` | **`1 / 4`** (`P_049_J1639_k25`: `p1420 < 4×10⁻⁶`, `confirm500 H₅ = 420.5`) |
| **E. Exact-Symmetric Null Controls** (`sep = 0.50`, `50/50`) — *spurious flags* | `3 / 4` | `0 / 3` | `0 / 3` | `0 / 3` | **`0 / 3`** (`p1420 = 0.166, 0.386, 0.664`) |
| **Total Asymmetric Two-Pole (`B–D`, `sep = 0.45..0.49`)** | **`15`** | `7 / 15` | `7 / 15` | `9 / 15` | **`10 / 15`** (all `4` sharp `0.48–0.49` `T²_odd`-only rescues confirmed at `H₅ = 212–421` on untouched `confirm_odd500`) |

*Composite-null equal-FPR fixed-timing calibration ([`results/odd_spin_matched_fpr_sim.csv`](results/odd_spin_matched_fpr_sim.csv), `30 × 16,384 = 491,520` draws across `J1814+3134` and `J1639-5146` at `κ = 8, 14, 25`):* Nominal `ΔH₅ > 0` is **non-pivotal** across pulse width — inflating to **`4.40%`** (`J1814`, `κ = 8`) and **`1.83%`** (`J1639`, `κ = 8`) spurious halvings on exact-symmetric `0.50` double peaks while collapsing to **`0.0%`** power on sharp `κ = 25` `0.48` profiles. Matching both rules at equal **`0.10%` composite-null FPR** (`max(q₀.₉₉₉(1pk), q₀.₉₉₉(0.50))`) requires an oracle `ΔH₅` threshold spanning **`−292.7` to `+14.0`**, yet `T²_odd (1420)` maintains a nearly pivotal threshold **`[21.9, 22.9]`** (`χ²₆(0.999) = 22.46`) and outperforms oracle-matched `ΔH₅ (1420)` in **6/6** `(background, κ)` cells at `sep = 0.48` (e.g., `96.7% vs 35.4%` on `J1814 κ = 25`; `100.0% vs 60.0%` on `J1639 κ = 25`; and `54.5% vs 2.2%` at `sep = 0.49` on `J1639 κ = 25`).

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
