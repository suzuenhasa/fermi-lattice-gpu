## Warning: work in progress, very earlyyyyy

# fermi-lattice-gpu

Pure-CUDA Tensor-Core implementation of lattice-based blind gamma-ray pulsar search in Fermi-LAT photon arrival times (following Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen, *Phys. Rev. Lett.* 137, 211201, 2026 / [arXiv:2611.26425](https://arxiv.org/abs/2611.26425)).

## Method

- **Exact `__float128` QR & 2-Stage LLL/BKZ Basis Preparation (`src/lattice_prep.cpp`):** Builds the `(n + 5) x 5` spin-down/astrometry design block `W = [S, eta]` for an `n = 80` photon subset, extracts the exact Cholesky lattice generator `L` and parameter map `fit_matrix` via `__float128` Householder QR without squaring the condition number, then applies 2-stage LLL (`delta = 0.75 -> 0.99`) and Schnorr-Euchner `BKZ-24` tracking exact unimodular `U` (`k = x * U`) and `UF = U * fit_matrix` (`p = x * UF`).
- **Dual-Tensor-Core `BGJ1` + Fused `3-Sieve` Pump-Up (`src/gpu_sieve.cuh`):** Runs progressively on GPU from projected sublattice `l = 42` down to `l = 1` (`dim = 79`), automatically eliminating ~`10x` duplicate `k + c * 1` shifts caused by the constant-phase vector (`||b_0|| = 0.10`), followed by a single Babai lift `l = 1 -> 0`. Uses `cublasGemmEx` (`CUDA_R_16F x CUDA_R_16F -> CUDA_R_16F`, `FP32` accumulation) with vectorized `half2` spherical-cap bucketing, an in-SMEM Turing `WMMA` (`16x16x16`) Tensor-Core kernel evaluating both 2-reductions (`u_a - u_b`) and center-anchored 3-reductions (`u_a + u_b - c`) at 2x occupancy (zero SMEM bank conflicts, stride `88`), incremental `yunit` normalization, race-free staged hash deduplication, and background-overlapped CPU basis prep (`FP64_OPS = 0` in SASS).
- **Pure-CUDA `df64` Weighted `H`-Statistic (`src/gpu_htest.cuh`, `src/df64.cuh`):** Filters monotonic rotation-count vectors (`k = x * U`), recovers `[phi0, F0, F1, F0*dRA, F0*dDEC]` in `FP32 Hi-Lo` (`df64`, ~48-bit mantissa), and evaluates the 5-harmonic weighted `H`-statistic across the top `1,000` photons (`~5.5 ms` for `65k` candidates, `FP64_OPS = 0` in SASS).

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

Using `fermi-lattice-gpu` with uniform blind survey parameters (`--trials 300 --seed 1000 --db-size 65536 --hstat-n 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06 --h-thresh 75`, full mission `MJD [0, 1e9]`), we scanned **51 unassociated pulsar-like high-latitude `FL16Y` sources** (`14,874 / 15,300` scored trials across `3.76 hr` wall time on a single NVIDIA L4; `426` trials saved by early stopping). Complete per-target results are published in [`results/prime51_results.jsonl`](results/prime51_results.jsonl) and [`results/prime51_targets.json`](results/prime51_targets.json). *(Note: the Colab sweep predated adding `h_thresh`/`hstat_n`/`mjd_min`/`mjd_max` to the JSON exporter; `src/fermi_lattice.cu` now writes all search settings and the 80 winning subset indices into every JSON output.)*

- **2 clean blind lock-ons (`H >= 75`), `0` false lock-ons across the remaining 49 targets** (other-target maxima `H = 35.81–49.35`, median `40.37`):
  1. **`PSR J0534+5945` (`FL16Y J0533.7+5945` / `4FGL J0533.6+5945`) — Blind Gamma-Ray Pulsation Detection & 18.4-Year Sub-Arcsecond Timing Solution:** independently recovered in gamma rays at **time-to-first-detection trial `67 / 300`** (`64 s` on L4, `search H = 218.00`; raw lock-on `H5(2000) = 388.47`, 4D-refined **`H(2000) = 456.82`**). This source matches the FAST radio pulsar **PSR J0534+5945** discovered in `4FGL J0533.6+5945` by Tong Liu, Z. Pan, D. A. Smith et al. (10 Sep 2025, [ATel #17382](https://www.astronomerstelegram.org/?read=17382) / [ATel #17383](https://www.astronomerstelegram.org/?read=17383): `P = 191.496315(1) ms`, preliminary single-obs `Pdot = 2.0(4) × 10⁻¹⁵ s/s`), with no prior gamma-ray pulsation entry on the live SLAC Fermi-LAT Public List (updated 2026-11-18). Our 18.4-year phase-coherent gamma-ray ephemeris (`~3.032 billion` rotations) localizes the source to sub-arcsecond precision (`05:33:43.42, +59:47:38.8`) and measures `Pdot = 1.0994 × 10⁻¹⁵ s/s`. Illustratively extrapolating to FAST's 04 Mar 2025 detection date (`MJD 60738`) and applying an approximate first-order Earth-orbital correction from the `4FGL` center (`83.4175°, +59.7622°`) shifts our prediction from `191.496334 ms` → `191.496327 ms` (`+12.0 ns` remaining vs FAST's `1 ns` quoted uncertainty, as the ATel does not specify the radio reference epoch or barycentering coordinates) and apparent `Pdot` to `1.39 × 10⁻¹⁵ s/s` (within `~1.5σ` of ATel #17383). Confirming the exact radio epoch and coordinates with the FAST team is the key next step.
  2. **`PSR J1622-7204` (`FL16Y J1622.0-7204`) — Live Blind Positive Control:** independently rediscovered completely blind at **time-to-first-detection trial `107 / 300`** (`98.8 s` on L4, `search H = 116.71`, `F0 = 260.896208019 Hz`, `F1 = -1.586e-15 Hz/s`) using generic uniform blind priors on 18.4-yr live Fermi-LAT data.

![PSR J0534+5945 / 4FGL J0533.6+5945 Blind Gamma-Ray Discovery & Verification](results/J0533_5945_verification_4k.png)

### Gamma-Ray Timing Ephemeris & Verification (`PSR J0534+5945` / `4FGL J0533.6+5945`)

Prepared barycentered photon binary ([`results/J0533+5945_bary.bin`](results/J0533+5945_bary.bin), `110 KB`; audited against raw FT1/FT2: `2,000 / 2,000` unique `(RUN_ID, EVENT_ID)` events with `0` duplicates, `2,000 / 2,000` inside the FT1 `GTI` extension, and `1,995 / 2,000` passing FT2 `(DATA_QUAL == 1) && (LAT_CONFIG == 1)`—removing those 5 rows `[716, 1855, 1906, 1910, 1913]` gives `H(1,995) = 456.18` fixed / `456.22` refit, blind `H5(1,995) = 389.16`, unseen `H5(999) = 72.56`, and shifts `ΔF0 = -6.5e-13 Hz`, `ΔF1 = -1.9e-20 Hz/s`, `ΔRA/ΔDEC = +0.001"`; `scripts/prep_fermi_target.py` now enforces FT1 `GTI ∩` FT2 `(DATA_QUAL == 1 && LAT_CONFIG == 1)` + `(RUN_ID, EVENT_ID)` deduplication strictly), full-precision timing JSON ([`results/J0533+5945_timing_fit.json`](results/J0533+5945_timing_fit.json)), and standalone verification script ([`scripts/verify_j0533_pulsar.py`](scripts/verify_j0533_pulsar.py)) are committed for direct independent recalculation.

*Note on `--heldout` independence & `ΔH = 4` widths:* During search, `--heldout` excludes the 80 lattice-forming photons from the H-test weight sum to remove in-subset overfitting, but selecting the maximum across `65k × 300` candidates still incurs trials-factor selection on the top-1,000 pool. The cleanest zero-leakage confirmation in the prepared binary is evaluating the **frozen raw search lock-on (`H5 = 72.65`)** or **frozen top-1,000-only fit (`H = 83.65` weighted / `79.20` unweighted)** strictly on the **untouched `#1001..#2000` photons**. Bracketed parameter intervals below are **two-sided fixed-axis `ΔH = 4` offsets** (other parameters held fixed; no calibrated `1σ` confidence mapping is assumed).

| Parameter / Independent Verification Check | Value (`18.38 yr`, MJD `54685.76–61397.69`, DE440s TDB) |
|---|---|
| **Associated Radio Pulsar / Gamma-Ray Source** | `PSR J0534+5945` ([ATel #17382](https://www.astronomerstelegram.org/?read=17382)/[#17383](https://www.astronomerstelegram.org/?read=17383)) · `FL16Y J0533.7+5945` / `4FGL J0533.6+5945` (`b = +14.17°`, `r95 = 2.34'`) |
| **Refined Position (J2000)** | `RA = 05:33:43.4186` (`83.4309110°`, `ΔH=4: [-0.30", +0.31"]` E), `DEC = +59:47:38.807` (`+59.7941129°`, `ΔH=4: [-0.59", +0.50"]` N) |
| **Offset from FL16Y / 4FGL Center** | `2.58'` from FL16Y (`r95 = 2.34'`), `1.95'` from 4FGL-DR4 (`3FGL J0533.8+5947`) |
| **Reference Epoch (`PEPOCH`)** | `MJD 58041.72202431` |
| **Spin Frequency `F0` / Period `P0`** | `5.2220390758851 Hz` (`ΔH=4: [-1.79, +1.81] × 10⁻¹¹ Hz`) / `191.496077580 ms` |
| **Spin-Down `F1` / `Pdot`** | `-2.99812548 × 10⁻¹⁴ Hz/s` (`ΔH=4: [-2.25, +2.27] × 10⁻¹⁹ Hz/s`) / `1.099435 × 10⁻¹⁵ s/s` |
| **Derived Physics** | `τ_c = 2.76 Myr` · `B_surf = 4.64 × 10¹¹ G` · `Edot = 6.18 × 10³³ erg/s` (`~3.032B` rotations) |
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

# Independently verify PSR J0533+5947 timing fit & regenerate 4K plate directly from results/J0533+5945_bary.bin
python3 scripts/verify_j0533_pulsar.py

# Single-trial verification on a prepared barycentered photon binary
./fermi-lattice-gpu --input results/J0533+5945_bary.bin --trials 300 --seed 1000 --heldout --sigma-f 350 --sigma-fdot 1e-14 --sigma-pos 0.06
```

## License

MIT — see [LICENSE](LICENSE).
