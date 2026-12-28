#pragma once
// lattice_prep.hpp — Declarations for exact __float128 Householder QR + 2-Stage LLL/BKZ prep.

#include <cstdint>
#include <string>
#include <vector>

namespace fermilattice {

constexpr int kDim    = 80;
constexpr int kParams = 5;

struct FermiBaryData {
    int n_total = 0;
    double alpha0_hr = 0.0;
    double delta0_deg = 0.0;
    double epoch_mjd = 0.0;
    std::vector<double> weights;
    std::vector<double> mjds;
    std::vector<double> S_all;

    int n_hstat = 0;
    std::vector<double> h_weights;
    std::vector<double> h_mjds;
    std::vector<double> h_S;
    std::vector<int> pool_120;
};

struct SearchPriors {
    double sigma      = 0.1;
    double sigma_phi0 = 1.0;
    double sigma_f    = 300.0;
    double sigma_fdot = 1e-14;
    double sigma_f_da = (0.05 / 15.0) * 300.0;
    double sigma_f_dd = 0.05 * 300.0;
};

struct PreparedLattice {
    int n = kDim;
    std::vector<int> subset_idx;
    std::vector<float>   R_f32;
    std::vector<double>  R_f64;
    std::vector<int64_t> U_i64;
    std::vector<double>  UF_f64;
    std::vector<float>   UF_f72; // [kDim * kParams * 3]: exact 72-bit (hi, mid, lo) straight from __float128
    std::vector<double>  fit_f64;
    std::vector<double>  L_f64;
    std::vector<double>  gh_radii;
    double prep_qr_ms  = 0.0;
    double prep_lll_ms = 0.0;
    double prep_bkz_ms = 0.0;
    bool u_overflow = false;
};

bool load_fermi_bary_bin(const std::string& path, FermiBaryData& d,
                         int hstat_n = 1000, int pool_n = 120,
                         double mjd_min = 0.0, double mjd_max = 1e9);

bool prepare_lattice_f128(const FermiBaryData& d, const std::vector<int>& subset_idx,
                          const SearchPriors& pr, PreparedLattice& out,
                          int bkz_beta = 24, int bkz_tours = 8);

} // namespace fermilattice
