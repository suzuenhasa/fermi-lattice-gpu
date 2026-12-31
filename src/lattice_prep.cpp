// lattice_prep.cpp — Exact __float128 Householder QR + 2-Stage LLL & Schnorr-Euchner BKZ
// Compiled with g++ (kept cleanly separate from nvcc device compilation).

#include "lattice_prep.hpp"
#include <quadmath.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <vector>

namespace fermilattice {

bool load_fermi_bary_bin(const std::string& path, FermiBaryData& d,
                         int hstat_n, int pool_n,
                         double mjd_min, double mjd_max) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[prep] Cannot open %s\n", path.c_str());
        return false;
    }
    uint32_t n32 = 0;
    f.read(reinterpret_cast<char*>(&n32), 4);
    f.read(reinterpret_cast<char*>(&d.alpha0_hr), 8);
    f.read(reinterpret_cast<char*>(&d.delta0_deg), 8);
    f.read(reinterpret_cast<char*>(&d.epoch_mjd), 8);
    d.n_total = static_cast<int>(n32);
    d.weights.resize(d.n_total);
    d.mjds.resize(d.n_total);
    d.S_all.resize(static_cast<size_t>(kParams) * d.n_total);
    f.read(reinterpret_cast<char*>(d.weights.data()), d.n_total * sizeof(double));
    f.read(reinterpret_cast<char*>(d.mjds.data()), d.n_total * sizeof(double));
    f.read(reinterpret_cast<char*>(d.S_all.data()), d.S_all.size() * sizeof(double));
    if (!f) return false;

    std::vector<int> ord;
    ord.reserve(d.n_total);
    for (int i = 0; i < d.n_total; ++i) {
        if (d.mjds[i] >= mjd_min && d.mjds[i] <= mjd_max) ord.push_back(i);
    }
    const bool is_windowed = (static_cast<int>(ord.size()) < d.n_total) || (mjd_min > 0.0) || (mjd_max < 1e8);
    int hn = std::min(hstat_n, static_cast<int>(ord.size()));
    if (hn < kDim + 20) {
        std::fprintf(stderr, "[prep] Too few photons (%d) in MJD [%.1f, %.1f]\n", hn, mjd_min, mjd_max);
        return false;
    }
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return d.weights[a] > d.weights[b];
    });
    ord.resize(hn);
    std::sort(ord.begin(), ord.end());

    d.n_hstat = hn;
    d.h_weights.resize(hn);
    d.h_mjds.resize(hn);
    d.h_S.resize(static_cast<size_t>(kParams) * hn);
    for (int i = 0; i < hn; ++i) {
        int src = ord[i];
        d.h_weights[i] = d.weights[src];
        d.h_mjds[i] = d.mjds[src];
        for (int p = 0; p < kParams; ++p)
            d.h_S[p * hn + i] = d.S_all[p * d.n_total + src];
    }

    // When a sub-window [mjd_min, mjd_max] is requested via CLI, recenter PEPOCH and S[1..2]
    // to the selected window midpoint so prior decorrelation (arXiv:2611.26425 Eq. 2) stays exact!
    if (is_windowed && hn > 0) {
        double w_min = d.h_mjds[0];
        double w_max = d.h_mjds[0];
        for (int i = 1; i < hn; ++i) {
            if (d.h_mjds[i] < w_min) w_min = d.h_mjds[i];
            if (d.h_mjds[i] > w_max) w_max = d.h_mjds[i];
        }
        double new_epoch = 0.5 * (w_min + w_max);
        double dt = (new_epoch - d.epoch_mjd) * 86400.0;
        for (int i = 0; i < hn; ++i) {
            double s1 = d.h_S[1 * hn + i];
            double s2 = d.h_S[2 * hn + i];
            d.h_S[1 * hn + i] = s1 - dt;
            d.h_S[2 * hn + i] = s2 - s1 * dt + 0.5 * dt * dt;
        }
        d.epoch_mjd = new_epoch;
    }

    int pn = std::min(pool_n, hn);
    std::vector<int> pord(hn);
    for (int i = 0; i < hn; ++i) pord[i] = i;
    std::stable_sort(pord.begin(), pord.end(), [&](int a, int b) {
        return d.h_weights[a] > d.h_weights[b];
    });
    pord.resize(pn);
    d.pool_120 = std::move(pord);
    return true;
}

static void householder_qr_f128(
    const std::vector<__float128>& A_in, int rows, int cols,
    std::vector<__float128>& Q_out, std::vector<__float128>& R_out)
{
    std::vector<__float128> A = A_in;
    std::vector<std::vector<__float128>> vs(cols);
    std::vector<__float128> betas(cols, (__float128)0.0);

    for (int k = 0; k < cols; ++k) {
        __float128 norm2 = (__float128)0.0;
        for (int i = k; i < rows; ++i) {
            __float128 a = A[i * cols + k];
            norm2 += a * a;
        }
        __float128 norm = sqrtq(norm2);
        if (norm == (__float128)0.0) {
            vs[k].assign(rows - k, (__float128)0.0);
            betas[k] = (__float128)0.0;
            continue;
        }
        __float128 x0 = A[k * cols + k];
        __float128 alpha = (x0 >= (__float128)0.0) ? -norm : norm;
        std::vector<__float128> v(rows - k);
        v[0] = x0 - alpha;
        for (int i = k + 1; i < rows; ++i) v[i - k] = A[i * cols + k];
        __float128 vnorm2 = (__float128)0.0;
        for (auto& val : v) vnorm2 += val * val;
        __float128 beta = (vnorm2 > (__float128)0.0) ? ((__float128)2.0 / vnorm2) : (__float128)0.0;
        vs[k] = v;
        betas[k] = beta;

        for (int j = k; j < cols; ++j) {
            __float128 dot = (__float128)0.0;
            for (int i = k; i < rows; ++i) dot += v[i - k] * A[i * cols + j];
            __float128 sc = beta * dot;
            for (int i = k; i < rows; ++i) A[i * cols + j] -= sc * v[i - k];
        }
        A[k * cols + k] = alpha;
        for (int i = k + 1; i < rows; ++i) A[i * cols + k] = (__float128)0.0;
    }

    R_out.assign(static_cast<size_t>(cols) * cols, (__float128)0.0);
    for (int i = 0; i < cols; ++i)
        for (int j = i; j < cols; ++j)
            R_out[i * cols + j] = A[i * cols + j];

    Q_out.assign(static_cast<size_t>(rows) * cols, (__float128)0.0);
    for (int i = 0; i < cols; ++i) Q_out[i * cols + i] = (__float128)1.0;
    for (int k = cols - 1; k >= 0; --k) {
        __float128 beta = betas[k];
        if (beta == (__float128)0.0) continue;
        const auto& v = vs[k];
        for (int j = k; j < cols; ++j) {
            __float128 dot = (__float128)0.0;
            for (int i = k; i < rows; ++i) dot += v[i - k] * Q_out[i * cols + j];
            __float128 sc = beta * dot;
            for (int i = k; i < rows; ++i) Q_out[i * cols + j] -= sc * v[i - k];
        }
    }

    for (int k = 0; k < cols; ++k) {
        if (R_out[k * cols + k] < (__float128)0.0) {
            for (int j = k; j < cols; ++j) R_out[k * cols + j] = -R_out[k * cols + j];
            for (int i = 0; i < rows; ++i) Q_out[i * cols + k] = -Q_out[i * cols + k];
        }
    }
}

template <typename Real>
static void compute_gso_t(
    const std::vector<Real>& B, int n,
    std::vector<Real>& Bstar, std::vector<Real>& mu, std::vector<Real>& Bnorm2,
    int start_row = 0)
{
    for (int i = start_row; i < n; ++i) {
        for (int c = 0; c < n; ++c) Bstar[i * n + c] = B[i * n + c];
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < i; ++j) {
                Real dot = static_cast<Real>(0.0);
                for (int c = 0; c < n; ++c) dot += Bstar[i * n + c] * Bstar[j * n + c];
                Real dm = (Bnorm2[j] > static_cast<Real>(0.0)) ? (dot / Bnorm2[j]) : static_cast<Real>(0.0);
                if (pass == 0) mu[i * n + j] = dm;
                else           mu[i * n + j] += dm;
                for (int c = 0; c < n; ++c) Bstar[i * n + c] -= dm * Bstar[j * n + c];
            }
        }
        Real n2 = static_cast<Real>(0.0);
        for (int c = 0; c < n; ++c) n2 += Bstar[i * n + c] * Bstar[i * n + c];
        Bnorm2[i] = n2;
        mu[i * n + i] = static_cast<Real>(1.0);
    }
}

static void run_lll_f64(
    std::vector<double>& B, std::vector<__int128>& U128, int n,
    std::vector<double>& Bstar, std::vector<double>& mu, std::vector<double>& Bnorm2,
    int k_start, int k_end, double delta = 0.99)
{
    int k = std::max(1, k_start);
    int ctr = 0;
    while (k < k_end) {
        for (int j = k - 1; j >= 0; --j) {
            double mkj = mu[k * n + j];
            if (std::fabs(mkj) > 0.5) {
                double qf = std::rint(mkj);
                __int128 q = static_cast<__int128>(qf);
                if (q != 0) {
                    for (int c = 0; c < n; ++c) {
                        B[k * n + c] -= qf * B[j * n + c];
                        U128[k * n + c] -= q * U128[j * n + c];
                    }
                    for (int c = 0; c < j; ++c) mu[k * n + c] -= qf * mu[j * n + c];
                    mu[k * n + j] -= qf;
                }
            }
        }
        double mk = mu[k * n + (k - 1)];
        double lhs = Bnorm2[k] + mk * mk * Bnorm2[k - 1];
        if (k > k_start && lhs < delta * Bnorm2[k - 1]) {
            for (int c = 0; c < n; ++c) {
                std::swap(B[k * n + c], B[(k - 1) * n + c]);
                std::swap(U128[k * n + c], U128[(k - 1) * n + c]);
            }
            double old_Bkm1 = Bnorm2[k - 1];
            double new_Bkm1 = lhs;
            double new_mu = mk * old_Bkm1 / new_Bkm1;
            double new_Bk = Bnorm2[k] * (old_Bkm1 / new_Bkm1);
            Bnorm2[k - 1] = new_Bkm1;
            Bnorm2[k] = new_Bk;
            mu[k * n + (k - 1)] = new_mu;
            for (int j = 0; j < k - 1; ++j)
                std::swap(mu[k * n + j], mu[(k - 1) * n + j]);
            for (int i = k + 1; i < n; ++i) {
                double tim = mu[i * n + (k - 1)];
                double tik = mu[i * n + k];
                mu[i * n + (k - 1)] = tik + new_mu * (tim - mk * tik);
                mu[i * n + k] = tim - mk * tik;
            }
            if (++ctr >= 256) {
                compute_gso_t<double>(B, n, Bstar, mu, Bnorm2, std::max(0, k_start - 1));
                ctr = 0;
            }
            k = std::max(k - 1, std::max(1, k_start));
        } else {
            ++k;
        }
    }
}

static bool schnorr_euchner_enum(
    const std::vector<double>& mu, const std::vector<double>& Bnorm2,
    int n, int kappa, int beta,
    std::vector<int>& best_v, double& best_rho, uint64_t max_nodes = 150000)
{
    best_rho = Bnorm2[kappa] * 0.999999;
    best_v.assign(beta, 0);
    bool found = false;

    std::vector<double> rho(beta + 1, 0.0);
    std::vector<double> center(beta, 0.0);
    std::vector<int> v(beta, 0);
    std::vector<int> w(beta, 0);
    std::vector<int> r(beta + 1, 0);
    for (int i = 0; i <= beta; ++i) r[i] = i;
    v[0] = 1;
    int last_nonzero = 0;
    int k = 0;
    uint64_t nodes = 0;

    std::vector<double> prune(beta, 1.0);
    if (beta >= 20) {
        for (int i = 0; i < beta; ++i) {
            double frac = static_cast<double>(beta - i) / static_cast<double>(beta);
            prune[i] = std::min(1.0, 0.30 + 0.85 * frac);
        }
    }

    while (++nodes <= max_nodes) {
        double diff = static_cast<double>(v[k]) - center[k];
        rho[k] = rho[k + 1] + diff * diff * Bnorm2[kappa + k];
        if (rho[k] < best_rho * prune[k]) {
            if (k == 0) {
                best_rho = rho[0];
                best_v = v;
                found = true;
            } else {
                --k;
                r[k] = std::max(r[k], r[k + 1]);
                double c = 0.0;
                for (int i = k + 1; i < beta; ++i)
                    if (v[i] != 0) c -= static_cast<double>(v[i]) * mu[(kappa + i) * n + (kappa + k)];
                center[k] = c;
                v[k] = static_cast<int>(std::llround(c));
                w[k] = 1;
            }
        } else {
            ++k;
            if (k == beta) break;
            r[k - 1] = k;
            if (k >= last_nonzero) {
                last_nonzero = k;
                ++v[k];
            } else {
                if (static_cast<double>(v[k]) > center[k]) v[k] -= w[k];
                else                                       v[k] += w[k];
                ++w[k];
            }
        }
    }
    return found;
}

static void run_bkz_f64(
    std::vector<double>& B, std::vector<__int128>& U128, int n,
    std::vector<double>& Bstar, std::vector<double>& mu, std::vector<double>& Bnorm2,
    int beta, int max_tours)
{
    compute_gso_t<double>(B, n, Bstar, mu, Bnorm2, 0);
    for (int tour = 0; tour < max_tours; ++tour) {
        int changed = 0;
        for (int kappa = 0; kappa < n - 1; ++kappa) {
            int b = std::min(beta, n - kappa);
            if (b < 2) break;
            std::vector<int> best_v;
            double best_rho = 0.0;
            if (schnorr_euchner_enum(mu, Bnorm2, n, kappa, b, best_v, best_rho)) {
                bool trivial = (std::abs(best_v[0]) == 1);
                for (int i = 1; i < b && trivial; ++i) if (best_v[i] != 0) trivial = false;
                if (trivial) continue;

                int unit_idx = -1;
                int last_nz = 0;
                for (int i = 0; i < b; ++i) {
                    if (best_v[i] != 0) last_nz = i;
                    if (std::abs(best_v[i]) == 1) unit_idx = i;
                }
                if (unit_idx < 0) continue;

                std::vector<double> nb(n, 0.0);
                std::vector<__int128> nu(n, 0);
                for (int i = 0; i < b; ++i) {
                    if (best_v[i] == 0) continue;
                    double vf = static_cast<double>(best_v[i]);
                    __int128 vi = static_cast<__int128>(best_v[i]);
                    for (int c = 0; c < n; ++c) {
                        nb[c] += vf * B[(kappa + i) * n + c];
                        nu[c] += vi * U128[(kappa + i) * n + c];
                    }
                }
                int pos = kappa + unit_idx;
                for (int c = 0; c < n; ++c) {
                    B[pos * n + c] = nb[c];
                    U128[pos * n + c] = nu[c];
                }
                for (int r = pos; r > kappa; --r) {
                    for (int c = 0; c < n; ++c) {
                        std::swap(B[r * n + c], B[(r - 1) * n + c]);
                        std::swap(U128[r * n + c], U128[(r - 1) * n + c]);
                    }
                }
                int lll_end = std::min(n, kappa + std::max(unit_idx, last_nz) + 2);
                compute_gso_t<double>(B, n, Bstar, mu, Bnorm2, kappa);
                run_lll_f64(B, U128, n, Bstar, mu, Bnorm2, kappa, lll_end, 0.99);
                compute_gso_t<double>(B, n, Bstar, mu, Bnorm2, kappa);
                ++changed;
            }
        }
        if (changed == 0) break;
    }
}

bool prepare_lattice_f128(
    const FermiBaryData& d, const std::vector<int>& subset_idx,
    const SearchPriors& pr, PreparedLattice& out, int bkz_beta, int bkz_tours)
{
    const int n = static_cast<int>(subset_idx.size());
    const int m = kParams;
    const int nm = n + m;
    out.n = n;
    out.subset_idx = subset_idx;
    out.u_overflow = false;

    auto now_ms = []() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
    };
    double t0 = now_ms();

    __float128 eta_diag[kParams] = {
        static_cast<__float128>(pr.sigma) / static_cast<__float128>(pr.sigma_phi0),
        static_cast<__float128>(pr.sigma) / static_cast<__float128>(pr.sigma_f),
        static_cast<__float128>(pr.sigma) / static_cast<__float128>(pr.sigma_fdot),
        static_cast<__float128>(pr.sigma) / static_cast<__float128>(pr.sigma_f_da),
        static_cast<__float128>(pr.sigma) / static_cast<__float128>(pr.sigma_f_dd),
    };
    std::vector<__float128> WT(static_cast<size_t>(nm) * m, (__float128)0.0);
    for (int i = 0; i < n; ++i) {
        int col = subset_idx[i];
        for (int p = 0; p < m; ++p)
            WT[i * m + p] = static_cast<__float128>(d.h_S[p * d.n_hstat + col]);
    }
    for (int p = 0; p < m; ++p) WT[(n + p) * m + p] = eta_diag[p];

    std::vector<__float128> QW, RW;
    householder_qr_f128(WT, nm, m, QW, RW);

    std::vector<__float128> fit128(static_cast<size_t>(n) * m, (__float128)0.0);
    for (int i = 0; i < n; ++i) {
        __float128 y[kParams];
        for (int p = m - 1; p >= 0; --p) {
            __float128 sum = QW[i * m + p];
            for (int q = p + 1; q < m; ++q) sum -= RW[p * m + q] * y[q];
            y[p] = sum / RW[p * m + p];
            fit128[i * m + p] = y[p];
        }
    }

    std::vector<__float128> PT(static_cast<size_t>(nm) * n, (__float128)0.0);
    for (int r = 0; r < nm; ++r) {
        for (int c = 0; c < n; ++c) {
            __float128 dot = (__float128)0.0;
            for (int p = 0; p < m; ++p) dot += QW[r * m + p] * QW[c * m + p];
            if (r == c) dot -= (__float128)1.0;
            PT[r * n + c] = dot;
        }
    }
    std::vector<__float128> QP, RP;
    householder_qr_f128(PT, nm, n, QP, RP);

    std::vector<__float128> B128(static_cast<size_t>(n) * n, (__float128)0.0);
    out.L_f64.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            __float128 val = RP[j * n + i];
            B128[i * n + j] = val;
            out.L_f64[i * n + j] = static_cast<double>(val);
        }
    }
    out.fit_f64.resize(static_cast<size_t>(n) * m);
    for (size_t i = 0; i < fit128.size(); ++i) out.fit_f64[i] = static_cast<double>(fit128[i]);

    double t1 = now_ms();
    out.prep_qr_ms = t1 - t0;

    std::vector<__int128> U128(static_cast<size_t>(n) * n, 0);
    for (int i = 0; i < n; ++i) U128[i * n + i] = 1;

    std::vector<__float128> Bs128(static_cast<size_t>(n) * n, (__float128)0.0);
    std::vector<__float128> mu128(static_cast<size_t>(n) * n, (__float128)0.0);
    std::vector<__float128> Bn128(n, (__float128)0.0);
    compute_gso_t<__float128>(B128, n, Bs128, mu128, Bn128, 0);

    const __float128 delta1 = static_cast<__float128>(0.75);
    int k = 1, ctr = 0;
    while (k < n) {
        for (int j = k - 1; j >= 0; --j) {
            __float128 mkj = mu128[k * n + j];
            if (fabsq(mkj) > (__float128)0.5) {
                __float128 qf = rintq(mkj);
                __int128 q = static_cast<__int128>(qf);
                if (q != 0) {
                    for (int c = 0; c < n; ++c) {
                        B128[k * n + c] -= qf * B128[j * n + c];
                        U128[k * n + c] -= q * U128[j * n + c];
                    }
                    for (int c = 0; c < j; ++c) mu128[k * n + c] -= qf * mu128[j * n + c];
                    mu128[k * n + j] -= qf;
                }
            }
        }
        __float128 mk = mu128[k * n + (k - 1)];
        __float128 lhs = Bn128[k] + mk * mk * Bn128[k - 1];
        if (lhs < delta1 * Bn128[k - 1]) {
            for (int c = 0; c < n; ++c) {
                std::swap(B128[k * n + c], B128[(k - 1) * n + c]);
                std::swap(U128[k * n + c], U128[(k - 1) * n + c]);
            }
            __float128 old_Bkm1 = Bn128[k - 1];
            __float128 new_Bkm1 = lhs;
            __float128 new_mu = mk * old_Bkm1 / new_Bkm1;
            __float128 new_Bk = Bn128[k] * (old_Bkm1 / new_Bkm1);
            Bn128[k - 1] = new_Bkm1;
            Bn128[k] = new_Bk;
            mu128[k * n + (k - 1)] = new_mu;
            for (int j = 0; j < k - 1; ++j)
                std::swap(mu128[k * n + j], mu128[(k - 1) * n + j]);
            for (int i = k + 1; i < n; ++i) {
                __float128 tim = mu128[i * n + (k - 1)];
                __float128 tik = mu128[i * n + k];
                mu128[i * n + (k - 1)] = tik + new_mu * (tim - mk * tik);
                mu128[i * n + k] = tim - mk * tik;
            }
            if (++ctr >= 512) {
                compute_gso_t<__float128>(B128, n, Bs128, mu128, Bn128, 0);
                ctr = 0;
            }
            k = std::max(k - 1, 1);
        } else {
            ++k;
        }
    }

    std::vector<double> B64(static_cast<size_t>(n) * n);
    for (size_t i = 0; i < B128.size(); ++i) B64[i] = static_cast<double>(B128[i]);
    std::vector<double> Bs64(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> mu64(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> Bn64(n, 0.0);
    compute_gso_t<double>(B64, n, Bs64, mu64, Bn64, 0);
    run_lll_f64(B64, U128, n, Bs64, mu64, Bn64, 0, n, 0.99);
    double t2 = now_ms();
    out.prep_lll_ms = t2 - t1;

    if (bkz_beta >= 10 && bkz_tours > 0) {
        run_bkz_f64(B64, U128, n, Bs64, mu64, Bn64, bkz_beta, bkz_tours);
    }

    std::vector<__float128> L128(static_cast<size_t>(n) * n, (__float128)0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j)
            L128[i * n + j] = RP[j * n + i];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            __float128 s = (__float128)0.0;
            for (int c = j; c < n; ++c) s += static_cast<__float128>(U128[i * n + c]) * L128[c * n + j];
            B128[i * n + j] = s;
        }
    }
    compute_gso_t<__float128>(B128, n, Bs128, mu128, Bn128, 0);
    double t3 = now_ms();
    out.prep_bkz_ms = t3 - t2;

    out.R_f64.assign(static_cast<size_t>(n) * n, 0.0);
    out.R_f32.assign(static_cast<size_t>(n) * n, 0.0f);
    std::vector<double> bnorm(n);
    for (int j = 0; j < n; ++j) bnorm[j] = static_cast<double>(sqrtq(Bn128[j]));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double rij = static_cast<double>(mu128[i * n + j]) * bnorm[j];
            out.R_f64[i * n + j] = rij;
            out.R_f32[i * n + j] = static_cast<float>(rij);
        }
    }

    out.U_i64.resize(static_cast<size_t>(n) * n);
    constexpr __int128 kMaxI64 = static_cast<__int128>(INT64_MAX) / 1000;
    for (size_t i = 0; i < U128.size(); ++i) {
        __int128 v = U128[i];
        if (v > kMaxI64 || v < -kMaxI64) out.u_overflow = true;
        out.U_i64[i] = static_cast<int64_t>(v);
    }

    out.UF_f64.assign(static_cast<size_t>(n) * m, 0.0);
    out.UF_f72.assign(static_cast<size_t>(n) * m * 3, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int p = 0; p < m; ++p) {
            __float128 sum = (__float128)0.0;
            for (int c = 0; c < n; ++c)
                sum += static_cast<__float128>(U128[i * n + c]) * fit128[c * m + p];
            size_t idx = static_cast<size_t>(i * m + p);
            out.UF_f64[idx] = static_cast<double>(sum);
            float hi = static_cast<float>(sum);
            __float128 r1 = sum - static_cast<__float128>(hi);
            float mid = static_cast<float>(r1);
            float lo = static_cast<float>(r1 - static_cast<__float128>(mid));
            out.UF_f72[idx * 3 + 0] = hi;
            out.UF_f72[idx * 3 + 1] = mid;
            out.UF_f72[idx * 3 + 2] = lo;
        }
    }

    out.gh_radii.resize(n);
    double log_det_tail = 0.0;
    for (int l = n - 1; l >= 0; --l) {
        log_det_tail += std::log(std::max(1e-30, bnorm[l]));
        int dim_l = n - l;
        double det_1_d = std::exp(log_det_tail / dim_l);
        out.gh_radii[l] = std::exp(std::lgamma(0.5 * dim_l + 1.0) / dim_l) / std::sqrt(M_PI) * det_1_d;
    }

    return true;
}

} // namespace fermilattice
