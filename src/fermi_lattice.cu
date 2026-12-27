// fermi_lattice.cu — Pure-CUDA Tensor-Core Lattice-Based Fermi-LAT Blind Gamma-Ray Pulsar Hunter
// Implements & GPU-accelerates Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen (PRL 137, 211201, Nov 2026).

#include "df64.cuh"
#include "gpu_htest.cuh"
#include "gpu_sieve.cuh"
#include "lattice_prep.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace fermilattice;

static void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --input <bary.bin> [options]\n"
        "  --subset-file <txt>  Exact 80 photon indices (e.g. data/seed3434_subset.txt)\n"
        "  --seed <int>         Starting RNG seed (default: 3434)\n"
        "  --trials <int>       Number of 80-of-120 trials (default: 1)\n"
        "  --db-size <int>      Max GPU sieve database size (default: 65536)\n"
        "  --l-start <int>      Starting pump-up index l (default: 42 -> dim=38)\n"
        "  --l-stop <int>       Stop sieve index l (default: 1 -> dim=79, auto-dedupes b0=0.1)\n"
        "  --bkz <int>          BKZ block size (default: 24, 0=LLL only)\n"
        "  --bkz-tours <int>    BKZ tours (default: 6)\n"
        "  --h-thresh <float>   Stop early when H >= threshold (default: 150.0)\n"
        "  --verbose            Print pump-up progress per level\n",
        prog);
}

int main(int argc, char** argv) {
    std::string input_path;
    std::string subset_file;
    uint64_t seed_start = 3434;
    int trials    = 1;
    int db_size   = 65536;
    int l_start   = 42;
    int l_stop    = 1;
    int bkz_beta  = 24;
    int bkz_tours = 6;
    float h_thresh = 150.0f;
    bool verbose   = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* nm) {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", nm); std::exit(1); }
            return argv[++i];
        };
        if (a == "--input")       input_path  = need("--input");
        else if (a == "--subset-file") subset_file = need("--subset-file");
        else if (a == "--seed")   seed_start  = std::strtoull(need("--seed"), nullptr, 10);
        else if (a == "--trials") trials      = std::atoi(need("--trials"));
        else if (a == "--db-size") db_size    = std::atoi(need("--db-size"));
        else if (a == "--l-start") l_start    = std::atoi(need("--l-start"));
        else if (a == "--l-stop")  l_stop     = std::atoi(need("--l-stop"));
        else if (a == "--bkz")     bkz_beta   = std::atoi(need("--bkz"));
        else if (a == "--bkz-tours") bkz_tours = std::atoi(need("--bkz-tours"));
        else if (a == "--h-thresh") h_thresh  = std::strtof(need("--h-thresh"), nullptr);
        else if (a == "--verbose") verbose    = true;
        else { print_usage(argv[0]); return 1; }
    }
    if (input_path.empty()) { print_usage(argv[0]); return 1; }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("===========================================================================\n");
    std::printf("  fermi-lattice-gpu — Pure-CUDA Tensor-Core Fermi-LAT Blind Pulsar Hunter\n");
    std::printf("  GPU: %s (%d SMs, %.0f MB VRAM, sm_%d%d) | FP64_OPS = 0\n",
                prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0),
                prop.major, prop.minor);
    std::printf("  Method: arXiv:2611.26425 (PRL Nov 2026) | DB=%d | l=%d->%d | BKZ-%d\n",
                db_size, l_start, l_stop, bkz_beta);
    std::printf("===========================================================================\n");

    FermiBaryData data;
    if (!load_fermi_bary_bin(input_path, data, 1000, 120)) return 1;
    std::printf("[data] Loaded %d photons (top %d for H-test, pool=%zu) | RA0=%.6fh DEC0=%.6fd Epoch=%.6f\n",
                data.n_total, data.n_hstat, data.pool_120.size(),
                data.alpha0_hr, data.delta0_deg, data.epoch_mjd);

    // Pre-upload top-1000 H-test photon S matrix (in df64) & weights ONCE to VRAM!
    GpuSieveWorkspace ws;
    if (!ws.init(db_size, data.n_hstat)) {
        std::fprintf(stderr, "[gpu] Workspace init failed (OOM or cuBLAS error)\n");
        return 1;
    }
    std::vector<df64>  h_S_df(static_cast<size_t>(5) * data.n_hstat);
    std::vector<float> h_w_f(data.n_hstat);
    double sum_w2 = 0.0;
    for (int i = 0; i < data.n_hstat; ++i) {
        h_w_f[i] = static_cast<float>(data.h_weights[i]);
        sum_w2 += data.h_weights[i] * data.h_weights[i];
        for (int p = 0; p < 5; ++p)
            h_S_df[p * data.n_hstat + i] = df64_from_double(data.h_S[p * data.n_hstat + i]);
    }
    float h_norm = static_cast<float>(2.0 / sum_w2);
    cudaMemcpy(ws.d_S_hstat, h_S_df.data(), h_S_df.size() * sizeof(df64), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_w_hstat, h_w_f.data(), h_w_f.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int> fixed_subset;
    if (!subset_file.empty()) {
        std::ifstream sf(subset_file);
        int idx;
        while (sf >> idx) fixed_subset.push_back(idx);
        if (static_cast<int>(fixed_subset.size()) != kDim) {
            std::fprintf(stderr, "[err] Subset file must contain %d indices (got %zu)\n", kDim, fixed_subset.size());
            ws.destroy();
            return 1;
        }
        std::sort(fixed_subset.begin(), fixed_subset.end());
    }

    SearchPriors priors;
    float global_best_H = 0.0f;

    auto make_subset = [&](int t) {
        uint64_t seed = seed_start + static_cast<uint64_t>(t);
        if (!fixed_subset.empty() && t == 0) return fixed_subset;
        std::mt19937_64 rng(seed);
        std::vector<int> pool = data.pool_120;
        std::shuffle(pool.begin(), pool.end(), rng);
        pool.resize(kDim);
        std::sort(pool.begin(), pool.end());
        return pool;
    };

    // Async prefetch next trial's CPU QR+LLL+BKZ on a background thread overlapped behind GPU sieving!
    auto launch_prep = [&](int t) {
        return std::async(std::launch::async, [&, t]() {
            PreparedLattice lat;
            prepare_lattice_f128(data, make_subset(t), priors, lat, bkz_beta, bkz_tours);
            return lat;
        });
    };

    std::future<PreparedLattice> next_lat;
    if (trials > 0) next_lat = launch_prep(0);

    for (int t = 0; t < trials; ++t) {
        uint64_t seed = seed_start + static_cast<uint64_t>(t);
        PreparedLattice lat = next_lat.get();
        if (t + 1 < trials) next_lat = launch_prep(t + 1); // overlaps CPU prep behind GPU!

        if (lat.u_overflow) {
            std::printf("[trial %3d | seed=%llu] SKIP: U int64 overflow\n", t + 1, (unsigned long long)seed);
            continue;
        }

        SieveRunSummary res;
        run_gpu_pump_sieve_and_htest(
            ws, lat.R_f32, lat.U_i64, lat.UF_f64, lat.gh_radii,
            data.n_hstat, h_norm, l_start, l_stop,
            seed, 0.000176f, verbose, res);

        double tot_s = (res.sieve_ms + res.htest_ms + (t == 0 ? (lat.prep_qr_ms + lat.prep_lll_ms + lat.prep_bkz_ms) : 0.0)) * 1e-3;
        std::printf(
            "[trial %3d/%d | seed=%llu] prep=%.2fs (%s) | "
            "GPU_sieve=%.2fs (%d rds) | GPU_H=%.1fms (%d phys) | eff_wall=%.2fs | "
            "norm=[%.3f..%.3f] | best H=%.2f (F0=%.9f Hz)\n",
            t + 1, trials, (unsigned long long)seed,
            (lat.prep_qr_ms + lat.prep_lll_ms + lat.prep_bkz_ms) * 1e-3,
            (t == 0 ? "cold" : "overlapped"),
            res.sieve_ms * 1e-3, res.total_rounds,
            res.htest_ms, res.n_phys_cands, tot_s,
            res.min_norm, res.max_norm, res.best_H, res.best_p[1]);
        std::fflush(stdout);

        if (res.best_H > global_best_H) global_best_H = res.best_H;
        if (res.best_H >= h_thresh) {
            double f0 = res.best_p[1];
            double f1 = res.best_p[2];
            double ra_hr = data.alpha0_hr + res.best_p[3] / f0;
            double dec_d = data.delta0_deg + res.best_p[4] / f0;
            std::printf("\n***************************************************************************\n");
            std::printf("  PULSAR DISCOVERY LOCK-ON! (H = %.4f >= %.1f, ||v|| = %.5f)\n",
                        res.best_H, h_thresh, res.best_norm);
            std::printf("  phi0 = %.12f\n", res.best_p[0]);
            std::printf("  F0   = %.13f Hz  (Period = %.12f ms)\n", f0, 1000.0 / f0);
            std::printf("  F1   = %.6e Hz/s\n", f1);
            std::printf("  RA   = %.10f hr   | DEC = %.10f deg\n", ra_hr, dec_d);
            std::printf("***************************************************************************\n");
            break;
        }
    }

    ws.destroy();
    return 0;
}
