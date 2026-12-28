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
#include <ctime>
#include <deque>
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
        "  --trials <int>       Number of 80-of-pool trials (default: 1)\n"
        "  --pool-size <int>    Top-weighted photon pool to sample 80 from (default: 120)\n"
        "  --hstat-n <int>      Top-weighted photons for H-test (default: 1000)\n"
        "  --sigma-f <float>    Frequency prior sigma_f in Hz (default: 300.0)\n"
        "  --sigma-fdot <float> Spindown prior sigma_fdot in Hz/s (default: 1e-14)\n"
        "  --sigma-pos <float>  Sky-position prior in degrees (default: 0.05)\n"
        "  --min-f <float>      Minimum physical frequency in Hz (default: 0.000176)\n"
        "  --db-size <int>      Max GPU sieve database size (default: 65536)\n"
        "  --l-start <int>      Starting pump-up index l (default: 42 -> dim=38)\n"
        "  --l-stop <int>       Stop sieve index l (default: 1 -> dim=79, auto-dedupes b0=0.1)\n"
        "  --bkz <int>          BKZ block size (default: 24, 0=LLL only)\n"
        "  --bkz-tours <int>    BKZ tours (default: 6)\n"
        "  --h-thresh <float>   Stop early when H >= threshold (default: 150.0)\n"
        "  --heldout            Evaluate unbiased H-test excluding the 80 lattice photons\n"
        "  --prefetch <int>     Parallel CPU lattice prep threads ahead of GPU (default: 4)\n"
        "  --out-json <path>    Write JSON summary record for this target run\n"
        "  --eval-params <csv>  Score a single fixed candidate phi0,F0,F1,RA_hr,DEC_deg on GPU and exit\n"
        "  --mjd-min <float>    Minimum MJD time window (default: 0)\n"
        "  --mjd-max <float>    Maximum MJD time window (default: 1e9)\n"
        "  --verbose            Print pump-up progress per level\n",
        prog);
}

int main(int argc, char** argv) {
    std::string input_path;
    std::string subset_file;
    std::string out_json;
    std::string eval_params_str;
    uint64_t seed_start = 3434;
    int trials    = 1;
    int pool_size = 120;
    int hstat_n   = 1000;
    int db_size   = 65536;
    int l_start   = 42;
    int l_stop    = 1;
    int bkz_beta  = 24;
    int bkz_tours = 6;
    int prefetch  = 4;
    float h_thresh = 150.0f;
    float min_f    = 0.000176f;
    double sigma_f    = 300.0;
    double sigma_fdot = 1e-14;
    double sigma_pos  = 0.05;
    double mjd_min    = 0.0;
    double mjd_max    = 1e9;
    bool heldout   = false;
    bool verbose   = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* nm) {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", nm); std::exit(1); }
            return argv[++i];
        };
        if (a == "--input")       input_path  = need("--input");
        else if (a == "--subset-file") subset_file = need("--subset-file");
        else if (a == "--out-json") out_json  = need("--out-json");
        else if (a == "--eval-params") eval_params_str = need("--eval-params");
        else if (a == "--seed")   seed_start  = std::strtoull(need("--seed"), nullptr, 10);
        else if (a == "--trials") trials      = std::atoi(need("--trials"));
        else if (a == "--pool-size") pool_size = std::atoi(need("--pool-size"));
        else if (a == "--hstat-n") hstat_n    = std::atoi(need("--hstat-n"));
        else if (a == "--sigma-f") sigma_f    = std::strtod(need("--sigma-f"), nullptr);
        else if (a == "--sigma-fdot") sigma_fdot = std::strtod(need("--sigma-fdot"), nullptr);
        else if (a == "--sigma-pos") sigma_pos = std::strtod(need("--sigma-pos"), nullptr);
        else if (a == "--min-f")  min_f       = std::strtof(need("--min-f"), nullptr);
        else if (a == "--db-size") db_size    = std::atoi(need("--db-size"));
        else if (a == "--l-start") l_start    = std::atoi(need("--l-start"));
        else if (a == "--l-stop")  l_stop     = std::atoi(need("--l-stop"));
        else if (a == "--bkz")     bkz_beta   = std::atoi(need("--bkz"));
        else if (a == "--bkz-tours") bkz_tours = std::atoi(need("--bkz-tours"));
        else if (a == "--prefetch") prefetch  = std::max(1, std::atoi(need("--prefetch")));
        else if (a == "--h-thresh") h_thresh  = std::strtof(need("--h-thresh"), nullptr);
        else if (a == "--mjd-min") mjd_min    = std::strtod(need("--mjd-min"), nullptr);
        else if (a == "--mjd-max") mjd_max    = std::strtod(need("--mjd-max"), nullptr);
        else if (a == "--heldout") heldout    = true;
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
    std::printf("  Method: arXiv:2611.26425 | DB=%d | l=%d->%d | BKZ-%d | sf=%.1fHz sfd=%.1e pos=%.3fd%s\n",
                db_size, l_start, l_stop, bkz_beta, sigma_f, sigma_fdot, sigma_pos,
                heldout ? " | HELDOUT-H" : "");
    std::printf("===========================================================================\n");

    FermiBaryData data;
    if (!load_fermi_bary_bin(input_path, data, hstat_n, pool_size, mjd_min, mjd_max)) return 1;
    std::printf("[data] Loaded %d photons (top %d for H-test, pool=%zu) | RA0=%.6fh DEC0=%.6fd Epoch=%.6f\n",
                data.n_total, data.n_hstat, data.pool_120.size(),
                data.alpha0_hr, data.delta0_deg, data.epoch_mjd);

    // Pre-upload top-1000 H-test photon S matrix (in exact 72-bit pure-FP32 f72) & weights ONCE to VRAM!
    GpuSieveWorkspace ws;
    if (!ws.init(db_size, data.n_hstat)) {
        std::fprintf(stderr, "[gpu] Workspace init failed (OOM or cuBLAS error)\n");
        return 1;
    }
    std::vector<f72>   h_S_f72(static_cast<size_t>(5) * data.n_hstat);
    std::vector<float> h_w_f(data.n_hstat);
    double sum_w2 = 0.0;
    for (int i = 0; i < data.n_hstat; ++i) {
        h_w_f[i] = static_cast<float>(data.h_weights[i]);
        sum_w2 += data.h_weights[i] * data.h_weights[i];
        for (int p = 0; p < 5; ++p)
            h_S_f72[p * data.n_hstat + i] = f72_from_double(data.h_S[p * data.n_hstat + i]);
    }
    float h_norm = static_cast<float>(2.0 / sum_w2);
    cudaMemcpy(ws.d_S_hstat, h_S_f72.data(), h_S_f72.size() * sizeof(f72), cudaMemcpyHostToDevice);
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

    // Optional single-candidate exact GPU H-test evaluation mode (for direct high-frequency parity audits)
    if (!eval_params_str.empty()) {
        double ep_phi0 = 0.0, ep_f0 = 0.0, ep_f1 = 0.0, ep_ra = 0.0, ep_dec = 0.0;
        if (std::sscanf(eval_params_str.c_str(), "%lf,%lf,%lf,%lf,%lf",
                        &ep_phi0, &ep_f0, &ep_f1, &ep_ra, &ep_dec) != 5) {
            std::fprintf(stderr, "[err] --eval-params expects phi0,F0,F1,RA_hr,DEC_deg\n");
            ws.destroy();
            return 1;
        }
        float h_norm_use = h_norm;
        if (heldout && !fixed_subset.empty()) {
            std::vector<float> w_ho = h_w_f;
            double sw2_ho = sum_w2;
            for (int idx : fixed_subset) {
                double wi = data.h_weights[idx];
                sw2_ho -= wi * wi;
                w_ho[idx] = 0.0f;
            }
            h_norm_use = static_cast<float>(2.0 / std::max(1e-6, sw2_ho));
            cudaMemcpy(ws.d_w_hstat, w_ho.data(), w_ho.size() * sizeof(float), cudaMemcpyHostToDevice);
        }
        double pvec[5] = {ep_phi0, ep_f0, ep_f1, ep_f0 * (ep_ra - data.alpha0_hr), ep_f0 * (ep_dec - data.delta0_deg)};
        CandidateP c{};
        for (int k = 0; k < 5; ++k) c.p[k] = f72_from_double(pvec[k]);
        cudaMemcpy(ws.d_phys_cands, &c, sizeof(CandidateP), cudaMemcpyHostToDevice);
        gpu_eval_htest_kernel<<<1, 128>>>(ws.d_phys_cands, 1, ws.d_S_hstat, ws.d_w_hstat, data.n_hstat, h_norm_use, ws.d_H_out);
        gpu_eval_htest_detail_kernel<<<1, 128>>>(ws.d_phys_cands, ws.d_S_hstat, ws.d_w_hstat, data.n_hstat, h_norm_use, ws.d_H_detail);
        float h_val = 0.0f;
        HTestDetail det{};
        cudaMemcpy(&h_val, ws.d_H_out, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&det, ws.d_H_detail, sizeof(HTestDetail), cudaMemcpyDeviceToHost);
        std::printf("[eval] H=%.6f (detail=%.6f, best_m=%d) | F0=%.15f | H1..H5=[%.4f, %.4f, %.4f, %.4f, %.4f]\n",
                    h_val, det.h_max, det.best_m, ep_f0,
                    det.h_branches[0], det.h_branches[1], det.h_branches[2], det.h_branches[3], det.h_branches[4]);
        if (!out_json.empty()) {
            std::ofstream jf(out_json);
            if (jf) {
                char buf[4096];
                std::snprintf(
                    buf, sizeof(buf),
                    "{\"mode\":\"eval_params\",\"input\":\"%s\",\"gpu\":\"%s\",\"heldout\":%s,\"hstat_n\":%d,"
                    "\"best_H\":%.6f,\"best_m\":%d,\"phi0\":%.17g,\"F0\":%.17g,\"F1\":%.17g,"
                    "\"RA_hr\":%.17g,\"DEC_deg\":%.17g,\"epoch_mjd\":%.17g,"
                    "\"p_vec\":[%.17g,%.17g,%.17g,%.17g,%.17g],"
                    "\"H_branches\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                    "\"harmonics_re\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                    "\"harmonics_im\":[%.6f,%.6f,%.6f,%.6f,%.6f]}\n",
                    input_path.c_str(), prop.name, (heldout && !fixed_subset.empty()) ? "true" : "false", data.n_hstat,
                    h_val, det.best_m, ep_phi0, ep_f0, ep_f1, ep_ra, ep_dec, data.epoch_mjd,
                    pvec[0], pvec[1], pvec[2], pvec[3], pvec[4],
                    det.h_branches[0], det.h_branches[1], det.h_branches[2], det.h_branches[3], det.h_branches[4],
                    det.re[0], det.re[1], det.re[2], det.re[3], det.re[4],
                    det.im[0], det.im[1], det.im[2], det.im[3], det.im[4]);
                jf << buf;
            }
        }
        ws.destroy();
        return 0;
    }

    SearchPriors priors;
    priors.sigma_f    = sigma_f;
    priors.sigma_fdot = sigma_fdot;
    priors.sigma_f_da = (sigma_pos / 15.0) * sigma_f;
    priors.sigma_f_dd = sigma_pos * sigma_f;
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

    // Async multi-thread ring buffer prefetching CPU QR+LLL+BKZ ahead of GPU sieving
    // so faster GPUs (L4/A100) stay 100% saturated with zero CPU prep stalls.
    auto launch_prep = [&](int t) {
        return std::async(std::launch::async, [&, t]() {
            PreparedLattice lat;
            prepare_lattice_f128(data, make_subset(t), priors, lat, bkz_beta, bkz_tours);
            return lat;
        });
    };

    auto wall_now = []() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    };
    double run_t0 = wall_now();

    std::deque<std::future<PreparedLattice>> prep_q;
    int next_sched = 0;
    int init_fill = std::min(trials, prefetch);
    for (int i = 0; i < init_fill; ++i) prep_q.push_back(launch_prep(next_sched++));

    int trials_run = 0;
    double sum_sieve_ms = 0.0;
    bool locked_on = false;
    uint64_t best_seed = seed_start;
    double best_p[5] = {0, 0, 0, 0, 0};
    f72    best_p_f72[5] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
    float best_norm = 0.0f;
    std::vector<int> best_subset;
    HTestDetail best_detail{};

    for (int t = 0; t < trials; ++t) {
        uint64_t seed = seed_start + static_cast<uint64_t>(t);
        PreparedLattice lat = prep_q.front().get();
        prep_q.pop_front();
        if (next_sched < trials) prep_q.push_back(launch_prep(next_sched++));

        if (lat.u_overflow) {
            std::printf("[trial %3d | seed=%llu] SKIP: U int64 overflow\n", t + 1, (unsigned long long)seed);
            continue;
        }

        float h_norm_use = h_norm;
        if (heldout) {
            std::vector<float> w_ho = h_w_f;
            double sw2_ho = sum_w2;
            for (int idx : lat.subset_idx) {
                double wi = data.h_weights[idx];
                sw2_ho -= wi * wi;
                w_ho[idx] = 0.0f;
            }
            h_norm_use = static_cast<float>(2.0 / std::max(1e-6, sw2_ho));
            cudaMemcpy(ws.d_w_hstat, w_ho.data(), w_ho.size() * sizeof(float), cudaMemcpyHostToDevice);
        }

        SieveRunSummary res;
        run_gpu_pump_sieve_and_htest(
            ws, lat.R_f32, lat.U_i64, lat.UF_f72, lat.gh_radii,
            data.n_hstat, h_norm_use, l_start, l_stop,
            seed, min_f, verbose, res);
        ++trials_run;
        sum_sieve_ms += res.sieve_ms;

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

        if (res.best_H > global_best_H) {
            global_best_H = res.best_H;
            best_seed = seed;
            best_norm = res.best_norm;
            best_subset = lat.subset_idx;
            best_detail = res.best_detail;
            for (int k = 0; k < 5; ++k) {
                best_p[k] = res.best_p[k];
                best_p_f72[k] = res.best_p_f72[k];
            }
        }
        if (res.best_H >= h_thresh) {
            locked_on = true;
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

    // Drain any in-flight background prep futures cleanly before exit
    while (!prep_q.empty()) {
        prep_q.front().wait();
        prep_q.pop_front();
    }

    double run_wall_s = wall_now() - run_t0;
    if (!out_json.empty()) {
        double f0 = best_p[1];
        double ra_hr = (std::fabs(f0) > 1e-12) ? (data.alpha0_hr + best_p[3] / f0) : data.alpha0_hr;
        double dec_d = (std::fabs(f0) > 1e-12) ? (data.delta0_deg + best_p[4] / f0) : data.delta0_deg;
        std::ofstream jf(out_json);
        if (jf) {
            char buf[6144];
            std::snprintf(
                buf, sizeof(buf),
                "{\"input\":\"%s\",\"gpu\":\"%s\",\"trials_run\":%d,\"trials_max\":%d,"
                "\"h_thresh\":%.4f,\"hstat_n\":%d,\"pool_n\":%d,\"db_size\":%d,"
                "\"mjd_min\":%.6f,\"mjd_max\":%.6f,"
                "\"heldout\":%s,\"sigma_f\":%.1f,\"sigma_fdot\":%.3e,\"sigma_pos\":%.4f,"
                "\"locked_on\":%s,\"best_H\":%.6f,\"best_m\":%d,\"best_seed\":%llu,\"best_norm\":%.5f,"
                "\"phi0\":%.17g,\"F0\":%.17g,\"F1\":%.17g,\"RA_hr\":%.17g,\"DEC_deg\":%.17g,"
                "\"epoch_mjd\":%.17g,\"p_vec\":[%.17g,%.17g,%.17g,%.17g,%.17g],"
                "\"p_f72\":[[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g]],"
                "\"H_branches\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                "\"harmonics_re\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                "\"harmonics_im\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                "\"wall_s\":%.2f,\"avg_sieve_ms\":%.1f,\"best_subset\":[",
                input_path.c_str(), prop.name, trials_run, trials,
                h_thresh, data.n_hstat, static_cast<int>(data.pool_120.size()), db_size,
                mjd_min, mjd_max,
                heldout ? "true" : "false", sigma_f, sigma_fdot, sigma_pos,
                locked_on ? "true" : "false", global_best_H, best_detail.best_m, (unsigned long long)best_seed, best_norm,
                best_p[0], f0, best_p[2], ra_hr, dec_d,
                data.epoch_mjd, best_p[0], best_p[1], best_p[2], best_p[3], best_p[4],
                best_p_f72[0].hi, best_p_f72[0].mid, best_p_f72[0].lo,
                best_p_f72[1].hi, best_p_f72[1].mid, best_p_f72[1].lo,
                best_p_f72[2].hi, best_p_f72[2].mid, best_p_f72[2].lo,
                best_p_f72[3].hi, best_p_f72[3].mid, best_p_f72[3].lo,
                best_p_f72[4].hi, best_p_f72[4].mid, best_p_f72[4].lo,
                best_detail.h_branches[0], best_detail.h_branches[1], best_detail.h_branches[2], best_detail.h_branches[3], best_detail.h_branches[4],
                best_detail.re[0], best_detail.re[1], best_detail.re[2], best_detail.re[3], best_detail.re[4],
                best_detail.im[0], best_detail.im[1], best_detail.im[2], best_detail.im[3], best_detail.im[4],
                run_wall_s,
                sum_sieve_ms / std::max(1, trials_run));
            jf << buf;
            for (size_t bi = 0; bi < best_subset.size(); ++bi) {
                if (bi > 0) jf << ",";
                jf << best_subset[bi];
            }
            jf << "]}\n";
        }
    }

    ws.destroy();
    return 0;
}
