// fermi_lattice.cu — 100% Pure-CUDA End-to-End Tensor-Core Lattice-Based Fermi-LAT Blind Pulsar Hunter
// Implements & GPU-accelerates Pook-Kolb, Gazith, Clark, Agrell, Zackay & Allen (PRL 137, 211201, Nov 2026).

#include "df64.cuh"
#include "gpu_htest.cuh"
#include "gpu_ozaki_htest.cuh"
#include "gpu_lattice_prep.cuh"
#include "gpu_sieve.cuh"
#include "gpu_torus.hpp"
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
        "  --shape <sphere|ellipsoid|torus>\n"
        "                       Search geometry: 'sphere' (PRL 80D lattice, default), 'ellipsoid' (w^4 + slack\n"
        "                       anisotropic pure-GPU lattice), or 'torus' (Zero-Lattice C2R cuFFT + 84-bit Ozaki-TC)\n"
        "  --htest <ozaki|f72>  H-test engine: 'ozaki' (84-bit INT8-IMMA Tensor-Core, default) or 'f72' (scalar)\n"
        "  --prep <gpu|cpu>     Basis prep engine: 'gpu' (100%% pure-CUDA f96 batched, default) or 'cpu' (__float128)\n"
        "  --sieve <int8|fp16>  Tensor-Core sieve precision: 'int8' (IMMA 120/838 TOPS fused, default) or 'fp16' (WMMA)\n"
        "  --prep-batch <int>   Concurrent GPU SM blocks per basis-prep batch (default: GPU SM count)\n"
        "  --subset-file <txt>  Exact 80 photon indices (e.g. results/J0533_verify_subset.txt)\n"
        "  --seed <int>         Starting RNG seed (default: 3434)\n"
        "  --trials <int>       Number of 80-of-pool trials (default: 1)\n"
        "  --pool-size <int>    Top-weighted photon pool to sample 80 from (default: 120; auto >=140 on ellipsoid)\n"
        "  --hstat-n <int>      Top-weighted photons for H-test (default: 1000)\n"
        "  --sigma-f <float>    Frequency prior sigma_f in Hz (default: 300.0)\n"
        "  --sigma-fdot <float> Spindown prior sigma_fdot in Hz/s (default: 1e-14)\n"
        "  --sigma-pos <float>  Sky-position prior in degrees (default: 0.05)\n"
        "  --min-f <float>      Minimum physical frequency in Hz (default: 0.000176)\n"
        "  --max-f <float>      Maximum physical frequency in Hz (default: 5000.0, 0=unlimited)\n"
        "  --max-sky-deg <flt>  Maximum angular sky offset from ROI center in deg (default: 2.5, <0=disable)\n"
        "  --polish             Enable sub-grid 4D GPU H-test polish on top-16 candidates (~0.3 ms/trial)\n"
        "  --no-polish          Disable sub-grid polish (default: raw lattice points)\n"
        "  --legacy-ra-prior    Use legacy unscaled RA prior (omits 1/cos(DEC0) isotropic sky factor)\n"
        "  --db-size <int>      Max GPU sieve database size (default: 65536)\n"
        "  --l-start <int>      Starting pump-up index l (default: 42 -> dim=38)\n"
        "  --l-stop <int>       Stop sieve index l (default: 1 -> dim=79, auto-dedupes b0=0.1)\n"
        "  --bkz <int>          BKZ block size (default: 24, 0=LLL only)\n"
        "  --bkz-tours <int>    BKZ tours (default: 6)\n"
        "  --h-thresh <float>   Stop early when H >= threshold (default: 150.0)\n"
        "  --heldout            Evaluate unbiased H-test excluding the 80 lattice photons\n"
        "  --prefetch <int>     Parallel CPU lattice prep threads when --prep cpu (default: 4)\n"
        "  --out-json <path>    Write JSON summary record for this target run\n"
        "  --eval-params <csv>  Score a single fixed candidate phi0,F0,F1,RA_hr,DEC_deg on GPU and exit\n"
        "  --mjd-min <float>    Minimum MJD time window (default: 0)\n"
        "  --mjd-max <float>    Maximum MJD time window (default: 1e9)\n"
        "  --torus-f-min <flt>  Torus cuFFT minimum frequency in Hz (default: 0.0)\n"
        "  --torus-f-max <flt>  Torus cuFFT maximum frequency in Hz (default: 320.0)\n"
        "  --torus-f1-min <flt> Torus cuFFT spin-down floor in Hz/s (default: -1.0e-13)\n"
        "  --torus-f1-max <flt> Torus cuFFT spin-down ceiling in Hz/s (default: +2.0e-15)\n"
        "  --torus-f2-max <flt> Activate 5D (+F2) Torus zoom over [-F2_max, +F2_max] Hz/s^2 (default: 0)\n"
        "  --torus-ra-hr <flt>  Counterpart RA override in hours for --shape torus\n"
        "  --torus-dec-deg <f>  Counterpart DEC override in degrees for --shape torus\n"
        "  --torus-sky-radius-deg <f>\n"
        "                       Activate 6D A2 Honeycomb Blind-Sky Grid + Ozaki Sky Polish within radius <f> deg\n"
        "  --torus-harmonics <1..4>\n"
        "                       Zero-extra-FFT lag-stretched harmonic folding order in C2R scatter (default: 3)\n"
        "  --torus-deep         Deep whisper follow-up (Top-128 chunks -> 262,144 84-bit Ozaki coherent cands)\n"
        "  --binary-pb <sec>    Activate 7D Spider-Binary Torus mode with optical orbital period Pb in s\n"
        "  --binary-tasc <sec>  Optical epoch of ascending node T_asc in barycentric s relative to PEPOCH\n"
        "  --binary-a1-min <f>  Minimum projected semi-major axis a1 in lt-s (default: 0.02)\n"
        "  --binary-a1-max <f>  Maximum projected semi-major axis a1 in lt-s (default: 0.15)\n"
        "  --binary-full-orbit  Sweep all 360 deg of unknown T_asc via A2 hexagonal (X, Y) orbital templates\n"
        "  --binary-orb-step <f>Hexagonal orbital step in lt-s for --binary-full-orbit (default: 0.0020)\n"
        "  --verbose            Print pump-up progress per level\n",
        prog);
}

int main(int argc, char** argv) {
    std::string input_path;
    std::string subset_file;
    std::string out_json;
    std::string eval_params_str;
    std::string prep_mode  = "gpu";
    std::string sieve_mode = "int8";
    std::string shape_mode = "sphere";
    std::string htest_mode = "ozaki";
    TorusSearchConfig torus_cfg;
    bool user_set_pool = false;
    uint64_t seed_start = 3434;
    int trials     = 1;
    int pool_size  = 120;
    int hstat_n    = 1000;
    int db_size    = 65536;
    int l_start    = 42;
    int l_stop     = 1;
    int bkz_beta   = 24;
    int bkz_tours  = 6;
    int prefetch   = 4;
    int prep_batch = 0; // 0 = auto (GPU SM count)
    float h_thresh    = 150.0f;
    float min_f       = 0.000176f;
    float max_f       = 5000.0f;
    float max_sky_deg = 2.5f;
    double sigma_f    = 300.0;
    double sigma_fdot = 1e-14;
    double sigma_pos  = 0.05;
    double mjd_min    = 0.0;
    double mjd_max    = 1e9;
    bool heldout         = false;
    bool polish          = false;
    bool legacy_ra_prior = false;
    bool verbose         = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* nm) {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", nm); std::exit(1); }
            return argv[++i];
        };
        if (a == "--input")            input_path      = need("--input");
        else if (a == "--shape")       shape_mode      = need("--shape");
        else if (a == "--htest")       htest_mode      = need("--htest");
        else if (a == "--prep")        prep_mode       = need("--prep");
        else if (a == "--sieve")       sieve_mode      = need("--sieve");
        else if (a == "--prep-batch")  prep_batch      = std::atoi(need("--prep-batch"));
        else if (a == "--subset-file") subset_file     = need("--subset-file");
        else if (a == "--out-json")    out_json        = need("--out-json");
        else if (a == "--eval-params") eval_params_str = need("--eval-params");
        else if (a == "--seed")        seed_start      = std::strtoull(need("--seed"), nullptr, 10);
        else if (a == "--trials")      trials          = std::atoi(need("--trials"));
        else if (a == "--pool-size")   { pool_size     = std::atoi(need("--pool-size")); user_set_pool = true; }
        else if (a == "--hstat-n")     hstat_n         = std::atoi(need("--hstat-n"));
        else if (a == "--sigma-f")     sigma_f         = std::strtod(need("--sigma-f"), nullptr);
        else if (a == "--sigma-fdot")  sigma_fdot      = std::strtod(need("--sigma-fdot"), nullptr);
        else if (a == "--sigma-pos")   sigma_pos       = std::strtod(need("--sigma-pos"), nullptr);
        else if (a == "--min-f")       min_f           = std::strtof(need("--min-f"), nullptr);
        else if (a == "--max-f")       max_f           = std::strtof(need("--max-f"), nullptr);
        else if (a == "--max-sky-deg") max_sky_deg     = std::strtof(need("--max-sky-deg"), nullptr);
        else if (a == "--db-size")     db_size         = std::atoi(need("--db-size"));
        else if (a == "--l-start")     l_start         = std::atoi(need("--l-start"));
        else if (a == "--l-stop")      l_stop          = std::atoi(need("--l-stop"));
        else if (a == "--bkz")         bkz_beta        = std::atoi(need("--bkz"));
        else if (a == "--bkz-tours")   bkz_tours       = std::atoi(need("--bkz-tours"));
        else if (a == "--prefetch")    prefetch        = std::max(1, std::atoi(need("--prefetch")));
        else if (a == "--h-thresh")    h_thresh        = std::strtof(need("--h-thresh"), nullptr);
        else if (a == "--mjd-min")     mjd_min         = std::strtod(need("--mjd-min"), nullptr);
        else if (a == "--mjd-max")     mjd_max         = std::strtod(need("--mjd-max"), nullptr);
        else if (a == "--torus-f-min") torus_cfg.f_min_hz = std::strtof(need("--torus-f-min"), nullptr);
        else if (a == "--torus-f-max") torus_cfg.f_max_hz = std::strtof(need("--torus-f-max"), nullptr);
        else if (a == "--torus-f1-min") { torus_cfg.f1_min = std::strtof(need("--torus-f1-min"), nullptr); torus_cfg.user_set_f1 = true; }
        else if (a == "--torus-f1-max") { torus_cfg.f1_max = std::strtof(need("--torus-f1-max"), nullptr); torus_cfg.user_set_f1 = true; }
        else if (a == "--torus-f2-max") torus_cfg.f2_max = std::strtof(need("--torus-f2-max"), nullptr);
        else if (a == "--torus-ra-hr")  { torus_cfg.target_ra_hr = std::strtod(need("--torus-ra-hr"), nullptr); torus_cfg.has_sky_override = true; }
        else if (a == "--torus-dec-deg"){ torus_cfg.target_dec_deg = std::strtod(need("--torus-dec-deg"), nullptr); torus_cfg.has_sky_override = true; }
        else if (a == "--torus-sky-radius-deg") torus_cfg.sky_radius_deg = std::strtof(need("--torus-sky-radius-deg"), nullptr);
        else if (a == "--torus-harmonics") torus_cfg.harmonics_stack = std::atoi(need("--torus-harmonics"));
        else if (a == "--torus-deep")   torus_cfg.deep_followup = true;
        else if (a == "--binary-pb")    torus_cfg.binary_pb_sec = std::strtod(need("--binary-pb"), nullptr);
        else if (a == "--binary-tasc")  torus_cfg.binary_tasc_sec = std::strtod(need("--binary-tasc"), nullptr);
        else if (a == "--binary-a1-min") torus_cfg.binary_a1_min = std::strtof(need("--binary-a1-min"), nullptr);
        else if (a == "--binary-a1-max") torus_cfg.binary_a1_max = std::strtof(need("--binary-a1-max"), nullptr);
        else if (a == "--binary-full-orbit") torus_cfg.binary_full_orbit = true;
        else if (a == "--binary-orb-step") torus_cfg.binary_orb_step = std::strtof(need("--binary-orb-step"), nullptr);
        else if (a == "--heldout")     heldout         = true;
        else if (a == "--polish")      polish          = true;
        else if (a == "--no-polish")   polish          = false;
        else if (a == "--legacy-ra-prior") legacy_ra_prior = true;
        else if (a == "--verbose")     verbose         = true;
        else { print_usage(argv[0]); return 1; }
    }
    if (input_path.empty() ||
        (shape_mode != "sphere" && shape_mode != "ellipsoid" && shape_mode != "torus") ||
        (htest_mode != "ozaki" && htest_mode != "f72") ||
        (prep_mode != "gpu" && prep_mode != "cpu") ||
        (sieve_mode != "int8" && sieve_mode != "fp16")) {
        print_usage(argv[0]);
        return 1;
    }
    if (shape_mode == "ellipsoid") {
        prep_mode = "gpu"; // Shape 2 runs 100% pure-GPU!
        if (!user_set_pool && pool_size < 140) pool_size = 140;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const bool use_gpu_prep = (prep_mode == "gpu") && eval_params_str.empty();
    const int eff_prep_batch = use_gpu_prep
        ? std::max(1, std::min(trials, (prep_batch > 0 ? prep_batch : prop.multiProcessorCount)))
        : 0;

    std::printf("===========================================================================\n");
    std::printf("  fermi-lattice-gpu — Pure-CUDA Tensor-Core Fermi-LAT Blind Pulsar Hunter\n");
    std::printf("  GPU: %s (%d SMs, %.0f MB VRAM, sm_%d%d) | FP64_OPS = 0\n",
                prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0),
                prop.major, prop.minor);
    std::printf("  Shape: %s | Prep: %s%s | Sieve: %s-TC | H-Test: %s | DB=%d | l=%d->%d | BKZ-%d | sf=%.1fHz sfd=%.1e pos=%.3fd%s%s\n",
                shape_mode.c_str(),
                use_gpu_prep ? "PURE-GPU f96" : "CPU __float128",
                use_gpu_prep ? (" (batch=" + std::to_string(eff_prep_batch) + ")").c_str() : "",
                (sieve_mode == "int8" ? "INT8-IMMA" : "FP16-WMMA"),
                (htest_mode == "ozaki" ? "84b-OZAKI-INT8" : "72b-SCALAR"),
                db_size, l_start, l_stop, bkz_beta, sigma_f, sigma_fdot, sigma_pos,
                heldout ? " | HELDOUT-H" : "",
                polish ? " | 4D-POLISH" : "");
    std::printf("===========================================================================\n");

    FermiBaryData data;
    if (!load_fermi_bary_bin(input_path, data, hstat_n, pool_size, mjd_min, mjd_max)) return 1;
    std::printf("[data] Loaded %d photons (top %d for H-test, pool=%zu) | RA0=%.6fh DEC0=%.6fd Epoch=%.6f\n",
                data.n_total, data.n_hstat, data.pool_120.size(),
                data.alpha0_hr, data.delta0_deg, data.epoch_mjd);

    if (shape_mode == "torus" && eval_params_str.empty()) {
        torus_cfg.h_thresh = h_thresh;
        torus_cfg.verbose  = verbose;
        const char* tmode_str = torus_cfg.binary_pb_sec > 0.0
            ? (torus_cfg.binary_full_orbit ? "7D 360-DEG BLIND-ORBIT SPIDER" : "7D SPIDER-BINARY")
            : (torus_cfg.sky_radius_deg > 0.0f ? "6D HONEYCOMB BLIND-SKY"
               : (torus_cfg.f2_max > 0.0f ? "5D (+F2 TIMING-NOISE)" : "4D ADAPTIVE C2R-cuFFT"));
        std::printf("[torus] Mode: %s | Band=[%.1f..%.1f Hz] | HarmStack=%d%s | H-Test: 84-Bit Ozaki INT8-IMMA | 0 CPU threads\n",
                    tmode_str, torus_cfg.f_min_hz, torus_cfg.f_max_hz,
                    std::max(1, std::min(4, torus_cfg.harmonics_stack)),
                    torus_cfg.deep_followup ? " | DEEP-262K" : "");
        TorusSearchResult tres;
        if (!run_gpu_torus_search(data, torus_cfg, tres)) {
            std::fprintf(stderr, "[torus] GPU Torus search failed (OOM or cuFFT plan error)\n");
            return 1;
        }
        if (!out_json.empty()) {
            double mjd_lo = data.h_mjds.empty() ? 0.0 : *std::min_element(data.h_mjds.begin(), data.h_mjds.end());
            double mjd_hi = data.h_mjds.empty() ? 0.0 : *std::max_element(data.h_mjds.begin(), data.h_mjds.end());
            double p0 = f72_to_double(tres.best_p_f72[0]);
            double p1 = f72_to_double(tres.best_p_f72[1]);
            double p2 = f72_to_double(tres.best_p_f72[2]);
            double p3 = f72_to_double(tres.best_p_f72[3]);
            double p4 = f72_to_double(tres.best_p_f72[4]);
            std::ofstream jf(out_json);
            if (jf) {
                char buf[6144];
                std::snprintf(
                    buf, sizeof(buf),
                    "{\"input\":\"%s\",\"gpu\":\"%s\",\"shape\":\"torus\",\"htest_mode\":\"ozaki\","
                    "\"harmonics_stack\":%d,\"deep_followup\":%s,\"sky_radius_deg\":%.5f,"
                    "\"sky_hex_points\":%d,\"binary_full_orbit\":%s,\"orbit_hex_templates\":%d,"
                    "\"bands_run\":%d,\"total_ffts\":%lld,\"h_thresh\":%.4f,\"hstat_n\":%d,"
                    "\"mjd_min\":%.6f,\"mjd_max\":%.6f,"
                    "\"locked_on\":%s,\"best_H\":%.6f,\"best_m\":%d,\"stage1_sigma\":%.4f,"
                    "\"phi0\":%.17g,\"F0\":%.17g,\"F1\":%.17g,\"F2\":%.17g,"
                    "\"RA_hr\":%.17g,\"DEC_deg\":%.17g,\"epoch_mjd\":%.17g,"
                    "\"binary_a1_lts\":%.9g,\"binary_pb_sec\":%.12g,\"binary_tasc_sec\":%.12g,"
                    "\"p_vec\":[%.17g,%.17g,%.17g,%.17g,%.17g],"
                    "\"p_f72\":[[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g],[%.17g,%.17g,%.17g]],"
                    "\"H_branches\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                    "\"harmonics_re\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                    "\"harmonics_im\":[%.6f,%.6f,%.6f,%.6f,%.6f],"
                    "\"wall_s\":%.3f,\"stage1_ms\":%.2f,\"zoom_ms\":%.2f}\n",
                    input_path.c_str(), prop.name,
                    tres.harmonics_used, torus_cfg.deep_followup ? "true" : "false", torus_cfg.sky_radius_deg,
                    tres.sky_hex_points, torus_cfg.binary_full_orbit ? "true" : "false", tres.orbit_hex_templates,
                    tres.bands_run, tres.total_ffts, h_thresh, data.n_hstat,
                    mjd_lo, mjd_hi,
                    tres.locked_on ? "true" : "false", tres.best_H, tres.best_detail.best_m, tres.best_stage1_sigma,
                    p0, tres.best_f0, tres.best_f1, tres.best_f2,
                    tres.ra_hr, tres.dec_deg, data.epoch_mjd,
                    tres.best_a1_lts, tres.best_pb_sec, tres.best_tasc_sec,
                    p0, p1, p2, p3, p4,
                    tres.best_p_f72[0].hi, tres.best_p_f72[0].mid, tres.best_p_f72[0].lo,
                    tres.best_p_f72[1].hi, tres.best_p_f72[1].mid, tres.best_p_f72[1].lo,
                    tres.best_p_f72[2].hi, tres.best_p_f72[2].mid, tres.best_p_f72[2].lo,
                    tres.best_p_f72[3].hi, tres.best_p_f72[3].mid, tres.best_p_f72[3].lo,
                    tres.best_p_f72[4].hi, tres.best_p_f72[4].mid, tres.best_p_f72[4].lo,
                    tres.best_detail.h_branches[0], tres.best_detail.h_branches[1], tres.best_detail.h_branches[2], tres.best_detail.h_branches[3], tres.best_detail.h_branches[4],
                    tres.best_detail.re[0], tres.best_detail.re[1], tres.best_detail.re[2], tres.best_detail.re[3], tres.best_detail.re[4],
                    tres.best_detail.im[0], tres.best_detail.im[1], tres.best_detail.im[2], tres.best_detail.im[3], tres.best_detail.im[4],
                    tres.wall_s, tres.stage1_ms, tres.zoom_ms);
                jf << buf;
            }
        }
        return 0;
    }

    GpuSieveWorkspace ws;
    if (!ws.init(db_size, data.n_hstat, eff_prep_batch)) {
        std::fprintf(stderr, "[gpu] Workspace init failed (OOM or cuBLAS error)\n");
        return 1;
    }

    std::vector<f72>   h_S_f72(static_cast<size_t>(5) * data.n_hstat);
    std::vector<float> h_w_f(data.n_hstat);
    double sum_w2 = 0.0;
    double s_min[5] = {0, 1e99, 1e99, 1e99, 1e99};
    double s_max[5] = {0, -1e99, -1e99, -1e99, -1e99};
    for (int i = 0; i < data.n_hstat; ++i) {
        h_w_f[i] = static_cast<float>(data.h_weights[i]);
        sum_w2 += data.h_weights[i] * data.h_weights[i];
        for (int p = 0; p < 5; ++p) {
            double sv = data.h_S[p * data.n_hstat + i];
            h_S_f72[p * data.n_hstat + i] = f72_from_double(sv);
            if (p >= 1) {
                if (sv < s_min[p]) s_min[p] = sv;
                if (sv > s_max[p]) s_max[p] = sv;
            }
        }
    }
    float h_norm = static_cast<float>(2.0 / sum_w2);
    cudaMemcpy(ws.d_S_hstat, h_S_f72.data(), h_S_f72.size() * sizeof(f72), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_w_hstat_base, h_w_f.data(), h_w_f.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_w_hstat, h_w_f.data(), h_w_f.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_h_norm, &h_norm, sizeof(float), cudaMemcpyHostToDevice);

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
        if (heldout && !fixed_subset.empty()) {
            int* d_sub_tmp = nullptr;
            cudaMalloc(reinterpret_cast<void**>(&d_sub_tmp), kDim * sizeof(int));
            cudaMemcpy(d_sub_tmp, fixed_subset.data(), kDim * sizeof(int), cudaMemcpyHostToDevice);
            gpu_build_heldout_weights_kernel<<<1, 256>>>(
                ws.d_w_hstat_base, data.n_hstat, d_sub_tmp, 1, ws.d_w_hstat, ws.d_h_norm);
            cudaFree(d_sub_tmp);
        }
        double pvec[5] = {ep_phi0, ep_f0, ep_f1, ep_f0 * (ep_ra - data.alpha0_hr), ep_f0 * (ep_dec - data.delta0_deg)};
        CandidateP c{};
        for (int k = 0; k < 5; ++k) c.p[k] = f72_from_double(pvec[k]);
        int one_cand = 1;
        cudaMemcpy(ws.d_phys_cands, &c, sizeof(CandidateP), cudaMemcpyHostToDevice);
        cudaMemcpy(ws.d_n_phys, &one_cand, sizeof(int), cudaMemcpyHostToDevice);
        gpu_eval_htest_kernel<<<1, 128>>>(
            ws.d_phys_cands, ws.d_n_phys, 1, ws.d_S_hstat, ws.d_w_hstat, data.n_hstat, ws.d_h_norm, ws.d_H_out);
        gpu_select_topk_htest_kernel<<<1, 256>>>(
            ws.d_phys_cands, ws.d_H_out, ws.d_n_phys, 1, 1, ws.d_topk_cands, ws.d_topk_H, ws.d_n_topk);
        gpu_eval_best_topk_detail_kernel<<<1, 128>>>(
            ws.d_topk_cands, ws.d_topk_H, ws.d_n_topk, ws.d_S_hstat, ws.d_w_hstat, data.n_hstat,
            ws.d_h_norm, ws.d_win_cand, ws.d_H_detail);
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

    // Isotropic celestial-sphere RA sky prior: dRA_hr = dSky_deg / (15 * cos(DEC0))
    const double cos_dec = legacy_ra_prior
        ? 1.0
        : std::max(0.05, std::cos(data.delta0_deg * 3.14159265358979323846 / 180.0));

    SearchPriors priors;
    priors.sigma_f    = sigma_f;
    priors.sigma_fdot = sigma_fdot;
    priors.sigma_f_da = (sigma_pos / (15.0 * cos_dec)) * sigma_f;
    priors.sigma_f_dd = sigma_pos * sigma_f;

    SieveFilterConfig fcfg;
    fcfg.min_f       = min_f;
    fcfg.max_f       = max_f;
    fcfg.dec0_deg    = static_cast<float>(data.delta0_deg);
    fcfg.cos_dec0    = static_cast<float>(std::max(0.05, std::cos(data.delta0_deg * 3.14159265358979323846 / 180.0)));
    fcfg.max_sky_deg = max_sky_deg;
    fcfg.sieve_int8  = (sieve_mode == "int8");
    fcfg.htest_ozaki = (htest_mode == "ozaki");
    fcfg.polish      = polish;
    for (int p = 1; p <= 4; ++p) {
        double span = std::max(1e-12, s_max[p] - s_min[p]);
        fcfg.polish_step[p - 1] = static_cast<float>(0.20 / span);
    }

    auto wall_now = []() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    };
    double run_t0 = wall_now();

    float global_best_H = 0.0f;
    int trials_run = 0;
    double sum_prep_ms  = 0.0;
    double sum_sieve_ms = 0.0;
    double sum_htest_ms = 0.0;
    bool locked_on = false;
    uint64_t best_seed = seed_start;
    double best_p[5] = {0, 0, 0, 0, 0};
    f72    best_p_f72[5] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
    float best_norm = 0.0f;
    std::vector<int> best_subset;
    HTestDetail best_detail{};

    auto record_and_check_trial = [&](int t, uint64_t seed, double prep_ms_slot, const char* prep_tag,
                                      const std::vector<int>& sub_vec, const SieveRunSummary& res) -> bool {
        ++trials_run;
        sum_prep_ms  += prep_ms_slot;
        sum_sieve_ms += res.sieve_ms;
        sum_htest_ms += res.htest_ms;

        double tot_s = (prep_ms_slot + res.sieve_ms + res.htest_ms) * 1e-3;
        std::printf(
            "[trial %3d/%d | seed=%llu] prep=%.3fs (%s) | "
            "GPU_sieve=%.3fs (%d rds) | GPU_H=%.1fms (%d phys) | eff_wall=%.3fs | "
            "norm=[%.3f..%.3f] | best H=%.2f (F0=%.9f Hz)\n",
            t + 1, trials, (unsigned long long)seed,
            prep_ms_slot * 1e-3, prep_tag,
            res.sieve_ms * 1e-3, res.total_rounds,
            res.htest_ms, res.n_phys_cands, tot_s,
            res.min_norm, res.max_norm, res.best_H, res.best_p[1]);
        std::fflush(stdout);

        if (res.best_H > global_best_H) {
            global_best_H = res.best_H;
            best_seed = seed;
            best_norm = res.best_norm;
            best_subset = sub_vec;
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
            return true;
        }
        return false;
    };

    if (use_gpu_prep) {
        // =====================================================================
        // 100% PURE-GPU END-TO-END ENGINE (ZERO CPU WORKER THREADS, FP64_OPS = 0)
        // =====================================================================
        cudaMemcpy(ws.d_pool_120, data.pool_120.data(), data.pool_120.size() * sizeof(int), cudaMemcpyHostToDevice);
        int has_fixed = !fixed_subset.empty() ? 1 : 0;
        if (has_fixed) {
            cudaMemcpy(ws.d_fixed_subset, fixed_subset.data(), kDim * sizeof(int), cudaMemcpyHostToDevice);
        }

        f72 eta0 = f72_from_double(priors.sigma / priors.sigma_phi0);
        f72 eta1 = f72_from_double(priors.sigma / priors.sigma_f);
        f72 eta2 = f72_from_double(priors.sigma / priors.sigma_fdot);
        f72 eta3 = f72_from_double(priors.sigma / priors.sigma_f_da);
        f72 eta4 = f72_from_double(priors.sigma / priors.sigma_f_dd);

        for (int b_start = 0; b_start < trials && !locked_on; b_start += eff_prep_batch) {
            int cur_batch = std::min(eff_prep_batch, trials - b_start);

            double t_p0 = wall_now();
            gpu_prepare_lattice_batch_kernel<<<cur_batch, 128>>>(
                ws.d_S_hstat, ws.d_pool_120, static_cast<int>(data.pool_120.size()), data.n_hstat,
                has_fixed ? ws.d_fixed_subset : nullptr, has_fixed,
                seed_start, b_start, cur_batch,
                eta0, eta1, eta2, eta3, eta4,
                bkz_beta, bkz_tours,
                ws.d_gh_pref, ws.d_prep_scratch, ws.d_prep_slots,
                ws.d_w_hstat_base, (shape_mode == "ellipsoid" ? 1 : 0));
            cudaDeviceSynchronize();
            double batch_prep_ms = (wall_now() - t_p0) * 1e3;
            double per_slot_prep_ms = batch_prep_ms / std::max(1, cur_batch);

            for (int b = 0; b < cur_batch; ++b) {
                int t = b_start + b;
                uint64_t seed = seed_start + static_cast<uint64_t>(t);
                GpuPreparedSlot* d_slot = ws.d_prep_slots + b;

                int h_ovf = 0;
                float h_gh[kDim];
                int h_sub[kDim];
                cudaMemcpy(&h_ovf, &d_slot->u_overflow, sizeof(int), cudaMemcpyDeviceToHost);
                if (h_ovf) {
                    std::printf("[trial %3d | seed=%llu] SKIP: U int64 overflow\n", t + 1, (unsigned long long)seed);
                    continue;
                }
                cudaMemcpy(h_gh, d_slot->gh_radii, sizeof(h_gh), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_sub, d_slot->subset_idx, sizeof(h_sub), cudaMemcpyDeviceToHost);
                std::vector<int> sub_vec(h_sub, h_sub + kDim);

                // Device-side held-out photon weight masking & df64 normalization (0 H2D copy!)
                gpu_build_heldout_weights_kernel<<<1, 256>>>(
                    ws.d_w_hstat_base, data.n_hstat, d_slot->subset_idx, heldout ? 1 : 0, ws.d_w_hstat, ws.d_h_norm);

                // Device-direct sieve & H-test: R_f32, U_i64, UF_f72 NEVER leave VRAM!
                SieveRunSummary res;
                run_gpu_pump_sieve_device_core(
                    ws, d_slot->R_f32, d_slot->U_i64, d_slot->UF_f72, h_gh,
                    data.n_hstat, l_start, l_stop, seed, fcfg, verbose, res);

                if (record_and_check_trial(t, seed, per_slot_prep_ms, "gpu-batch", sub_vec, res)) break;
            }
        }
    } else {
        // =====================================================================
        // ASYNC MULTI-THREAD CPU __float128 PREP MODE (--prep cpu)
        // =====================================================================
        auto make_subset = [&](int t) {
            uint64_t seed = seed_start + static_cast<uint64_t>(t);
            if (!fixed_subset.empty() && t == 0) return fixed_subset;
            // Use exact same splitmix64 Fisher-Yates subset selection as --prep gpu so seed N picks the EXACT same 80 photons!
            int p_len = std::min(128, static_cast<int>(data.pool_120.size()));
            std::vector<int> sub(data.pool_120.begin(), data.pool_120.begin() + p_len);
            uint64_t rng = seed;
            auto host_splitmix64 = [](uint64_t& x) {
                uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            };
            for (int i = 0; i < kDim; ++i) {
                uint64_t r = host_splitmix64(rng);
                int j = i + static_cast<int>(r % static_cast<uint64_t>(p_len - i));
                std::swap(sub[i], sub[j]);
            }
            sub.resize(kDim);
            std::sort(sub.begin(), sub.end());
            return sub;
        };

        auto launch_prep = [&](int t) {
            return std::async(std::launch::async, [&, t]() {
                PreparedLattice lat;
                prepare_lattice_f128(data, make_subset(t), priors, lat, bkz_beta, bkz_tours);
                return lat;
            });
        };

        std::deque<std::future<PreparedLattice>> prep_q;
        int next_sched = 0;
        int init_fill = std::min(trials, prefetch);
        for (int i = 0; i < init_fill; ++i) prep_q.push_back(launch_prep(next_sched++));

        for (int t = 0; t < trials; ++t) {
            uint64_t seed = seed_start + static_cast<uint64_t>(t);
            double tw0 = wall_now();
            PreparedLattice lat = prep_q.front().get();
            double wait_ms = (wall_now() - tw0) * 1e3;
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
                seed, fcfg, verbose, res);

            if (record_and_check_trial(t, seed, wait_ms, (t == 0 ? "cpu-cold" : "cpu-async"), lat.subset_idx, res)) break;
        }

        while (!prep_q.empty()) {
            prep_q.front().wait();
            prep_q.pop_front();
        }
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
                "{\"input\":\"%s\",\"gpu\":\"%s\",\"shape\":\"%s\",\"htest_mode\":\"%s\",\"prep_mode\":\"%s\",\"sieve_mode\":\"%s\",\"prep_batch\":%d,\"polish\":%s,"
                "\"trials_run\":%d,\"trials_max\":%d,"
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
                "\"wall_s\":%.3f,\"avg_prep_ms\":%.2f,\"avg_sieve_ms\":%.2f,\"avg_htest_ms\":%.2f,\"best_subset\":[",
                input_path.c_str(), prop.name, shape_mode.c_str(), htest_mode.c_str(), prep_mode.c_str(), sieve_mode.c_str(), eff_prep_batch, polish ? "true" : "false",
                trials_run, trials,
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
                sum_prep_ms / std::max(1, trials_run),
                sum_sieve_ms / std::max(1, trials_run),
                sum_htest_ms / std::max(1, trials_run));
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
