#pragma once
// gpu_torus.hpp — 100% Pure-CUDA (FP64_OPS = 0, Zero CPU Compute Threads!) Zero-Lattice Unit-Circle Torus
// Heterodyne C2R cuFFT + 18-Block f72 Zoom + 84-Bit Ozaki INT8-IMMA Tensor-Core Coherent Pulsar Hunter
// Supports 4D (F0, F1), 5D (+F2 Timing-Noise / Young Pulsar Braking), and 7D Spider-Binary MSP Modes!

#include "df64.cuh"
#include "gpu_htest.cuh"
#include "lattice_prep.hpp"

namespace fermilattice {

struct TorusSearchConfig {
    float  f_min_hz        = 0.0f;
    float  f_max_hz        = 320.0f;
    float  f1_min          = -1.0e-13f; // default spin-down floor for <160 Hz (auto -2.5e-14 for >=160 Hz unless overridden)
    float  f1_max          = 2.0e-15f;
    bool   user_set_f1     = false;
    float  f2_max          = 0.0f;      // >0 activates 5D (+F2) orthogonal Legendre + 6-col Ozaki INT8 zoom!
    double target_ra_hr    = 0.0;
    double target_dec_deg  = 0.0;
    bool   has_sky_override = false;
    float  h_thresh        = 150.0f;

    // 7D Spider-Binary mode (activated when binary_pb_sec > 0)
    double binary_pb_sec   = 0.0;
    double binary_tasc_sec = 0.0;       // barycentric seconds relative to dataset PEPOCH
    float  binary_a1_min   = 0.02f;     // lt-s
    float  binary_a1_max   = 0.15f;     // lt-s
    float  binary_a1_step  = 0.0012f;   // lt-s
    bool   verbose         = false;
};

struct TorusSearchResult {
    bool        locked_on    = false;
    float       best_H       = 0.0f;
    float       best_stage1_sigma = 0.0f;
    double      best_f0      = 0.0;
    double      best_f1      = 0.0;
    double      best_f2      = 0.0;
    double      ra_hr        = 0.0;
    double      dec_deg      = 0.0;
    double      best_a1_lts  = 0.0;
    double      best_pb_sec  = 0.0;
    double      best_tasc_sec = 0.0;
    f72         best_p_f72[5] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
    HTestDetail best_detail{};
    double      stage1_ms    = 0.0;
    double      zoom_ms      = 0.0;
    double      wall_s       = 0.0;
    int         bands_run    = 0;
    long long   total_ffts   = 0;
};

bool run_gpu_torus_search(
    const FermiBaryData& data,
    const TorusSearchConfig& cfg,
    TorusSearchResult& out);

} // namespace fermilattice
