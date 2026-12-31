#pragma once
// gpu_torus.hpp — 100% Pure-CUDA (FP64_OPS = 0, Zero CPU Compute Threads!) Zero-Lattice Unit-Circle Torus
// Einstein@Home-Class v2.3:
//   - Lag-Stretched Multi-Harmonic C2R cuFFT Folding (m = 1..4 inside a single FFT!)
//   - Deep 128-Whisper -> 262,144-Candidate 84-Bit Ozaki INT8-IMMA Coherent Follow-Up
//   - Hexagonal (A2) Honeycomb Blind-Sky Grid + 6D Joint (F0, F1, RA, Dec) Ozaki Tensor-Core Sky Polish
//   - 5D (+F2) Timing-Noise / Young Pulsar Braking Mode
//   - 7D Spider-Binary MSP Mode (both narrow optical T_asc AND full 360-deg unknown-T_asc A2 hex orbit!)

#include "df64.cuh"
#include "gpu_htest.cuh"
#include "lattice_prep.hpp"

namespace fermilattice {

struct TorusSearchConfig {
    float  f_min_hz          = 0.0f;
    float  f_max_hz          = 320.0f;
    float  f1_min            = -1.0e-13f; // default spin-down floor for <160 Hz (auto -2.5e-14 for >=160 Hz unless overridden)
    float  f1_max            = 2.0e-15f;
    bool   user_set_f1       = false;
    float  f2_max            = 0.0f;      // >0 activates 5D (+F2) orthogonal Legendre + 6-col Ozaki INT8 zoom!
    double target_ra_hr      = 0.0;
    double target_dec_deg    = 0.0;
    bool   has_sky_override  = false;
    float  sky_radius_deg    = 0.0f;      // >0 activates A2 Honeycomb Blind-Sky Grid + 6D Ozaki Sky+Spin Polish!
    int    harmonics_stack   = 3;         // 1..4: zero-extra-FFT lag-stretched harmonic folding in C2R scatter
    bool   deep_followup     = false;     // true: Top-128 whispers -> 524k 18-blk -> 262,144 84-bit Ozaki cands
    float  h_thresh          = 150.0f;

    // 7D Spider-Binary mode (activated when binary_pb_sec > 0)
    double binary_pb_sec     = 0.0;
    double binary_tasc_sec   = 0.0;       // barycentric seconds relative to dataset PEPOCH
    float  binary_a1_min     = 0.02f;     // lt-s
    float  binary_a1_max     = 0.15f;     // lt-s
    float  binary_a1_step    = 0.0012f;   // lt-s (1D narrow-T_asc mode)
    bool   binary_full_orbit = false;     // true: full 360-deg unknown-T_asc A2 hexagonal (X, Y) orbital sweep!
    float  binary_orb_step   = 0.0020f;   // lt-s hex step for binary_full_orbit
    bool   verbose           = false;
};

struct TorusSearchResult {
    bool        locked_on           = false;
    float       best_H              = 0.0f;
    float       best_stage1_sigma   = 0.0f;
    double      best_f0             = 0.0;
    double      best_f1             = 0.0;
    double      best_f2             = 0.0;
    double      ra_hr               = 0.0;
    double      dec_deg             = 0.0;
    double      best_a1_lts         = 0.0;
    double      best_pb_sec         = 0.0;
    double      best_tasc_sec       = 0.0;
    f72         best_p_f72[5]       = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
    HTestDetail best_detail{};
    double      stage1_ms           = 0.0;
    double      zoom_ms             = 0.0;
    double      wall_s              = 0.0;
    int         bands_run           = 0;
    long long   total_ffts          = 0;
    int         harmonics_used      = 1;
    int         sky_hex_points      = 0;
    int         orbit_hex_templates = 0;
};

bool run_gpu_torus_search(
    const FermiBaryData& data,
    const TorusSearchConfig& cfg,
    TorusSearchResult& out);

} // namespace fermilattice
