// gpu_torus.cu — 100% Pure-CUDA (FP64_OPS = 0 in all device kernels, Zero CPU Worker Threads!)
// Einstein@Home-Class v2.3 Zero-Lattice Unit-Circle Torus (S^1) Heterodyne C2R cuFFT + Multi-Rung f72 Zoom +
// 84-Bit Ozaki INT8-IMMA Tensor-Core Coherent Pulsar Hunter:
//   - 4D Localized + Lag-Stretched Multi-Harmonic Folding (m=1..4) + Deep 262k Ozaki Whisper Follow-Up
//   - 6D Blind Unlocalized Sky: A2 Honeycomb Sky Grid + 3-Rung (144->64->18 1-yr Orbit) + 4-Pass 6D Ozaki Sky Polish
//   - 5D (+F2) Timing-Noise / Young Pulsar Braking Mode
//   - 7D Spider-Binary MSP Mode: Narrow Optical T_asc AND Full-360-Degree Lost-Orbit A2 Hexagonal (X, Y) Sweep!

#include "gpu_torus.hpp"
#include "gpu_ozaki_htest.cuh"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

namespace fermilattice {

namespace {

static double torus_wall_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

__host__ __device__ __forceinline__ f72 f72_f(float x) { return f72{x, 0.0f, 0.0f}; }

struct HexPoint2D { float x, y; };

static std::vector<HexPoint2D> build_a2_hex_annulus(float r_min, float r_max, float step) {
    std::vector<HexPoint2D> pts;
    if (step <= 0.0f || r_max <= 0.0f) {
        pts.push_back({0.0f, 0.0f});
        return pts;
    }
    float dy = step * 0.86602540378f; // sqrt(3)/2
    int ny = static_cast<int>(std::ceil(r_max / dy)) + 1;
    int nx = static_cast<int>(std::ceil(r_max / step)) + 1;
    for (int iy = -ny; iy <= ny; ++iy) {
        float y = iy * dy;
        float x_off = (iy & 1) ? (0.5f * step) : 0.0f;
        for (int ix = -nx; ix <= nx; ++ix) {
            float x = ix * step + x_off;
            float r2 = x * x + y * y;
            if (r2 >= r_min * r_min && r2 <= r_max * r_max + 1e-12f) {
                pts.push_back({x, y});
            }
        }
    }
    if (pts.empty()) pts.push_back({0.0f, 0.0f});
    return pts;
}

// GPU bitonic sort of all n_ph (<= 2048) photons by sky-shifted arrival time, outputting sorted S3, S4 too!
__global__ void gpu_torus_sort_photons_kernel(
    const f72* __restrict__ d_S_all, const float* __restrict__ d_w_all, int n_ph,
    f72 dra0, f72 ddec0,
    f72* __restrict__ d_t_sorted, f72* __restrict__ d_s3_sorted, f72* __restrict__ d_s4_sorted,
    float* __restrict__ d_w_sorted,
    f72* __restrict__ d_t_mid_out, float* __restrict__ d_t_half_out,
    int compute_orb, f72 orb_freq_hz, f72 t_asc_sec,
    float* __restrict__ d_sin_orb_sorted, float* __restrict__ d_cos_orb_sorted)
{
    __shared__ float s_t_hi[2048];
    __shared__ int   s_idx[2048];
    int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += blockDim.x) {
        if (i < n_ph) {
            f72 t = f72_add(d_S_all[1 * n_ph + i],
                    f72_add(f72_mul(dra0, d_S_all[3 * n_ph + i]), f72_mul(ddec0, d_S_all[4 * n_ph + i])));
            s_t_hi[i] = t.hi + t.mid;
            s_idx[i]  = i;
        } else {
            s_t_hi[i] = 1e38f;
            s_idx[i]  = i;
        }
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 2048; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    if ((s_t_hi[i] > s_t_hi[ixj]) == asc) {
                        float tf = s_t_hi[i]; s_t_hi[i] = s_t_hi[ixj]; s_t_hi[ixj] = tf;
                        int ti = s_idx[i]; s_idx[i] = s_idx[ixj]; s_idx[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        int i0 = s_idx[0], i1 = s_idx[n_ph - 1];
        f72 t0 = f72_add(d_S_all[1 * n_ph + i0], f72_add(f72_mul(dra0, d_S_all[3 * n_ph + i0]), f72_mul(ddec0, d_S_all[4 * n_ph + i0])));
        f72 t1 = f72_add(d_S_all[1 * n_ph + i1], f72_add(f72_mul(dra0, d_S_all[3 * n_ph + i1]), f72_mul(ddec0, d_S_all[4 * n_ph + i1])));
        *d_t_mid_out  = f72_mul_f(f72_add(t0, t1), 0.5f);
        f72 span = f72_sub(t1, t0);
        *d_t_half_out = 0.5f * (span.hi + span.mid);
    }
    __syncthreads();
    f72 t_mid = *d_t_mid_out;
    for (int i = tid; i < n_ph; i += blockDim.x) {
        int src = s_idx[i];
        f72 s1 = d_S_all[1 * n_ph + src];
        f72 s3 = d_S_all[3 * n_ph + src];
        f72 s4 = d_S_all[4 * n_ph + src];
        d_s3_sorted[i] = s3;
        d_s4_sorted[i] = s4;
        f72 t = f72_add(s1, f72_add(f72_mul(dra0, s3), f72_mul(ddec0, s4)));
        float s_orb = 0.0f, c_orb = 1.0f;
        if (compute_orb) {
            f72 dt_asc = f72_sub(t, t_asc_sec);
            df64 acc{0.0f, 0.0f};
            f72_add_frac_prod(orb_freq_hz, dt_asc, acc);
            sincos_2pi_f32(df64_phase_centered(acc), s_orb, c_orb);
        }
        d_t_sorted[i] = f72_sub(t, t_mid);
        d_w_sorted[i] = d_w_all[src];
        if (d_sin_orb_sorted) d_sin_orb_sorted[i] = s_orb;
        if (d_cos_orb_sorted) d_cos_orb_sorted[i] = c_orb;
    }
}

// Build pairs storing Roemer sky & 360-deg orbital pair differences so ANY sky or orbital template shifts dt in O(1) FMA!
__global__ void gpu_torus_build_pairs_kernel(
    const f72* __restrict__ d_t_c, const f72* __restrict__ d_s3, const f72* __restrict__ d_s4,
    const float* __restrict__ d_w,
    const float* __restrict__ d_sin_orb, const float* __restrict__ d_cos_orb, int n_ph,
    float w_lag_max, float min_pw, int max_pairs,
    f72* __restrict__ d_dt0, float* __restrict__ d_ds3, float* __restrict__ d_ds4,
    float* __restrict__ d_dsin, float* __restrict__ d_dcos,
    float* __restrict__ d_tbar, float* __restrict__ d_pw, int* __restrict__ d_n_pairs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ph) return;
    f72 ti = d_t_c[i];
    float s3i = d_s3[i].hi + d_s3[i].mid;
    float s4i = d_s4[i].hi + d_s4[i].mid;
    float wi  = d_w[i];
    float sni = d_sin_orb ? d_sin_orb[i] : 0.0f;
    float csi = d_cos_orb ? d_cos_orb[i] : 0.0f;
    for (int j = i + 1; j < n_ph; ++j) {
        f72 dt = f72_sub(d_t_c[j], ti);
        float dtf = dt.hi + dt.mid;
        if (dtf > w_lag_max) break;
        float pw = wi * d_w[j];
        if (pw >= min_pw) {
            int idx = atomicAdd(d_n_pairs, 1);
            if (idx < max_pairs) {
                d_dt0[idx]  = dt;
                d_ds3[idx]  = (d_s3[j].hi + d_s3[j].mid) - s3i;
                d_ds4[idx]  = (d_s4[j].hi + d_s4[j].mid) - s4i;
                d_dsin[idx] = d_sin_orb ? (d_sin_orb[j] - sni) : 0.0f;
                d_dcos[idx] = d_cos_orb ? (d_cos_orb[j] - csi) : 0.0f;
                d_tbar[idx] = 0.5f * ((ti.hi + ti.mid) + (d_t_c[j].hi + d_t_c[j].mid));
                d_pw[idx]   = pw;
            }
        }
    }
}

// Unified Einstein@Home-Class Scatter Kernel (FP64_OPS = 0!):
//   1. Instant O(1) FMA sky Roemer shift: dt += d_dra_hr * ds3 + d_ddec_deg * ds4
//   2. Instant O(1) FMA 360-deg Laplace-Lagrange orbital shift: dt -= orb_X * dsin - orb_Y * dcos
//   3. Zero-Extra-FFT Lag-Stretched Multi-Harmonic Folding (m = 1 .. n_harm_stack)!
__global__ void gpu_torus_scatter_c2r_kernel(
    const f72* __restrict__ d_dt0, const float* __restrict__ d_ds3, const float* __restrict__ d_ds4,
    const float* __restrict__ d_dsin, const float* __restrict__ d_dcos,
    const float* __restrict__ d_tbar, const float* __restrict__ d_pw,
    const int* __restrict__ d_n_pairs, int max_pairs,
    float f_lo, float f1_trial, float d_dra_hr, float d_ddec_deg,
    float orb_X, float orb_Y,
    float inv_dt_bin, int n_lags_plus1, int n_harm_stack,
    cufftComplex* __restrict__ d_lag_grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int np = min(*d_n_pairs, max_pairs);
    if (i >= np) return;

    float shift = fmaf(d_dra_hr, d_ds3[i], d_ddec_deg * d_ds4[i]) - fmaf(orb_X, d_dsin[i], -orb_Y * d_dcos[i]);
    f72 dt = (shift != 0.0f) ? f72_add(d_dt0[i], f72_f(shift)) : d_dt0[i];
    float dtf = dt.hi + dt.mid;
    if (dtf <= 0.0f) return;

    f72 ph1 = f72_mul_f(dt, f_lo);
    float ph2 = (f1_trial * d_tbar[i]) * dtf;
    df64 acc{frac01_f32(ph1.hi), 0.0f};
    acc_add_frac(acc, ph1.mid);
    acc_add_frac(acc, ph1.lo);
    acc_add_frac(acc, ph2);
    float ph_base = df64_phase_centered(acc);

    f72 fbin_base = f72_mul_f(dt, inv_dt_bin);
    float w_base  = d_pw[i];

    for (int m = 1; m <= n_harm_stack; ++m) {
        float fm = static_cast<float>(m);
        f72 fbin = (m == 1) ? fbin_base : f72_mul_f(fbin_base, fm);
        if (fbin.hi >= static_cast<float>(n_lags_plus1 - 1)) break;
        int b0 = static_cast<int>(floorf(fbin.hi));
        f72 rem_bin = f72_sub(fbin, f72{static_cast<float>(b0), 0.0f, 0.0f});
        int b_adj = static_cast<int>(floorf(rem_bin.hi + rem_bin.mid));
        b0 += b_adj;
        float frac = (rem_bin.hi - static_cast<float>(b_adj)) + rem_bin.mid;
        if (b0 <= 0 || b0 + 1 >= n_lags_plus1) continue;

        float ph_m = frac01_f32(ph_base * fm);
        if (ph_m >= 0.5f) ph_m -= 1.0f;
        float s, c;
        sincos_2pi_f32(ph_m, s, c);
        float w_m = (m == 1) ? w_base : (w_base * (0.70f / static_cast<float>(m - 1)));
        float rx = w_m * c, ry = w_m * s;
        atomicAdd(&d_lag_grid[b0].x,     (1.0f - frac) * rx);
        atomicAdd(&d_lag_grid[b0].y,     (1.0f - frac) * ry);
        atomicAdd(&d_lag_grid[b0 + 1].x, frac * rx);
        atomicAdd(&d_lag_grid[b0 + 1].y, frac * ry);
    }
}

__global__ void gpu_torus_whiten_and_peak_kernel(
    const float* __restrict__ d_spec, int n_search_bins, float f_lo, float df_bin,
    float f1_trial, float aux_x, float aux_y,
    float* __restrict__ d_best_val, float* __restrict__ d_best_f0_off,
    float* __restrict__ d_best_f1, float* __restrict__ d_best_x, float* __restrict__ d_best_y)
{
    int chunk = blockIdx.x;
    int base = chunk * 4096;
    if (base >= n_search_bins) return;
    int tid = threadIdx.x;
    int end_k = min(n_search_bins, base + 4096);

    __shared__ float s_sum[256], s_sq[256];
    __shared__ int   s_cnt[256];

    float lsum = 0.0f, lsq = 0.0f;
    int lcnt = 0;
    for (int k = base + tid; k < end_k; k += 256) {
        if (f_lo == 0.0f && k < 4096) continue;
        float v = d_spec[k];
        lsum += v; lsq += v * v; ++lcnt;
    }
    s_sum[tid] = lsum; s_sq[tid] = lsq; s_cnt[tid] = lcnt;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_sum[tid] += s_sum[tid + s]; s_sq[tid] += s_sq[tid + s]; s_cnt[tid] += s_cnt[tid + s]; }
        __syncthreads();
    }
    if (s_cnt[0] < 32) return;
    float mean = s_sum[0] / static_cast<float>(s_cnt[0]);
    float inv_rms = rsqrtf(fmaxf(1e-12f, s_sq[0] / static_cast<float>(s_cnt[0]) - mean * mean));

    float bv = -1e30f; int bi = base;
    for (int k = base + tid; k < end_k; k += 256) {
        if (f_lo == 0.0f && k < 4096) continue;
        float z = (d_spec[k] - mean) * inv_rms;
        if (z > bv) { bv = z; bi = k; }
    }
    s_sum[tid] = bv; s_cnt[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_sum[tid + s] > s_sum[tid]) { s_sum[tid] = s_sum[tid + s]; s_cnt[tid] = s_cnt[tid + s]; }
        __syncthreads();
    }
    if (tid == 0 && s_sum[0] > d_best_val[chunk]) {
        d_best_val[chunk]    = s_sum[0];
        d_best_f0_off[chunk] = static_cast<float>(s_cnt[0]) * df_bin;
        d_best_f1[chunk]     = f1_trial;
        if (d_best_x) d_best_x[chunk] = aux_x;
        if (d_best_y) d_best_y[chunk] = aux_y;
    }
}

__global__ void gpu_torus_select_topk_kernel(const float* __restrict__ d_val, int n_items, int K, int* __restrict__ d_topk) {
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    __shared__ int   s_picked[128];
    int tid = threadIdx.x;
    for (int r = 0; r < K; ++r) {
        float bv = -1e30f; int bi = 0;
        for (int c = tid; c < n_items; c += 256) {
            bool used = false;
            for (int p = 0; p < r; ++p) if (s_picked[p] == c) used = true;
            if (!used && d_val[c] > bv) { bv = d_val[c]; bi = c; }
        }
        s_v[tid] = bv; s_i[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_v[tid + s] > s_v[tid]) { s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) { s_picked[r] = s_i[0]; d_topk[r] = s_i[0]; }
        __syncthreads();
    }
}

__global__ void gpu_torus_init_val_kernel(float* __restrict__ d_val, int n, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_val[i] = v;
}

// 4D 18-block semi-coherent zoom (1x fundamental/harmonic peak zoom: 64 chunks x 64x64 = 262k normal, 128 chunks x 64x64 = 524k deep!)
// The single {1x, 0.5x} sub-harmonic test is performed ONCE at full 18.4-yr coherent 84-bit Ozaki H5 precision!
__global__ void gpu_torus_4d_18blk_kernel(
    const int* __restrict__ d_top_chunks, int n_chunks,
    const float* __restrict__ d_c_f0_off, const float* __restrict__ d_c_f1,
    f72 f_band_f72, float step2a_f0, float step2a_f1,
    const f72* __restrict__ d_t_c, const float* __restrict__ d_w_ph, int n_ph,
    f72* __restrict__ d_out_f0, float* __restrict__ d_out_f1, float* __restrict__ d_score_out)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int si  = cid >> 12;
    int jf  = (cid >> 6) & 63;
    int jd  = cid & 63;
    if (si >= n_chunks) return;

    int cidx = d_top_chunks[si];
    f72 base_f0   = f72_add(f_band_f72, f72_f(d_c_f0_off[cidx]));
    float base_f1 = d_c_f1[cidx];
    f72 f0   = f72_add(base_f0, f72_f((static_cast<float>(jf) - 31.5f) * step2a_f0));
    float f1 = base_f1 + (static_cast<float>(jd) - 31.5f) * step2a_f1;
    d_out_f0[cid] = f0;
    d_out_f1[cid] = f1;

    float total_power = 0.0f;
    for (int b = 0; b < 18; ++b) {
        int i0 = (b * n_ph) / 18, i1 = ((b + 1) * n_ph) / 18;
        if (i1 <= i0) continue;
        f72 t_ref = d_t_c[(i0 + i1) >> 1];
        f72 f_loc = f72_add(f0, f72_mul_f(t_ref, f1));
        float re1 = 0, im1 = 0, re2 = 0, im2 = 0, re3 = 0, im3 = 0, re4 = 0, im4 = 0;
        for (int j = i0; j < i1; ++j) {
            f72 dt = f72_sub(d_t_c[j], t_ref);
            f72 p1 = f72_mul(f_loc, dt);
            float dtf = dt.hi + dt.mid;
            float p2 = 0.5f * f1 * dtf * dtf;
            df64 acc{frac01_f32(p1.hi), 0.0f};
            acc_add_frac(acc, p1.mid);
            acc_add_frac(acc, p1.lo);
            acc_add_frac(acc, p2);
            float s1, c1;
            sincos_2pi_f32(df64_phase_centered(acc), s1, c1);
            float w = d_w_ph[j];
            re1 = fmaf(w, c1, re1); im1 = fmaf(w, s1, im1);
            float c2 = c1 * c1 - s1 * s1, s2 = 2.0f * s1 * c1;
            re2 = fmaf(w, c2, re2); im2 = fmaf(w, s2, im2);
            float c3 = c2 * c1 - s2 * s1, s3 = s2 * c1 + c2 * s1;
            re3 = fmaf(w, c3, re3); im3 = fmaf(w, s3, im3);
            float c4 = c2 * c2 - s2 * s2, s4 = 2.0f * s2 * c2;
            re4 = fmaf(w, c4, re4); im4 = fmaf(w, s4, im4);
        }
        total_power += (re1 * re1 + im1 * im1) + (re2 * re2 + im2 * im2)
                     + (re3 * re3 + im3 * im3) + (re4 * re4 + im4 * im4);
    }
    d_score_out[cid] = total_power;
}

__global__ void gpu_torus_build_4d_ozaki_cands_kernel(
    const int* __restrict__ d_top_seeds, int n_seeds,
    const f72* __restrict__ d_z_f0, const float* __restrict__ d_z_f1,
    const f72* __restrict__ d_t_mid, f72 dra, f72 ddec,
    float min_f, float max_f, float step2b_f0, float step2b_f1,
    CandidateP* __restrict__ d_cands)
{
    int cid    = blockIdx.x * blockDim.x + threadIdx.x;
    int seed_h = cid >> 11; // n_seeds * {1x, 0.5x}
    int jf     = (cid >> 5) & 63;
    int jd     = cid & 31;
    if (seed_h >= n_seeds * 2) return;

    int zidx = d_top_seeds[seed_h >> 1];
    f72 cf0_mid = f72_add(d_z_f0[zidx], f72_f((static_cast<float>(jf) - 31.5f) * step2b_f0));
    float cf1   = d_z_f1[zidx] + (static_cast<float>(jd) - 15.5f) * step2b_f1;
    if (seed_h & 1) {
        cf0_mid = f72_mul_f(cf0_mid, 0.5f);
        cf1 *= 0.5f;
    }
    f72 t_mid  = *d_t_mid;
    f72 f1_72  = f72_f(cf1);
    f72 f0_pep = f72_sub(cf0_mid, f72_mul(f1_72, t_mid));
    float f0_v = f0_pep.hi + f0_pep.mid;
    if (f0_v < min_f || (max_f > 0.0f && f0_v > max_f)) {
        f0_pep = f72_f(0.0f);
        f1_72  = f72_f(0.0f);
    }

    CandidateP cp{};
    cp.p[0] = f72_f(0.0f);
    cp.p[1] = f0_pep;
    cp.p[2] = f1_72;
    cp.p[3] = f72_mul(f0_pep, dra);
    cp.p[4] = f72_mul(f0_pep, ddec);
    d_cands[cid] = cp;
}

__global__ void gpu_torus_mask_invalid_cands_kernel(
    const CandidateP* __restrict__ d_cands, int n_cands, float* __restrict__ d_H)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_cands && (d_cands[i].p[1].hi + d_cands[i].p[1].mid) <= 0.0f) {
        d_H[i] = -1.0f;
    }
}

// 6D Blind-Sky Multi-Rung (144 -> 64 -> 18 1-yr Full-Orbit Blocks) + 4-Pass Joint (F0, F1, RA, Dec) Ozaki Polish!
__global__ void gpu_torus_6d_sky_nblk_kernel(
    int n_blocks, int use_f72_base,
    const int* __restrict__ d_top_seeds,
    const float* __restrict__ d_c_f0_off, const f72* __restrict__ d_base_f0_f72,
    const float* __restrict__ d_c_f1,
    const float* __restrict__ d_c_dra_hr, const float* __restrict__ d_c_ddec_deg,
    f72 f_band_f72, float step_f0, float step_f1, float step_dra_hr, float step_ddec_deg,
    const f72* __restrict__ d_t_c0, const f72* __restrict__ d_s3_s, const f72* __restrict__ d_s4_s,
    const float* __restrict__ d_w_ph, int n_ph,
    f72* __restrict__ d_out_f0, float* __restrict__ d_out_f1,
    float* __restrict__ d_out_dra, float* __restrict__ d_out_ddec, float* __restrict__ d_score_out)
{
    int cid  = blockIdx.x * blockDim.x + threadIdx.x;
    int si   = cid >> 15;         // 0..15 (8 top chunks x {1x, 0.5x}!)
    int jf   = (cid >> 11) & 15;  // 0..15
    int jd   = (cid >> 8)  & 7;   // 0..7
    int jra  = (cid >> 4)  & 15;  // 0..15
    int jdec = cid & 15;          // 0..15
    if (si >= 16) return;

    int cidx;
    f72 base_f;
    float base_f1;
    if (!use_f72_base) {
        cidx    = d_top_seeds[si >> 1];
        base_f  = f72_add(f_band_f72, f72_f(d_c_f0_off[cidx]));
        base_f1 = d_c_f1[cidx];
        if (si & 1) {
            base_f  = f72_mul_f(base_f, 0.5f);
            base_f1 *= 0.5f;
        }
    } else {
        cidx    = d_top_seeds[si];
        base_f  = d_base_f0_f72[cidx];
        base_f1 = d_c_f1[cidx];
    }
    f72 f0     = f72_add(base_f, f72_f((static_cast<float>(jf) - 7.5f) * step_f0));
    float f1   = base_f1            + (static_cast<float>(jd)   - 3.5f) * step_f1;
    float dra  = d_c_dra_hr[cidx]   + (static_cast<float>(jra)  - 7.5f) * step_dra_hr;
    float ddec = d_c_ddec_deg[cidx] + (static_cast<float>(jdec) - 7.5f) * step_ddec_deg;

    d_out_f0[cid]   = f0;
    d_out_f1[cid]   = f1;
    d_out_dra[cid]  = dra;
    d_out_ddec[cid] = ddec;

    float total_power = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        int i0 = (b * n_ph) / n_blocks, i1 = ((b + 1) * n_ph) / n_blocks;
        if (i1 <= i0) continue;
        int imid = (i0 + i1) >> 1;
        f72 t_ref = f72_add(d_t_c0[imid], f72_f(dra * (d_s3_s[imid].hi + d_s3_s[imid].mid) + ddec * (d_s4_s[imid].hi + d_s4_s[imid].mid)));
        f72 f_loc = f72_add(f0, f72_mul_f(t_ref, f1));
        float re1 = 0, im1 = 0, re2 = 0, im2 = 0, re3 = 0, im3 = 0;
        for (int j = i0; j < i1; ++j) {
            float sky_j = dra * (d_s3_s[j].hi + d_s3_s[j].mid) + ddec * (d_s4_s[j].hi + d_s4_s[j].mid);
            f72 dt = f72_sub(f72_add(d_t_c0[j], f72_f(sky_j)), t_ref);
            f72 p1 = f72_mul(f_loc, dt);
            float dtf = dt.hi + dt.mid;
            float p2 = 0.5f * f1 * dtf * dtf;
            df64 acc{frac01_f32(p1.hi), 0.0f};
            acc_add_frac(acc, p1.mid);
            acc_add_frac(acc, p1.lo);
            acc_add_frac(acc, p2);
            float s1, c1;
            sincos_2pi_f32(df64_phase_centered(acc), s1, c1);
            float w = d_w_ph[j];
            re1 = fmaf(w, c1, re1); im1 = fmaf(w, s1, im1);
            float c2 = c1 * c1 - s1 * s1, s2 = 2.0f * s1 * c1;
            re2 = fmaf(w, c2, re2); im2 = fmaf(w, s2, im2);
            float c3 = c2 * c1 - s2 * s1, s3 = s2 * c1 + c2 * s1;
            re3 = fmaf(w, c3, re3); im3 = fmaf(w, s3, im3);
        }
        total_power += (re1 * re1 + im1 * im1) + (re2 * re2 + im2 * im2) + (re3 * re3 + im3 * im3);
    }
    d_score_out[cid] = total_power;
}

__global__ void gpu_torus_build_6d_sky_ozaki_kernel(
    f72 bf0_mid, float bf1_mid, float bdra_hr, float bddec_deg,
    float base_dra0_hr, float base_ddec0_deg,
    const f72* __restrict__ d_t_mid,
    int n_jf, int n_jd, int n_jra, int n_jdec,
    float step_f0, float step_f1, float step_dra_hr, float step_ddec_deg,
    float min_f, float max_f,
    f72* __restrict__ d_out_f0_mid, float* __restrict__ d_out_f1_mid,
    float* __restrict__ d_out_dra, float* __restrict__ d_out_ddec,
    CandidateP* __restrict__ d_cands)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_jf * n_jd * n_jra * n_jdec;
    if (cid >= tot) return;
    int jdec = cid % n_jdec;
    int r1   = cid / n_jdec;
    int jra  = r1  % n_jra;
    int r2   = r1  / n_jra;
    int jd   = r2  % n_jd;
    int jf   = r2  / n_jd;

    f72 cf0_mid = f72_add(bf0_mid, f72_f((static_cast<float>(jf) - 0.5f * static_cast<float>(n_jf - 1)) * step_f0));
    float cf1   = bf1_mid   + (static_cast<float>(jd)   - 0.5f * static_cast<float>(n_jd   - 1)) * step_f1;
    float cdra  = bdra_hr   + (static_cast<float>(jra)  - 0.5f * static_cast<float>(n_jra  - 1)) * step_dra_hr;
    float cddec = bddec_deg + (static_cast<float>(jdec) - 0.5f * static_cast<float>(n_jdec - 1)) * step_ddec_deg;

    if (d_out_f0_mid) d_out_f0_mid[cid] = cf0_mid;
    if (d_out_f1_mid) d_out_f1_mid[cid] = cf1;
    if (d_out_dra)    d_out_dra[cid]    = cdra;
    if (d_out_ddec)   d_out_ddec[cid]   = cddec;

    f72 t_mid  = *d_t_mid;
    f72 f1_72  = f72_f(cf1);
    f72 f0_pep = f72_sub(cf0_mid, f72_mul(f1_72, t_mid));
    float f0_v = f0_pep.hi + f0_pep.mid;
    if (f0_v < min_f || (max_f > 0.0f && f0_v > max_f)) {
        f0_pep = f72_f(0.0f);
        f1_72  = f72_f(0.0f);
    }

    float tot_dra  = base_dra0_hr   + cdra;
    float tot_ddec = base_ddec0_deg + cddec;
    CandidateP cp{};
    cp.p[0] = f72_f(0.0f);
    cp.p[1] = f0_pep;
    cp.p[2] = f1_72;
    cp.p[3] = f72_mul_f(f0_pep, tot_dra);
    cp.p[4] = f72_mul_f(f0_pep, tot_ddec);
    d_cands[cid] = cp;
}

// 5D (+F2) orthogonal Legendre 18-block zoom + 2-pass 6-column Ozaki INT8-IMMA
__global__ void gpu_torus_fill_S5_f2_kernel(f72* __restrict__ d_S8, int n_hstat) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_hstat) return;
    f72 s1 = d_S8[1 * n_hstat + j];
    f72 s2 = d_S8[2 * n_hstat + j];
    f72 one_third = f72_div(f72_f(1.0f), f72_f(3.0f));
    d_S8[5 * n_hstat + j] = f72_mul(f72_mul(s1, s2), one_third);
}

__global__ void gpu_torus_5d_18blk_kernel(
    const int* __restrict__ d_top16,
    const float* __restrict__ d_c_f0_off, const float* __restrict__ d_c_f1,
    f72 f_band_f72, const float* __restrict__ d_t_half,
    float step2a_f0, float step2a_f1, float f2_start, float step2a_f2,
    const f72* __restrict__ d_t_c, const float* __restrict__ d_w_ph, int n_ph,
    f72* __restrict__ d_out_f0_mid, float* __restrict__ d_out_f1, float* __restrict__ d_out_f2,
    float* __restrict__ d_score_out)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int si  = cid >> 15;
    int jf  = (cid >> 10) & 31;
    int jd  = (cid >> 5)  & 31;
    int j2  = cid & 31;
    if (si >= 16) return;

    int cidx = d_top16[si >> 1];
    float raw_f0_off = d_c_f0_off[cidx];
    float raw_f1     = d_c_f1[cidx];
    f72 base_f0 = f72_add(f_band_f72, f72_f(raw_f0_off));
    if (si & 1) {
        base_f0 = f72_mul_f(base_f0, 0.5f);
        raw_f1 *= 0.5f;
    }
    f72 f0_tilde = f72_add(base_f0, f72_f((static_cast<float>(jf) - 15.5f) * step2a_f0));
    float f1 = raw_f1 + (static_cast<float>(jd) - 15.5f) * step2a_f1;
    float f2 = f2_start + static_cast<float>(j2) * step2a_f2;

    float th = *d_t_half;
    f72 f0_mid = f72_sub(f0_tilde, f72_f(0.10f * f2 * th * th));
    d_out_f0_mid[cid] = f0_mid;
    d_out_f1[cid]     = f1;
    d_out_f2[cid]     = f2;

    float total_power = 0.0f;
    for (int b = 0; b < 18; ++b) {
        int i0 = (b * n_ph) / 18, i1 = ((b + 1) * n_ph) / 18;
        if (i1 <= i0) continue;
        f72 t_ref = d_t_c[(i0 + i1) >> 1];
        float tref_f = t_ref.hi + t_ref.mid;
        f72 f_loc = f72_add(f0_mid, f72_add(f72_mul_f(t_ref, f1), f72_f(0.5f * f2 * tref_f * tref_f)));
        float f1_loc = f1 + f2 * tref_f;

        float re1 = 0, im1 = 0, re2 = 0, im2 = 0, re3 = 0, im3 = 0;
        for (int j = i0; j < i1; ++j) {
            f72 dt = f72_sub(d_t_c[j], t_ref);
            f72 p1 = f72_mul(f_loc, dt);
            float dtf = dt.hi + dt.mid;
            float p2 = 0.5f * f1_loc * dtf * dtf;
            df64 acc{frac01_f32(p1.hi), 0.0f};
            acc_add_frac(acc, p1.mid);
            acc_add_frac(acc, p1.lo);
            acc_add_frac(acc, p2);
            float s1, c1;
            sincos_2pi_f32(df64_phase_centered(acc), s1, c1);
            float w = d_w_ph[j];
            re1 = fmaf(w, c1, re1); im1 = fmaf(w, s1, im1);
            float c2 = c1 * c1 - s1 * s1, s2 = 2.0f * s1 * c1;
            re2 = fmaf(w, c2, re2); im2 = fmaf(w, s2, im2);
            float c3 = c2 * c1 - s2 * s1, s3 = s2 * c1 + c2 * s1;
            re3 = fmaf(w, c3, re3); im3 = fmaf(w, s3, im3);
        }
        total_power += (re1 * re1 + im1 * im1) + (re2 * re2 + im2 * im2) + (re3 * re3 + im3 * im3);
    }
    d_score_out[cid] = total_power;
}

__global__ void gpu_torus_build_5d_ozaki_cands_kernel(
    const int* __restrict__ d_top_seeds, int n_seeds, int n_jf, int n_jd, int n_j2,
    const f72* __restrict__ d_z_f0_mid, const float* __restrict__ d_z_f1, const float* __restrict__ d_z_f2,
    const f72* __restrict__ d_t_mid, const float* __restrict__ d_t_half,
    f72 dra, f72 ddec,
    float step_f0, float step_f1, float step_f2,
    f72* __restrict__ d_out_f0_mid, float* __restrict__ d_out_f1_mid, float* __restrict__ d_out_f2,
    CandidateP8* __restrict__ d_cands)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int per_seed = n_jf * n_jd * n_j2;
    int si = cid / per_seed;
    if (si >= n_seeds) return;
    int rem = cid - si * per_seed;
    int jf = rem / (n_jd * n_j2);
    int r2 = rem - jf * (n_jd * n_j2);
    int jd = r2 / n_j2;
    int j2 = r2 - jd * n_j2;

    int zidx = d_top_seeds[si];
    float th = *d_t_half;
    float df2 = (static_cast<float>(j2) - 0.5f * static_cast<float>(n_j2 - 1)) * step_f2;
    float cf2 = d_z_f2[zidx] + df2;
    float cf1_mid = d_z_f1[zidx] + (static_cast<float>(jd) - 0.5f * static_cast<float>(n_jd - 1)) * step_f1;
    f72 cf0_mid = f72_add(d_z_f0_mid[zidx],
                  f72_f((static_cast<float>(jf) - 0.5f * static_cast<float>(n_jf - 1)) * step_f0 - 0.10f * df2 * th * th));

    if (d_out_f0_mid) d_out_f0_mid[cid] = cf0_mid;
    if (d_out_f1_mid) d_out_f1_mid[cid] = cf1_mid;
    if (d_out_f2)     d_out_f2[cid]     = cf2;

    f72 t_mid = *d_t_mid;
    f72 f1_mid72 = f72_f(cf1_mid);
    f72 f2_72    = f72_f(cf2);
    f72 f1_pep   = f72_sub(f1_mid72, f72_mul(f2_72, t_mid));
    f72 half_f2_tm2 = f72_mul_f(f72_mul(f2_72, f72_mul(t_mid, t_mid)), 0.5f);
    f72 f0_pep   = f72_add(f72_sub(cf0_mid, f72_mul(f1_mid72, t_mid)), half_f2_tm2);

    CandidateP8 cp{};
    cp.p[0] = f72_f(0.0f);
    cp.p[1] = f0_pep;
    cp.p[2] = f1_pep;
    cp.p[3] = f72_mul(f0_pep, dra);
    cp.p[4] = f72_mul(f0_pep, ddec);
    cp.p[5] = f2_72;
    d_cands[cid] = cp;
}

// 7D Spider-Binary orbital design columns & zoom kernels (both narrow-T_asc AND full-360-deg unknown-T_asc!)
__global__ void gpu_torus_fill_7d_orb_S_kernel(
    f72* __restrict__ d_S8, int n_hstat, f72 dra, f72 ddec,
    f72 orb_freq_hz, f72 t_asc_sec, const f72* __restrict__ d_t_mid)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_hstat) return;
    f72 t_sky = f72_add(d_S8[1 * n_hstat + j],
                f72_add(f72_mul(dra, d_S8[3 * n_hstat + j]), f72_mul(ddec, d_S8[4 * n_hstat + j])));
    f72 dt_asc = f72_sub(t_sky, t_asc_sec);
    df64 acc{0.0f, 0.0f};
    f72_add_frac_prod(orb_freq_hz, dt_asc, acc);
    float s_orb, c_orb;
    sincos_2pi_f32(df64_phase_centered(acc), s_orb, c_orb);

    f72 t_c = f72_sub(t_sky, *d_t_mid);
    float tau_scaled = ldexpf(t_c.hi + t_c.mid, -27);

    d_S8[5 * n_hstat + j] = f72_f(s_orb);
    d_S8[6 * n_hstat + j] = f72_f(c_orb);
    d_S8[7 * n_hstat + j] = f72_f(tau_scaled * c_orb);
}

__global__ void gpu_torus_7d_18blk_kernel(
    const int* __restrict__ d_top8,
    const float* __restrict__ d_c_f0_off, const float* __restrict__ d_c_f1, const float* __restrict__ d_c_a1,
    f72 f_band_f72,
    float step_f0, float step_a1, float step_dpsi_cyc, float step_dom_cyc_per_2p27,
    const f72* __restrict__ d_t_c0, const float* __restrict__ d_w_ph,
    const float* __restrict__ d_sin0, const float* __restrict__ d_cos0, int n_ph,
    f72* __restrict__ d_out_f0, float* __restrict__ d_out_f1, float* __restrict__ d_out_a1,
    float* __restrict__ d_out_dpsi, float* __restrict__ d_out_dom, float* __restrict__ d_score_out)
{
    int cid  = blockIdx.x * blockDim.x + threadIdx.x;
    int si   = cid >> 16;
    int jf   = (cid >> 12) & 15;
    int ja   = (cid >> 9)  & 7;
    int jpsi = (cid >> 4)  & 31;
    int jom  = cid & 15;
    if (si >= 8) return;

    int cidx = d_top8[si];
    f72 f0 = f72_add(f_band_f72, f72_f(d_c_f0_off[cidx] + (static_cast<float>(jf) - 7.5f) * step_f0));
    float f1   = d_c_f1[cidx];
    float a1   = d_c_a1[cidx] + (static_cast<float>(ja) - 3.5f) * step_a1;
    float dpsi = (static_cast<float>(jpsi) - 15.5f) * step_dpsi_cyc;
    float dom  = (static_cast<float>(jom)  - 7.5f)  * step_dom_cyc_per_2p27;

    d_out_f0[cid]   = f0;
    d_out_f1[cid]   = f1;
    d_out_a1[cid]   = a1;
    d_out_dpsi[cid] = dpsi;
    d_out_dom[cid]  = dom;

    float amp_cyc = (f0.hi + f0.mid) * a1;
    float total_power = 0.0f;
    for (int b = 0; b < 18; ++b) {
        int i0 = (b * n_ph) / 18, i1 = ((b + 1) * n_ph) / 18;
        if (i1 <= i0) continue;
        f72 t_ref = d_t_c0[(i0 + i1) >> 1];
        f72 f_loc = f72_add(f0, f72_mul_f(t_ref, f1));
        float re1 = 0, im1 = 0, re2 = 0, im2 = 0;
        for (int j = i0; j < i1; ++j) {
            f72 dt = f72_sub(d_t_c0[j], t_ref);
            f72 p1 = f72_mul(f_loc, dt);
            float dtf = dt.hi + dt.mid;
            float p2 = 0.5f * f1 * dtf * dtf;
            float tau27 = ldexpf(d_t_c0[j].hi + d_t_c0[j].mid, -27);
            float sd, cd;
            sincos_2pi_f32(dom * tau27 - dpsi, sd, cd);
            float sin_psi = d_sin0[j] * cd + d_cos0[j] * sd;
            float p_orb = -amp_cyc * sin_psi;

            df64 acc{frac01_f32(p1.hi), 0.0f};
            acc_add_frac(acc, p1.mid);
            acc_add_frac(acc, p1.lo);
            acc_add_frac(acc, p2);
            acc_add_frac(acc, frac01_f32(p_orb));
            float s1, c1;
            sincos_2pi_f32(df64_phase_centered(acc), s1, c1);
            float w = d_w_ph[j];
            re1 = fmaf(w, c1, re1); im1 = fmaf(w, s1, im1);
            float c2 = c1 * c1 - s1 * s1, s2 = 2.0f * s1 * c1;
            re2 = fmaf(w, c2, re2); im2 = fmaf(w, s2, im2);
        }
        total_power += (re1 * re1 + im1 * im1) + (re2 * re2 + im2 * im2);
    }
    d_score_out[cid] = total_power;
}

// Full-360-deg unknown-T_asc Laplace-Lagrange (X, Y) multi-rung zoom (524,288 threads: 4 seeds * 16 jf * 4 jd * 16 jx * 16 jy * 8 jom!)
__global__ void gpu_torus_7d_fullorb_nblk_kernel(
    int n_blocks, int use_f72_base,
    const int* __restrict__ d_top_seeds,
    const float* __restrict__ d_c_f0_off, const f72* __restrict__ d_base_f0_f72,
    const float* __restrict__ d_c_f1,
    const float* __restrict__ d_c_X, const float* __restrict__ d_c_Y, const float* __restrict__ d_c_dom,
    f72 f_band_f72, float step_f0, float step_f1, float step_XY, float step_dom_cyc_per_2p27,
    const f72* __restrict__ d_t_c0, const float* __restrict__ d_w_ph,
    const float* __restrict__ d_sin0, const float* __restrict__ d_cos0, int n_ph,
    f72* __restrict__ d_out_f0, float* __restrict__ d_out_f1,
    float* __restrict__ d_out_X, float* __restrict__ d_out_Y, float* __restrict__ d_out_dom,
    float* __restrict__ d_score_out)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int si  = cid >> 17;        // 0..3
    int jf  = (cid >> 13) & 15; // 0..15
    int jd  = (cid >> 11) & 3;  // 0..3
    int jx  = (cid >> 7)  & 15; // 0..15
    int jy  = (cid >> 3)  & 15; // 0..15
    int jom = cid & 7;          // 0..7
    if (si >= 4) return;

    int cidx = d_top_seeds[si];
    f72 base_f0 = use_f72_base ? d_base_f0_f72[cidx] : f72_add(f_band_f72, f72_f(d_c_f0_off[cidx]));
    f72 f0    = f72_add(base_f0, f72_f((static_cast<float>(jf) - 7.5f) * step_f0));
    float f1  = d_c_f1[cidx] + (static_cast<float>(jd)  - 1.5f) * step_f1;
    float ox  = d_c_X[cidx]  + (static_cast<float>(jx)  - 7.5f) * step_XY;
    float oy  = d_c_Y[cidx]  + (static_cast<float>(jy)  - 7.5f) * step_XY;
    float dom = (d_c_dom ? d_c_dom[cidx] : 0.0f) + (static_cast<float>(jom) - 3.5f) * step_dom_cyc_per_2p27;

    d_out_f0[cid]  = f0;
    d_out_f1[cid]  = f1;
    d_out_X[cid]   = ox;
    d_out_Y[cid]   = oy;
    d_out_dom[cid] = dom;

    float f0_v = f0.hi + f0.mid;
    float total_power = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        int i0 = (b * n_ph) / n_blocks, i1 = ((b + 1) * n_ph) / n_blocks;
        if (i1 <= i0) continue;
        f72 t_ref = d_t_c0[(i0 + i1) >> 1];
        f72 f_loc = f72_add(f0, f72_mul_f(t_ref, f1));
        float re1 = 0, im1 = 0, re2 = 0, im2 = 0;
        for (int j = i0; j < i1; ++j) {
            f72 dt = f72_sub(d_t_c0[j], t_ref);
            f72 p1 = f72_mul(f_loc, dt);
            float dtf = dt.hi + dt.mid;
            float p2 = 0.5f * f1 * dtf * dtf;
            float tau27 = ldexpf(d_t_c0[j].hi + d_t_c0[j].mid, -27);
            float sd, cd;
            sincos_2pi_f32(dom * tau27, sd, cd);
            float sn = d_sin0[j] * cd + d_cos0[j] * sd;
            float cs = d_cos0[j] * cd - d_sin0[j] * sd;
            float p_orb = -f0_v * (ox * sn - oy * cs);

            df64 acc{frac01_f32(p1.hi), 0.0f};
            acc_add_frac(acc, p1.mid);
            acc_add_frac(acc, p1.lo);
            acc_add_frac(acc, p2);
            acc_add_frac(acc, frac01_f32(p_orb));
            float s1, c1;
            sincos_2pi_f32(df64_phase_centered(acc), s1, c1);
            float w = d_w_ph[j];
            re1 = fmaf(w, c1, re1); im1 = fmaf(w, s1, im1);
            float c2 = c1 * c1 - s1 * s1, s2 = 2.0f * s1 * c1;
            re2 = fmaf(w, c2, re2); im2 = fmaf(w, s2, im2);
        }
        total_power += (re1 * re1 + im1 * im1) + (re2 * re2 + im2 * im2);
    }
    d_score_out[cid] = total_power;
}

__global__ void gpu_torus_build_7d_ozaki_pass1_kernel(
    f72 bf0_mid, float bf1_mid, float ba1,
    const f72* __restrict__ d_t_mid, f72 dra, f72 ddec,
    float step_f0, float step_f1, CandidateP8* __restrict__ d_cands)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= 65536) return;
    int jf = cid >> 10;
    int jd = cid & 1023;
    f72 cf0_mid = f72_add(bf0_mid, f72_f((static_cast<float>(jf) - 31.5f) * step_f0));
    float cf1   = bf1_mid + (static_cast<float>(jd) - 511.5f) * step_f1;

    f72 t_mid  = *d_t_mid;
    f72 f1_72  = f72_f(cf1);
    f72 f0_pep = f72_sub(cf0_mid, f72_mul(f1_72, t_mid));

    CandidateP8 cp{};
    cp.p[0] = f72_f(0.0f);
    cp.p[1] = f0_pep;
    cp.p[2] = f1_72;
    cp.p[3] = f72_mul(f0_pep, dra);
    cp.p[4] = f72_mul(f0_pep, ddec);
    cp.p[5] = f72_mul_f(f0_pep, -ba1);
    cp.p[6] = f72_f(0.0f);
    cp.p[7] = f72_f(0.0f);
    d_cands[cid] = cp;
}

__global__ void gpu_torus_build_7d_ozaki_pass2_kernel(
    f72 bf0_pep, f72 bf1_pep, float ba1, f72 dra, f72 ddec,
    float step_f0, float step_f1, float step_a1,
    float step_dpsi_cyc, float step_dom_rad_per_2p27,
    CandidateP8* __restrict__ d_cands)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= 65536) return;
    int jf   = (cid >> 12) & 15;
    int jd   = (cid >> 9)  & 7;
    int ja   = (cid >> 6)  & 7;
    int jpsi = (cid >> 3)  & 7;
    int jom  = cid & 7;

    f72 f0_pep = f72_add(bf0_pep, f72_f((static_cast<float>(jf) - 7.5f) * step_f0));
    f72 f1_72  = f72_add(bf1_pep, f72_f((static_cast<float>(jd) - 3.5f) * step_f1));
    float ca1  = ba1 + (static_cast<float>(ja) - 3.5f) * step_a1;
    float dpsi_cyc = (static_cast<float>(jpsi) - 3.5f) * step_dpsi_cyc;
    float dom_rad  = (static_cast<float>(jom)  - 3.5f) * step_dom_rad_per_2p27;

    f72 amp = f72_mul_f(f0_pep, ca1);
    float sd, cd;
    sincos_2pi_f32(dpsi_cyc, sd, cd);

    CandidateP8 cp{};
    cp.p[0] = f72_f(0.0f);
    cp.p[1] = f0_pep;
    cp.p[2] = f1_72;
    cp.p[3] = f72_mul(f0_pep, dra);
    cp.p[4] = f72_mul(f0_pep, ddec);
    cp.p[5] = f72_mul_f(amp, -cd);
    cp.p[6] = f72_mul_f(amp, sd);
    cp.p[7] = f72_mul_f(amp, -dom_rad);
    d_cands[cid] = cp;
}

// Pure-GPU exact f72 HTestDetail scorer for 4D, 5D (+F2), 6D Sky, and 7D nonlinear binary winners (FP64_OPS = 0!)
__global__ void gpu_torus_winner_detail_kernel(
    f72 p0, f72 p1, f72 p2, f72 p3, f72 p4, f72 f2_val,
    int has_binary, float a1_lts, f72 orb_freq_hz, f72 t_asc_sec, f72 dra, f72 ddec,
    const f72* __restrict__ d_S8, const float* __restrict__ d_w_hstat,
    int n_hstat, float h_norm, HTestDetail* __restrict__ d_det)
{
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float re[5] = {0,0,0,0,0}, im[5] = {0,0,0,0,0};

    for (int j = tid; j < n_hstat; j += 128) {
        float w = d_w_hstat[j];
        if (w == 0.0f) continue;

        df64 acc{frac01_f32(p0.hi), 0.0f};
        acc_add_frac(acc, p0.mid);
        acc_add_frac(acc, p0.lo);
        f72_add_frac_prod(p1, d_S8[1 * n_hstat + j], acc);
        f72_add_frac_prod(p2, d_S8[2 * n_hstat + j], acc);
        f72 s3 = d_S8[3 * n_hstat + j], s4 = d_S8[4 * n_hstat + j];
        df64_add_frac_prod({p3.hi, p3.mid}, {s3.hi, s3.mid}, acc);
        df64_add_frac_prod({p4.hi, p4.mid}, {s4.hi, s4.mid}, acc);

        if (f2_val.hi != 0.0f || f2_val.mid != 0.0f) {
            f72_add_frac_prod(f2_val, d_S8[5 * n_hstat + j], acc);
        }
        if (has_binary) {
            f72 t_sky = f72_add(d_S8[1 * n_hstat + j], f72_add(f72_mul(dra, s3), f72_mul(ddec, s4)));
            df64 oacc{0.0f, 0.0f};
            f72_add_frac_prod(orb_freq_hz, f72_sub(t_sky, t_asc_sec), oacc);
            float s_orb, c_orb;
            sincos_2pi_f32(df64_phase_centered(oacc), s_orb, c_orb);
            f72 roem = f72_mul_f(p1, -a1_lts * s_orb);
            acc_add_frac(acc, frac01_f32(roem.hi));
            acc_add_frac(acc, frac01_f32(roem.mid));
            acc_add_frac(acc, frac01_f32(roem.lo));
        }

        float s1, c1;
        sincos_2pi_f32(df64_phase_centered(acc), s1, c1);
        float cr = c1, ci = s1;
        re[0] = fmaf(w, cr, re[0]); im[0] = fmaf(w, ci, im[0]);
        #pragma unroll
        for (int m = 1; m < 5; ++m) {
            float nr = fmaf(cr, c1, -ci * s1);
            float ni = fmaf(cr, s1,  ci * c1);
            cr = nr; ci = ni;
            re[m] = fmaf(w, cr, re[m]); im[m] = fmaf(w, ci, im[m]);
        }
    }

    __shared__ float s_re[4][5], s_im[4][5];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        for (int off = 16; off > 0; off >>= 1) {
            re[m] += __shfl_down_sync(0xffffffffu, re[m], off);
            im[m] += __shfl_down_sync(0xffffffffu, im[m], off);
        }
        if (lane == 0) { s_re[wid][m] = re[m]; s_im[wid][m] = im[m]; }
    }
    __syncthreads();

    if (tid == 0) {
        float z2 = 0.0f, h_max = -1e30f;
        int best_m = 1;
        for (int m = 0; m < 5; ++m) {
            float tr = s_re[0][m] + s_re[1][m] + s_re[2][m] + s_re[3][m];
            float ti = s_im[0][m] + s_im[1][m] + s_im[2][m] + s_im[3][m];
            d_det->re[m] = tr;
            d_det->im[m] = ti;
            z2 += fmaf(tr, tr, ti * ti) * h_norm;
            float hm = z2 - 4.0f * static_cast<float>(m);
            d_det->h_branches[m] = hm;
            if (hm > h_max) { h_max = hm; best_m = m + 1; }
        }
        d_det->h_max  = h_max;
        d_det->best_m = best_m;
    }
}

} // namespace

bool run_gpu_torus_search(
    const FermiBaryData& data,
    const TorusSearchConfig& cfg,
    TorusSearchResult& out)
{
    out = TorusSearchResult{};
    double t_wall0 = torus_wall_sec();

    const bool binary_mode   = (cfg.binary_pb_sec > 0.0);
    const bool full_orb_mode = (binary_mode && cfg.binary_full_orbit);
    const bool sky_mode      = (!binary_mode && cfg.sky_radius_deg > 0.0f);
    const bool f2_mode       = (!binary_mode && !sky_mode && cfg.f2_max > 0.0f);
    const int  n_harm_stack  = std::max(1, std::min(4, cfg.harmonics_stack));
    out.harmonics_used       = n_harm_stack;

    double use_ra  = cfg.has_sky_override ? cfg.target_ra_hr   : data.alpha0_hr;
    double use_dec = cfg.has_sky_override ? cfg.target_dec_deg : data.delta0_deg;
    out.ra_hr   = use_ra;
    out.dec_deg = use_dec;
    double dra0_hr   = use_ra  - data.alpha0_hr;
    double ddec0_deg = use_dec - data.delta0_deg;
    f72 dra0_72  = f72_from_double(dra0_hr);
    f72 ddec0_72 = f72_from_double(ddec0_deg);
    const double cos_dec = std::max(0.05, std::cos(use_dec * 3.14159265358979323846 / 180.0));

    // Max C2R buffer size across bands (allocated once, re-planned only when N_LAGS_BAND changes):
    const int MAX_N_LAGS = full_orb_mode ? (1 << 22) : (sky_mode ? (1 << 26) : (binary_mode ? (1 << 26) : (1 << 27)));
    const int MAX_CHUNKS = MAX_N_LAGS / 4096;
    const int MAX_PAIRS  = 262144;
    const int N_Z2A_MAX  = 524288;
    const int N_Z2B_MAX  = (!f2_mode && !binary_mode && !sky_mode && cfg.deep_followup) ? 262144 : 65536;

    cufftComplex* d_buf = nullptr;
    if (cudaMalloc(&d_buf, static_cast<size_t>(MAX_N_LAGS + 2) * sizeof(cufftComplex)) != cudaSuccess) return false;
    float* d_spec = reinterpret_cast<float*>(d_buf);
    cufftHandle plan{};
    int cur_plan_lags = 0;

    const int n_ph     = std::min(2048, data.n_total);
    const int n_hstat  = data.n_hstat;
    const int n_ph_pad = ((n_hstat + 15) / 16) * 16;

    f72 *d_Sall = nullptr, *d_S8 = nullptr, *d_ts = nullptr, *d_s3s = nullptr, *d_s4s = nullptr, *d_tmid = nullptr, *d_dt0 = nullptr;
    f72 *d_zf0 = nullptr, *d_zf0_tmp = nullptr;
    float *d_wall = nullptr, *d_wh = nullptr, *d_ws = nullptr, *d_thalf = nullptr, *d_h_norm = nullptr;
    float *d_sin0 = nullptr, *d_cos0 = nullptr, *d_ds3 = nullptr, *d_ds4 = nullptr, *d_dsin = nullptr, *d_dcos = nullptr, *d_tbar = nullptr, *d_pw = nullptr;
    float *d_bval = nullptr, *d_bf0 = nullptr, *d_bf1 = nullptr, *d_bx = nullptr, *d_by = nullptr;
    float *d_zf1 = nullptr, *d_zf2 = nullptr, *d_zx = nullptr, *d_zy = nullptr, *d_zdom = nullptr, *d_zsc = nullptr;
    float *d_zf1_tmp = nullptr, *d_zx_tmp = nullptr, *d_zy_tmp = nullptr, *d_ozH = nullptr;
    int *d_np = nullptr, *d_top128 = nullptr, *d_top64 = nullptr;
    CandidateP*  d_cands4 = nullptr;
    CandidateP8* d_cands8 = nullptr;
    signed char *d_ozS = nullptr, *d_ozP = nullptr;
    uint32_t*    d_ozp0 = nullptr;
    HTestDetail* d_det = nullptr;

    cudaMalloc(&d_Sall,    5 * 2048 * sizeof(f72));
    cudaMalloc(&d_wall,    2048 * sizeof(float));
    cudaMalloc(&d_S8,      8 * static_cast<size_t>(n_hstat) * sizeof(f72));
    cudaMalloc(&d_wh,      n_hstat * sizeof(float));
    cudaMalloc(&d_h_norm,  sizeof(float));
    cudaMalloc(&d_ts,      2048 * sizeof(f72));
    cudaMalloc(&d_s3s,     2048 * sizeof(f72));
    cudaMalloc(&d_s4s,     2048 * sizeof(f72));
    cudaMalloc(&d_ws,      2048 * sizeof(float));
    cudaMalloc(&d_tmid,    sizeof(f72));
    cudaMalloc(&d_thalf,   sizeof(float));
    cudaMalloc(&d_sin0,    2048 * sizeof(float));
    cudaMalloc(&d_cos0,    2048 * sizeof(float));
    cudaMalloc(&d_dt0,     MAX_PAIRS * sizeof(f72));
    cudaMalloc(&d_ds3,     MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_ds4,     MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_dsin,    MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_dcos,    MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_tbar,    MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_pw,      MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_np,      sizeof(int));
    cudaMalloc(&d_bval,    MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_bf0,     MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_bf1,     MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_bx,      MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_by,      MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_top128,  128 * sizeof(int));
    cudaMalloc(&d_top64,   64  * sizeof(int));
    cudaMalloc(&d_zf0,     2 * N_Z2A_MAX * sizeof(f72));
    cudaMalloc(&d_zf1,     2 * N_Z2A_MAX * sizeof(float));
    cudaMalloc(&d_zf2,     2 * N_Z2A_MAX * sizeof(float));
    cudaMalloc(&d_zx,      2 * N_Z2A_MAX * sizeof(float));
    cudaMalloc(&d_zy,      2 * N_Z2A_MAX * sizeof(float));
    cudaMalloc(&d_zdom,    2 * N_Z2A_MAX * sizeof(float));
    cudaMalloc(&d_zsc,     N_Z2A_MAX * sizeof(float));
    cudaMalloc(&d_zf0_tmp, 65536 * sizeof(f72));
    cudaMalloc(&d_zf1_tmp, 65536 * sizeof(float));
    cudaMalloc(&d_zx_tmp,  65536 * sizeof(float));
    cudaMalloc(&d_zy_tmp,  65536 * sizeof(float));
    cudaMalloc(&d_cands4,  N_Z2B_MAX * sizeof(CandidateP));
    cudaMalloc(&d_cands8,  65536 * sizeof(CandidateP8));
    cudaMalloc(&d_ozS,     5ULL * n_ph_pad * 48);
    cudaMalloc(&d_ozP,     5ULL * N_Z2B_MAX * 48);
    cudaMalloc(&d_ozp0,    N_Z2B_MAX * sizeof(uint32_t));
    cudaMalloc(&d_ozH,     N_Z2B_MAX * sizeof(float));
    cudaMalloc(&d_det,     sizeof(HTestDetail));

    std::vector<f72>   h_Sall(5 * n_ph), h_S8(8 * n_hstat, {0,0,0});
    std::vector<float> h_wall(n_ph), h_wh(n_hstat);
    double sw2 = 0.0;
    for (int i = 0; i < n_ph; ++i) {
        h_wall[i] = static_cast<float>(data.weights[i]);
        for (int p = 0; p < 5; ++p) h_Sall[p * n_ph + i] = f72_from_double(data.S_all[p * data.n_total + i]);
    }
    for (int i = 0; i < n_hstat; ++i) {
        h_wh[i] = static_cast<float>(data.h_weights[i]);
        sw2 += data.h_weights[i] * data.h_weights[i];
        for (int p = 0; p < 5; ++p) h_S8[p * n_hstat + i] = f72_from_double(data.h_S[p * n_hstat + i]);
    }
    float h_norm = static_cast<float>(2.0 / std::max(1e-12, sw2));
    cudaMemcpy(d_Sall,   h_Sall.data(), h_Sall.size() * sizeof(f72),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_wall,   h_wall.data(), h_wall.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_S8,     h_S8.data(),   h_S8.size()   * sizeof(f72),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_wh,     h_wh.data(),   h_wh.size()   * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h_norm, &h_norm,       sizeof(float),                 cudaMemcpyHostToDevice);

    OzakiMap32 oz_map32 = make_ozaki_map32();
    OzakiMap48 oz_map48 = make_ozaki_map48(binary_mode);
    if (f2_mode) {
        gpu_torus_fill_S5_f2_kernel<<<(n_hstat + 127) / 128, 128>>>(d_S8, n_hstat);
        gpu_ozaki48_slice_photons_kernel<<<(n_ph_pad + 127) / 128, 128>>>(d_S8, n_hstat, n_ph_pad, 0, oz_map48, d_ozS);
    } else if (!binary_mode) {
        gpu_ozaki32_slice_photons_kernel<<<(n_ph_pad + 127) / 128, 128>>>(d_S8, n_hstat, n_ph_pad, oz_map32, d_ozS);
    }

    // For full_orb_mode, reference T_asc = 0 at PEPOCH because (X = a1 cos psi0, Y = a1 sin psi0) sweeps all 360 deg!
    f72 opt_forb72 = binary_mode ? f72_from_double(1.0 / cfg.binary_pb_sec) : f72_f(0.0f);
    f72 opt_tasc72 = (binary_mode && !full_orb_mode) ? f72_from_double(cfg.binary_tasc_sec) : f72_f(0.0f);
    gpu_torus_sort_photons_kernel<<<1, 256>>>(
        d_Sall, d_wall, n_ph, dra0_72, ddec0_72, d_ts, d_s3s, d_s4s, d_ws, d_tmid, d_thalf,
        binary_mode ? 1 : 0, opt_forb72, opt_tasc72, d_sin0, d_cos0);
    cudaDeviceSynchronize();

    f72 h_tmid{};
    cudaMemcpy(&h_tmid, d_tmid, sizeof(f72), cudaMemcpyDeviceToHost);
    double tmid_d = f72_to_double(h_tmid);

    std::vector<HexPoint2D> orb_hex;
    if (full_orb_mode) {
        orb_hex = build_a2_hex_annulus(cfg.binary_a1_min, cfg.binary_a1_max, cfg.binary_orb_step);
        out.orbit_hex_templates = static_cast<int>(orb_hex.size());
    }

    float cur_w_lag = -1.0f;
    int   h_np      = 0;

    float f_cursor = std::max(0.0f, cfg.f_min_hz);
    float f_end    = std::max(f_cursor + 0.1f, cfg.f_max_hz);
    const float min_f_guard = std::max(0.000176f, cfg.f_min_hz > 0.0f ? cfg.f_min_hz * 0.45f : 0.000176f);
    const float max_f_guard = cfg.f_max_hz * 1.05f;

    while (f_cursor < f_end - 1e-4f && !out.locked_on) {
        int   N_LAGS_BAND = MAX_N_LAGS;
        float W_USE       = 4194304.0f;
        float band_bw     = 16.0f;
        int   n_search_bins = N_LAGS_BAND;
        float f1_lo       = cfg.f1_min;
        float f1_hi       = cfg.f1_max;
        float f1_step     = 6.0e-16f;

        if (full_orb_mode) {
            N_LAGS_BAND   = 1 << 22;
            W_USE         = 524288.0f;
            band_bw       = 2.0f;
            n_search_bins = N_LAGS_BAND >> 1;
            f1_lo         = cfg.user_set_f1 ? cfg.f1_min : -2.5e-14f;
            f1_step       = 5.0e-15f;
        } else if (binary_mode) {
            N_LAGS_BAND   = 1 << 26;
            W_USE         = 4194304.0f;
            band_bw       = 4.0f;
            n_search_bins = N_LAGS_BAND >> 1;
            f1_lo         = cfg.user_set_f1 ? cfg.f1_min : -2.5e-14f;
            f1_step       = 1.8e-15f;
        } else if (sky_mode) {
            if (f_cursor < 32.0f) {
                N_LAGS_BAND = 1 << 24;
                W_USE       = 4194304.0f;
                band_bw     = 1.0f;
                f1_step     = 1.4e-15f;
            } else if (f_cursor < 128.0f) {
                if (cfg.sky_radius_deg >= 0.05f) {
                    N_LAGS_BAND = 1 << 23;
                    W_USE       = 524288.0f;
                    band_bw     = 4.0f;
                    f1_step     = 5.0e-15f;
                } else {
                    N_LAGS_BAND = 1 << 24;
                    W_USE       = 2097152.0f;
                    band_bw     = 2.0f;
                    f1_step     = 2.8e-15f;
                }
            } else {
                if (cfg.sky_radius_deg >= 0.05f) {
                    N_LAGS_BAND = 1 << 22;
                    W_USE       = 262144.0f;
                    band_bw     = 4.0f;
                    f1_step     = 8.0e-15f;
                } else {
                    N_LAGS_BAND = 1 << 23;
                    W_USE       = 524288.0f;
                    band_bw     = 4.0f;
                    f1_step     = 5.0e-15f;
                }
                if (!cfg.user_set_f1) f1_lo = -2.5e-14f;
            }
            n_search_bins = N_LAGS_BAND >> 1; // lower half of Nyquist -> zero CIC roll-off!
        } else {
            bool fast_msp_band = (!f2_mode && f_cursor >= 160.0f);
            N_LAGS_BAND   = 1 << 27;
            W_USE         = fast_msp_band ? 16777216.0f : 4194304.0f;
            band_bw       = fast_msp_band ? 4.0f : 16.0f;
            n_search_bins = N_LAGS_BAND;
            if (!cfg.user_set_f1 && fast_msp_band) f1_lo = -2.5e-14f;
            f1_step       = fast_msp_band ? 2.0e-16f : 6.0e-16f;
        }

        if (N_LAGS_BAND != cur_plan_lags) {
            if (cur_plan_lags > 0) cufftDestroy(plan);
            if (cufftPlan1d(&plan, N_LAGS_BAND << 1, CUFFT_C2R, 1) != CUFFT_SUCCESS) {
                cudaFree(d_buf);
                return false;
            }
            cur_plan_lags = N_LAGS_BAND;
        }

        float INV_DT = static_cast<float>(N_LAGS_BAND) / W_USE;
        float DF_BIN = 1.0f / (2.0f * W_USE);
        int   n_search_chunks = n_search_bins / 4096;

        float pair_pad = sky_mode ? 250.0f : (full_orb_mode ? 5.0f : 0.0f);
        if (W_USE + pair_pad != cur_w_lag) {
            cudaMemsetAsync(d_np, 0, sizeof(int));
            gpu_torus_build_pairs_kernel<<<(n_ph + 255) / 256, 256>>>(
                d_ts, d_s3s, d_s4s, d_ws,
                binary_mode ? d_sin0 : nullptr, full_orb_mode ? d_cos0 : nullptr,
                n_ph, W_USE + pair_pad, 0.01f, MAX_PAIRS,
                d_dt0, d_ds3, d_ds4, d_dsin, d_dcos, d_tbar, d_pw, d_np);
            cudaMemcpy(&h_np, d_np, sizeof(int), cudaMemcpyDeviceToHost);
            h_np = std::min(h_np, MAX_PAIRS);
            cur_w_lag = W_USE + pair_pad;
        }

        float hex_step_deg = 0.0f;
        std::vector<HexPoint2D> sky_hex;
        if (sky_mode) {
            float f_hi = f_cursor + band_bw;
            hex_step_deg = (5400.0f / (f_hi * W_USE)) * (180.0f / 3.14159265f);
            sky_hex = build_a2_hex_annulus(0.0f, cfg.sky_radius_deg, hex_step_deg);
            out.sky_hex_points = std::max(out.sky_hex_points, static_cast<int>(sky_hex.size()));
        }

        double ts0 = torus_wall_sec();
        gpu_torus_init_val_kernel<<<(n_search_chunks + 255) / 256, 256>>>(d_bval, n_search_chunks, -1e30f);

        int n_f1 = std::max(1, static_cast<int>(std::ceil((f1_hi - f1_lo) / f1_step)) + 1);
        int band_ffts = 0;

        if (sky_mode) {
            for (const auto& hp : sky_hex) {
                float dra_tr  = hp.x / static_cast<float>(15.0 * cos_dec);
                float ddec_tr = hp.y;
                for (int id = 0; id < n_f1; ++id) {
                    float f1_tr = f1_lo + id * f1_step;
                    cudaMemsetAsync(d_buf, 0, static_cast<size_t>(N_LAGS_BAND + 1) * sizeof(cufftComplex));
                    gpu_torus_scatter_c2r_kernel<<<(h_np + 255) / 256, 256>>>(
                        d_dt0, d_ds3, d_ds4, d_dsin, d_dcos, d_tbar, d_pw, d_np, MAX_PAIRS,
                        f_cursor, f1_tr, dra_tr, ddec_tr, 0.0f, 0.0f, INV_DT, N_LAGS_BAND + 1, n_harm_stack, d_buf);
                    cufftExecC2R(plan, d_buf, d_spec);
                    gpu_torus_whiten_and_peak_kernel<<<n_search_chunks, 256>>>(
                        d_spec, n_search_bins, f_cursor, DF_BIN, f1_tr, dra_tr, ddec_tr, d_bval, d_bf0, d_bf1, d_bx, d_by);
                    ++band_ffts;
                }
            }
        } else if (full_orb_mode) {
            int orb_harm = std::min(2, n_harm_stack);
            for (const auto& op : orb_hex) {
                for (int id = 0; id < n_f1; ++id) {
                    float f1_tr = f1_lo + id * f1_step;
                    cudaMemsetAsync(d_buf, 0, static_cast<size_t>(N_LAGS_BAND + 1) * sizeof(cufftComplex));
                    gpu_torus_scatter_c2r_kernel<<<(h_np + 255) / 256, 256>>>(
                        d_dt0, d_ds3, d_ds4, d_dsin, d_dcos, d_tbar, d_pw, d_np, MAX_PAIRS,
                        f_cursor, f1_tr, 0.0f, 0.0f, op.x, op.y, INV_DT, N_LAGS_BAND + 1, orb_harm, d_buf);
                    cufftExecC2R(plan, d_buf, d_spec);
                    gpu_torus_whiten_and_peak_kernel<<<n_search_chunks, 256>>>(
                        d_spec, n_search_bins, f_cursor, DF_BIN, f1_tr, op.x, op.y, d_bval, d_bf0, d_bf1, d_bx, d_by);
                    ++band_ffts;
                }
            }
        } else {
            int n_a1 = binary_mode ? std::max(1, static_cast<int>(std::ceil((cfg.binary_a1_max - cfg.binary_a1_min) / cfg.binary_a1_step)) + 1) : 1;
            int use_harm = binary_mode ? std::min(2, n_harm_stack) : n_harm_stack;
            for (int ia = 0; ia < n_a1; ++ia) {
                float a1_tr = binary_mode ? (cfg.binary_a1_min + ia * cfg.binary_a1_step) : 0.0f;
                for (int id = 0; id < n_f1; ++id) {
                    float f1_tr = f1_lo + id * f1_step;
                    cudaMemsetAsync(d_buf, 0, static_cast<size_t>(N_LAGS_BAND + 1) * sizeof(cufftComplex));
                    gpu_torus_scatter_c2r_kernel<<<(h_np + 255) / 256, 256>>>(
                        d_dt0, d_ds3, d_ds4, d_dsin, d_dcos, d_tbar, d_pw, d_np, MAX_PAIRS,
                        f_cursor, f1_tr, 0.0f, 0.0f, a1_tr, 0.0f, INV_DT, N_LAGS_BAND + 1, use_harm, d_buf);
                    cufftExecC2R(plan, d_buf, d_spec);
                    gpu_torus_whiten_and_peak_kernel<<<n_search_chunks, 256>>>(
                        d_spec, n_search_bins, f_cursor, DF_BIN, f1_tr, a1_tr, 0.0f,
                        d_bval, d_bf0, d_bf1, binary_mode ? d_bx : nullptr, nullptr);
                    ++band_ffts;
                }
            }
        }
        out.total_ffts += band_ffts;
        cudaDeviceSynchronize();
        double band_s1_ms = (torus_wall_sec() - ts0) * 1e3;
        out.stage1_ms += band_s1_ms;

        double tz0 = torus_wall_sec();
        float  band_H = 0.0f, band_sig = 0.0f;
        f72    win_p[5]   = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
        f72    win_f2     = {0,0,0};
        float  win_a1     = 0.0f;
        double win_pb     = 0.0, win_tasc = 0.0;
        double win_dra_hr = dra0_hr, win_ddec_deg = ddec0_deg;

        if (!f2_mode && !binary_mode && !sky_mode) {
            // Mode A: 4D Localized (Standard Top-64 -> 65k Ozaki OR Deep Top-128 -> 262k Ozaki!)
            int top_chunks = std::min(n_search_chunks, cfg.deep_followup ? 128 : 64);
            int n_z2a_tot  = top_chunks * 64 * 64;
            int top_z2a    = cfg.deep_followup ? 64 : 16;
            int n_oz_tot   = top_z2a * 2 * 64 * 32;

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, top_chunks, d_top128);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top128,        sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float s2a_f0 = (3.0f / W_USE) / 64.0f;
            float s2a_f1 = (1.6f * f1_step) / 64.0f;
            gpu_torus_4d_18blk_kernel<<<n_z2a_tot / 256, 256>>>(
                d_top128, top_chunks, d_bf0, d_bf1, f72_f(f_cursor), s2a_f0, s2a_f1,
                d_ts, d_ws, n_ph, d_zf0, d_zf1, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, n_z2a_tot, top_z2a, d_top64);
            float s2b_f0 = (2.5f * s2a_f0) / 64.0f;
            float s2b_f1 = (2.2f * s2a_f1) / 32.0f;
            gpu_torus_build_4d_ozaki_cands_kernel<<<n_oz_tot / 256, 256>>>(
                d_top64, top_z2a, d_zf0, d_zf1, d_tmid, dra0_72, ddec0_72,
                min_f_guard, max_f_guard, s2b_f0, s2b_f1, d_cands4);

            gpu_ozaki32_slice_cands_kernel<<<n_oz_tot / 256, 256>>>(d_cands4, n_oz_tot, n_oz_tot, oz_map32, d_ozP, d_ozp0);
            gpu_ozaki32_htest_imma_kernel<<<n_oz_tot / 16, 128>>>(
                d_ozP, d_ozp0, n_oz_tot, n_oz_tot, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);
            gpu_torus_mask_invalid_cands_kernel<<<n_oz_tot / 256, 256>>>(d_cands4, n_oz_tot, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, n_oz_tot, 1, d_top64);
            int bi = 0;
            cudaMemcpy(&bi,     d_top64,    sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H, d_ozH + bi, sizeof(float), cudaMemcpyDeviceToHost);
            CandidateP wc{};
            cudaMemcpy(&wc, d_cands4 + bi, sizeof(CandidateP), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];
        } else if (sky_mode) {
            // Mode C: 6D Blind-Sky Honeycomb + 3-Rung (144->64->18 1-yr Orbit) + 4-Pass Joint 6D Ozaki Polish!
            int top_k0 = std::min(n_search_chunks, 8);
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, top_k0, d_top128);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top128,        sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float a_hex_cyc = 2.7e6f / W_USE;
            float q1_span_h = 2.2f;
            float q2_span_h = std::min(2.0f, std::max(1.1f, 16.0f * (0.80f / a_hex_cyc)));
            float q3_span_h = std::min(2.0f, std::max(0.55f, 16.0f * (0.36f / a_hex_cyc)));

            float q1_f0   = (2.6f / W_USE) / 16.0f;
            float q1_f1   = (1.8f * f1_step) / 8.0f;
            float q1_ddec = (q1_span_h * hex_step_deg) / 16.0f;
            float q1_dra  = q1_ddec / static_cast<float>(15.0 * cos_dec);
            gpu_torus_6d_sky_nblk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                144, 0, d_top128, d_bf0, nullptr, d_bf1, d_bx, d_by, f72_f(f_cursor), q1_f0, q1_f1, q1_dra, q1_ddec,
                d_ts, d_s3s, d_s4s, d_ws, n_ph, d_zf0, d_zf1, d_zx, d_zy, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 16, d_top128);
            float q2_f0   = (3.4f * q1_f0) / 16.0f;
            float q2_f1   = (2.4f * q1_f1) / 8.0f;
            float q2_ddec = (q2_span_h * hex_step_deg) / 16.0f;
            float q2_dra  = q2_ddec / static_cast<float>(15.0 * cos_dec);
            gpu_torus_6d_sky_nblk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                64, 1, d_top128, nullptr, d_zf0, d_zf1, d_zx, d_zy, f72_f(0.0f), q2_f0, q2_f1, q2_dra, q2_ddec,
                d_ts, d_s3s, d_s4s, d_ws, n_ph, d_zf0 + N_Z2A_MAX, d_zf1 + N_Z2A_MAX, d_zx + N_Z2A_MAX, d_zy + N_Z2A_MAX, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 16, d_top128);
            float q_step_f0   = (3.4f * q2_f0) / 16.0f;
            float q_step_f1   = (2.4f * q2_f1) / 8.0f;
            float q_step_ddec = (q3_span_h * hex_step_deg) / 16.0f;
            float q_step_dra  = q_step_ddec / static_cast<float>(15.0 * cos_dec);
            gpu_torus_6d_sky_nblk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                18, 1, d_top128, nullptr, d_zf0 + N_Z2A_MAX, d_zf1 + N_Z2A_MAX, d_zx + N_Z2A_MAX, d_zy + N_Z2A_MAX, f72_f(0.0f),
                q_step_f0, q_step_f1, q_step_dra, q_step_ddec,
                d_ts, d_s3s, d_s4s, d_ws, n_ph, d_zf0, d_zf1, d_zx, d_zy, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 1, d_top64);
            int zb = 0;
            cudaMemcpy(&zb, d_top64, sizeof(int), cudaMemcpyDeviceToHost);
            f72 bf0{}; float bf1 = 0, bdra = 0, bddec = 0;
            cudaMemcpy(&bf0,   d_zf0 + zb, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf1,   d_zf1 + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&bdra,  d_zx  + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&bddec, d_zy  + zb, sizeof(float), cudaMemcpyDeviceToHost);

            const float base_dra_f  = static_cast<float>(dra0_hr);
            const float base_ddec_f = static_cast<float>(ddec0_deg);

            // Pass 1 (128 F0 x 512 F1 = 65,536)
            float p1_f0 = (4.0f * q_step_f0) / 128.0f, p1_f1 = (4.0f * q_step_f1) / 512.0f;
            gpu_torus_build_6d_sky_ozaki_kernel<<<65536 / 256, 256>>>(
                bf0, bf1, bdra, bddec, base_dra_f, base_ddec_f, d_tmid, 128, 512, 1, 1,
                p1_f0, p1_f1, 0.0f, 0.0f, min_f_guard, max_f_guard,
                d_zf0_tmp, d_zf1_tmp, d_zx_tmp, d_zy_tmp, d_cands4);
            gpu_ozaki32_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, 65536, oz_map32, d_ozP, d_ozp0);
            gpu_ozaki32_htest_imma_kernel<<<65536 / 16, 128>>>(d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);
            gpu_torus_mask_invalid_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, d_ozH);
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            cudaMemcpy(&zb,  d_top64,        sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf0, d_zf0_tmp + zb, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf1, d_zf1_tmp + zb, sizeof(float), cudaMemcpyDeviceToHost);

            // Pass 2 (16 F0 x 4 F1 x 32 RA x 32 Dec = 65,536)
            float p2_f0   = (4.0f * p1_f0) / 16.0f, p2_f1 = (4.0f * p1_f1) / 4.0f;
            float p2_ddec = (10.0f * q_step_ddec) / 32.0f, p2_dra = (10.0f * q_step_dra) / 32.0f;
            gpu_torus_build_6d_sky_ozaki_kernel<<<65536 / 256, 256>>>(
                bf0, bf1, bdra, bddec, base_dra_f, base_ddec_f, d_tmid, 16, 4, 32, 32,
                p2_f0, p2_f1, p2_dra, p2_ddec, min_f_guard, max_f_guard,
                d_zf0_tmp, d_zf1_tmp, d_zx_tmp, d_zy_tmp, d_cands4);
            gpu_ozaki32_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, 65536, oz_map32, d_ozP, d_ozp0);
            gpu_ozaki32_htest_imma_kernel<<<65536 / 16, 128>>>(d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);
            gpu_torus_mask_invalid_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, d_ozH);
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            cudaMemcpy(&zb,    d_top64,        sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf0,   d_zf0_tmp + zb, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf1,   d_zf1_tmp + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&bdra,  d_zx_tmp  + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&bddec, d_zy_tmp  + zb, sizeof(float), cudaMemcpyDeviceToHost);

            // Pass 3 (16 F0 x 16 F1 x 16 RA x 16 Dec = 65,536)
            float p3_f0   = (3.0f * p2_f0) / 16.0f, p3_f1 = (3.0f * p2_f1) / 16.0f;
            float p3_ddec = (3.0f * p2_ddec) / 16.0f, p3_dra = (3.0f * p2_dra) / 16.0f;
            gpu_torus_build_6d_sky_ozaki_kernel<<<65536 / 256, 256>>>(
                bf0, bf1, bdra, bddec, base_dra_f, base_ddec_f, d_tmid, 16, 16, 16, 16,
                p3_f0, p3_f1, p3_dra, p3_ddec, min_f_guard, max_f_guard,
                d_zf0_tmp, d_zf1_tmp, d_zx_tmp, d_zy_tmp, d_cands4);
            gpu_ozaki32_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, 65536, oz_map32, d_ozP, d_ozp0);
            gpu_ozaki32_htest_imma_kernel<<<65536 / 16, 128>>>(d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);
            gpu_torus_mask_invalid_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, d_ozH);
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            cudaMemcpy(&zb,    d_top64,        sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf0,   d_zf0_tmp + zb, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&bf1,   d_zf1_tmp + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&bdra,  d_zx_tmp  + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&bddec, d_zy_tmp  + zb, sizeof(float), cudaMemcpyDeviceToHost);

            // Pass 4 (16 F0 x 16 F1 x 16 RA x 16 Dec = 65,536): sub-0.05" final 6D lock!
            gpu_torus_build_6d_sky_ozaki_kernel<<<65536 / 256, 256>>>(
                bf0, bf1, bdra, bddec, base_dra_f, base_ddec_f, d_tmid, 16, 16, 16, 16,
                (3.0f * p3_f0) / 16.0f, (3.0f * p3_f1) / 16.0f, (3.0f * p3_dra) / 16.0f, (3.0f * p3_ddec) / 16.0f,
                min_f_guard, max_f_guard,
                d_zf0_tmp, d_zf1_tmp, d_zx_tmp, d_zy_tmp, d_cands4);
            gpu_ozaki32_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, 65536, oz_map32, d_ozP, d_ozp0);
            gpu_ozaki32_htest_imma_kernel<<<65536 / 16, 128>>>(d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);
            gpu_torus_mask_invalid_cands_kernel<<<65536 / 256, 256>>>(d_cands4, 65536, d_ozH);
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            cudaMemcpy(&zb,     d_top64,      sizeof(int),        cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H, d_ozH + zb,   sizeof(float),      cudaMemcpyDeviceToHost);
            CandidateP wc{};
            float fdra = 0.0f, fddec = 0.0f;
            cudaMemcpy(&wc,    d_cands4 + zb, sizeof(CandidateP), cudaMemcpyDeviceToHost);
            cudaMemcpy(&fdra,  d_zx_tmp + zb, sizeof(float),      cudaMemcpyDeviceToHost);
            cudaMemcpy(&fddec, d_zy_tmp + zb, sizeof(float),      cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];
            win_dra_hr   = dra0_hr   + static_cast<double>(fdra);
            win_ddec_deg = ddec0_deg + static_cast<double>(fddec);
        } else if (f2_mode) {
            // Mode B: 5D (+F2) Timing-Noise / Young Pulsar Braking
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, 8, d_top64);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top64,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float s2a_f0 = (3.0f / W_USE) / 32.0f;
            float s2a_f1 = (1.6f * f1_step) / 32.0f;
            float s2a_f2 = (2.0f * cfg.f2_max) / 31.0f;
            gpu_torus_5d_18blk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                d_top64, d_bf0, d_bf1, f72_f(f_cursor), d_thalf,
                s2a_f0, s2a_f1, -cfg.f2_max, s2a_f2,
                d_ts, d_ws, n_ph, d_zf0, d_zf1, d_zf2, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 2, d_top64);
            float p1_f0 = (2.4f * s2a_f0) / 64.0f;
            float p1_f1 = (2.6f * s2a_f1) / 16.0f;
            float p1_f2 = std::max(5.8e-26f, (3.2f * s2a_f2) / 32.0f);
            gpu_torus_build_5d_ozaki_cands_kernel<<<65536 / 256, 256>>>(
                d_top64, 2, 64, 16, 32, d_zf0, d_zf1, d_zf2, d_tmid, d_thalf, dra0_72, ddec0_72,
                p1_f0, p1_f1, p1_f2, d_zf0 + N_Z2A_MAX, d_zf1 + N_Z2A_MAX, d_zf2 + N_Z2A_MAX, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands8, 65536, 65536, 0, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<65536 / 16, 128>>>(
                d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            gpu_torus_build_5d_ozaki_cands_kernel<<<65536 / 256, 256>>>(
                d_top64, 1, 64, 32, 32, d_zf0 + N_Z2A_MAX, d_zf1 + N_Z2A_MAX, d_zf2 + N_Z2A_MAX, d_tmid, d_thalf, dra0_72, ddec0_72,
                (3.0f * p1_f0) / 64.0f, (3.0f * p1_f1) / 32.0f, (3.0f * p1_f2) / 32.0f,
                nullptr, nullptr, nullptr, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands8, 65536, 65536, 0, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<65536 / 16, 128>>>(
                d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            int bi = 0;
            cudaMemcpy(&bi,     d_top64,    sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H, d_ozH + bi, sizeof(float), cudaMemcpyDeviceToHost);
            CandidateP8 wc{};
            cudaMemcpy(&wc, d_cands8 + bi, sizeof(CandidateP8), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];
            win_f2 = wc.p[5];
        } else if (full_orb_mode) {
            // Mode D1: Full-360-Deg Unknown-T_asc 7D Spider-Binary A2 Hexagonal (X, Y) Sweep!
            int top_k0 = std::min(n_search_chunks, 4);
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, top_k0, d_top128);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top128,        sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float st_f0_1  = (2.6f / W_USE) / 16.0f;
            float st_f1_1  = (1.6f * f1_step) / 4.0f;
            float st_xy_1  = (1.3f * cfg.binary_orb_step) / 16.0f;
            float st_dom_1 = 0.0030f / 8.0f;
            gpu_torus_7d_fullorb_nblk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                144, 0, d_top128, d_bf0, nullptr, d_bf1, d_bx, d_by, nullptr,
                f72_f(f_cursor), st_f0_1, st_f1_1, st_xy_1, st_dom_1,
                d_ts, d_ws, d_sin0, d_cos0, n_ph, d_zf0, d_zf1, d_zx, d_zy, d_zdom, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 4, d_top128);
            float st_f0_2  = (3.2f * st_f0_1)  / 16.0f;
            float st_f1_2  = (2.4f * st_f1_1)  / 4.0f;
            float st_xy_2  = (3.2f * st_xy_1)  / 16.0f;
            float st_dom_2 = (2.8f * st_dom_1) / 8.0f;
            gpu_torus_7d_fullorb_nblk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                24, 1, d_top128, nullptr, d_zf0, d_zf1, d_zx, d_zy, d_zdom,
                f72_f(0.0f), st_f0_2, st_f1_2, st_xy_2, st_dom_2,
                d_ts, d_ws, d_sin0, d_cos0, n_ph,
                d_zf0 + N_Z2A_MAX, d_zf1 + N_Z2A_MAX, d_zx + N_Z2A_MAX, d_zy + N_Z2A_MAX, d_zdom + N_Z2A_MAX, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 1, d_top64);
            int zb = 0;
            cudaMemcpy(&zb, d_top64, sizeof(int), cudaMemcpyDeviceToHost);
            f72 zf0{}; float zf1 = 0, zx = 0, zy = 0, zdom = 0;
            cudaMemcpy(&zf0,  d_zf0  + N_Z2A_MAX + zb, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&zf1,  d_zf1  + N_Z2A_MAX + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zx,   d_zx   + N_Z2A_MAX + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zy,   d_zy   + N_Z2A_MAX + zb, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zdom, d_zdom + N_Z2A_MAX + zb, sizeof(float), cudaMemcpyDeviceToHost);

            float za1 = std::hypot(zx, zy);
            double psi0_cyc = std::atan2(static_cast<double>(zy), static_cast<double>(zx)) / 6.28318530717958647692;
            double f_orb0   = 1.0 / cfg.binary_pb_sec;
            double f_orb_2a = f_orb0 + static_cast<double>(zdom) / 134217728.0;
            double tasc_2a  = tmid_d - (f_orb0 * tmid_d - psi0_cyc) / f_orb_2a;

            gpu_torus_fill_7d_orb_S_kernel<<<(n_hstat + 127) / 128, 128>>>(
                d_S8, n_hstat, dra0_72, ddec0_72, f72_from_double(f_orb_2a), f72_from_double(tasc_2a), d_tmid);
            gpu_ozaki48_slice_photons_kernel<<<(n_ph_pad + 127) / 128, 128>>>(d_S8, n_hstat, n_ph_pad, 1, oz_map48, d_ozS);

            float p1_f0 = (1.8f * st_f0_2) / 64.0f;
            float p1_f1 = (3.0f * st_f1_2) / 1024.0f;
            gpu_torus_build_7d_ozaki_pass1_kernel<<<65536 / 256, 256>>>(
                zf0, zf1, za1, d_tmid, dra0_72, ddec0_72, p1_f0, p1_f1, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands8, 65536, 65536, 1, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<65536 / 16, 128>>>(
                d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            cudaMemcpy(&zb, d_top64, sizeof(int), cudaMemcpyDeviceToHost);
            CandidateP8 p1_win{};
            cudaMemcpy(&p1_win, d_cands8 + zb, sizeof(CandidateP8), cudaMemcpyDeviceToHost);

            float s2b_f0       = (3.0f * p1_f0) / 16.0f;
            float s2b_f1       = (3.0f * p1_f1) / 8.0f;
            float s2b_a1       = (3.0f * st_xy_2) / 8.0f;
            float s2b_dpsi_cyc = 0.0012f / 8.0f;
            float s2b_dom_rad  = 6.2831853f * (3.0f * st_dom_2) / 8.0f;
            gpu_torus_build_7d_ozaki_pass2_kernel<<<65536 / 256, 256>>>(
                p1_win.p[1], p1_win.p[2], za1, dra0_72, ddec0_72,
                s2b_f0, s2b_f1, s2b_a1, s2b_dpsi_cyc, s2b_dom_rad, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands8, 65536, 65536, 1, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<65536 / 16, 128>>>(
                d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            int p2_best = 0;
            cudaMemcpy(&p2_best, d_top64,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H,  d_ozH + p2_best, sizeof(float), cudaMemcpyDeviceToHost);
            CandidateP8 wc{};
            cudaMemcpy(&wc, d_cands8 + p2_best, sizeof(CandidateP8), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];

            int ja   = (p2_best >> 6) & 7;
            int jpsi = (p2_best >> 3) & 7;
            int jom  = p2_best & 7;
            win_a1 = za1 + (ja - 3.5f) * s2b_a1;
            double dpsi_cyc_fin = (jpsi - 3.5) * s2b_dpsi_cyc;
            double dom_cyc_fin  = ((jom  - 3.5) * s2b_dom_rad) / 6.283185307179586;
            double rec_forb = f_orb_2a + dom_cyc_fin / 134217728.0;
            win_pb   = 1.0 / rec_forb;
            win_tasc = tmid_d - (f_orb_2a * (tmid_d - tasc_2a) - dpsi_cyc_fin) / rec_forb;
        } else {
            // Mode D2: Optical Narrow-T_asc 7D Spider-Binary
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, 8, d_top64);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top64,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float step_f0   = (3.0f / W_USE) / 16.0f;
            float step_a1   = (1.4f * cfg.binary_a1_step) / 8.0f;
            float step_dpsi = 0.0040f / 32.0f;
            float step_dom  = 0.0030f / 16.0f;
            gpu_torus_7d_18blk_kernel<<<N_Z2A_MAX / 256, 256>>>(
                d_top64, d_bf0, d_bf1, d_bx, f72_f(f_cursor),
                step_f0, step_a1, step_dpsi, step_dom,
                d_ts, d_ws, d_sin0, d_cos0, n_ph,
                d_zf0, d_zf1, d_zx, d_zy, d_zdom, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A_MAX, 1, d_top64);
            int zbest = 0;
            cudaMemcpy(&zbest, d_top64, sizeof(int), cudaMemcpyDeviceToHost);
            f72   zf0_mid{};
            float zf1 = 0, za1 = 0, zdpsi = 0, zdom = 0;
            cudaMemcpy(&zf0_mid, d_zf0  + zbest, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&zf1,     d_zf1  + zbest, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&za1,     d_zx   + zbest, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zdpsi,   d_zy   + zbest, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zdom,    d_zdom + zbest, sizeof(float), cudaMemcpyDeviceToHost);

            double f_orb_2a = (1.0 / cfg.binary_pb_sec) + static_cast<double>(zdom) / 134217728.0;
            double psi_mid  = (1.0 / cfg.binary_pb_sec) * (tmid_d - cfg.binary_tasc_sec) - static_cast<double>(zdpsi);
            double tasc_2a  = tmid_d - psi_mid / f_orb_2a;

            gpu_torus_fill_7d_orb_S_kernel<<<(n_hstat + 127) / 128, 128>>>(
                d_S8, n_hstat, dra0_72, ddec0_72, f72_from_double(f_orb_2a), f72_from_double(tasc_2a), d_tmid);
            gpu_ozaki48_slice_photons_kernel<<<(n_ph_pad + 127) / 128, 128>>>(d_S8, n_hstat, n_ph_pad, 1, oz_map48, d_ozS);

            float p1_f0 = (2.4f * step_f0) / 64.0f;
            float p1_f1 = (2.4f * f1_step) / 1024.0f;
            gpu_torus_build_7d_ozaki_pass1_kernel<<<65536 / 256, 256>>>(
                zf0_mid, zf1, za1, d_tmid, dra0_72, ddec0_72, p1_f0, p1_f1, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands8, 65536, 65536, 1, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<65536 / 16, 128>>>(
                d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            int p1_best = 0;
            cudaMemcpy(&p1_best, d_top64, sizeof(int), cudaMemcpyDeviceToHost);
            CandidateP8 p1_win{};
            cudaMemcpy(&p1_win, d_cands8 + p1_best, sizeof(CandidateP8), cudaMemcpyDeviceToHost);

            float s2b_f0       = (3.0f * p1_f0) / 16.0f;
            float s2b_f1       = (3.0f * p1_f1) / 8.0f;
            float s2b_a1       = (2.4f * step_a1) / 8.0f;
            float s2b_dpsi_cyc = (2.4f * step_dpsi) / 8.0f;
            float s2b_dom_rad  = 6.2831853f * (2.4f * step_dom) / 8.0f;
            gpu_torus_build_7d_ozaki_pass2_kernel<<<65536 / 256, 256>>>(
                p1_win.p[1], p1_win.p[2], za1, dra0_72, ddec0_72,
                s2b_f0, s2b_f1, s2b_a1, s2b_dpsi_cyc, s2b_dom_rad, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<65536 / 256, 256>>>(d_cands8, 65536, 65536, 1, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<65536 / 16, 128>>>(
                d_ozP, d_ozp0, 65536, 65536, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, 65536, 1, d_top64);
            int p2_best = 0;
            cudaMemcpy(&p2_best, d_top64,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H,  d_ozH + p2_best, sizeof(float), cudaMemcpyDeviceToHost);
            CandidateP8 wc{};
            cudaMemcpy(&wc, d_cands8 + p2_best, sizeof(CandidateP8), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];

            int ja   = (p2_best >> 6) & 7;
            int jpsi = (p2_best >> 3) & 7;
            int jom  = p2_best & 7;
            win_a1 = za1 + (ja - 3.5f) * s2b_a1;
            double dpsi_cyc_fin = (jpsi - 3.5) * s2b_dpsi_cyc;
            double dom_cyc_fin  = ((jom  - 3.5) * s2b_dom_rad) / 6.283185307179586;
            double rec_forb = f_orb_2a + dom_cyc_fin / 134217728.0;
            win_pb   = 1.0 / rec_forb;
            win_tasc = tmid_d - (f_orb_2a * (tmid_d - tasc_2a) - dpsi_cyc_fin) / rec_forb;
        }
        cudaDeviceSynchronize();
        double band_zoom_ms = (torus_wall_sec() - tz0) * 1e3;
        out.zoom_ms += band_zoom_ms;
        ++out.bands_run;

        double cand_f0 = f72_to_double(win_p[1]);
        std::printf("[torus band %5.1f..%5.1f Hz | pairs=%6d] cuFFT=%.2fs (%d FFTs, %.2fsig) | Ozaki_zoom=%.1fms | best H=%.2f (F0=%.9f Hz)\n",
                    f_cursor, f_cursor + band_bw, h_np, band_s1_ms * 1e-3, band_ffts, band_sig, band_zoom_ms, band_H, cand_f0);
        std::fflush(stdout);

        if (band_H > out.best_H) {
            if (f2_mode) {
                gpu_torus_fill_S5_f2_kernel<<<(n_hstat + 127) / 128, 128>>>(d_S8, n_hstat);
            }
            gpu_torus_winner_detail_kernel<<<1, 128>>>(
                win_p[0], win_p[1], win_p[2], win_p[3], win_p[4], win_f2,
                binary_mode ? 1 : 0, win_a1,
                binary_mode ? f72_from_double(1.0 / win_pb) : f72_f(0.0f),
                binary_mode ? f72_from_double(win_tasc)     : f72_f(0.0f),
                f72_from_double(win_dra_hr), f72_from_double(win_ddec_deg),
                d_S8, d_wh, n_hstat, h_norm, d_det);
            HTestDetail det{};
            cudaMemcpy(&det, d_det, sizeof(HTestDetail), cudaMemcpyDeviceToHost);

            out.best_H            = det.h_max;
            out.best_stage1_sigma = band_sig;
            out.best_detail       = det;
            for (int k = 0; k < 5; ++k) out.best_p_f72[k] = win_p[k];
            out.best_f0           = f72_to_double(win_p[1]);
            out.best_f1           = f72_to_double(win_p[2]);
            out.best_f2           = f72_to_double(win_f2);
            out.ra_hr             = data.alpha0_hr  + win_dra_hr;
            out.dec_deg           = data.delta0_deg + win_ddec_deg;
            out.best_a1_lts       = win_a1;
            out.best_pb_sec       = win_pb;
            out.best_tasc_sec     = win_tasc;
        }

        if (out.best_H >= cfg.h_thresh) {
            out.locked_on = true;
            std::printf("\n***************************************************************************\n");
            std::printf("  TORUS PULSAR DISCOVERY LOCK-ON! (H = %.4f >= %.1f, Stage-1 = %.2fsig)\n",
                        out.best_H, cfg.h_thresh, out.best_stage1_sigma);
            std::printf("  F0   = %.13f Hz  (Period = %.12f ms)\n", out.best_f0, 1000.0 / out.best_f0);
            std::printf("  F1   = %.6e Hz/s\n", out.best_f1);
            if (f2_mode) {
                std::printf("  F2   = %+.6e Hz/s^2  [5D Timing-Noise / Braking Lock]\n", out.best_f2);
            }
            if (binary_mode) {
                std::printf("  a1   = %.6f lt-s | Pb = %.6f s | T_asc = %.3f s  [%s7D Spider-Binary Lock]\n",
                            out.best_a1_lts, out.best_pb_sec, out.best_tasc_sec,
                            full_orb_mode ? "360-Deg Blind-Orbit " : "");
            }
            std::printf("  RA   = %.10f hr   | DEC = %.10f deg%s\n",
                        out.ra_hr, out.dec_deg, sky_mode ? "  [6D Honeycomb Blind-Sky Lock]" : "");
            std::printf("***************************************************************************\n");
        }
        f_cursor += band_bw;
    }

    if (cur_plan_lags > 0) cufftDestroy(plan);
    cudaFree(d_buf);
    cudaFree(d_Sall); cudaFree(d_wall); cudaFree(d_S8); cudaFree(d_wh); cudaFree(d_h_norm);
    cudaFree(d_ts); cudaFree(d_s3s); cudaFree(d_s4s); cudaFree(d_ws); cudaFree(d_tmid); cudaFree(d_thalf); cudaFree(d_sin0); cudaFree(d_cos0);
    cudaFree(d_dt0); cudaFree(d_ds3); cudaFree(d_ds4); cudaFree(d_dsin); cudaFree(d_dcos); cudaFree(d_tbar); cudaFree(d_pw); cudaFree(d_np);
    cudaFree(d_bval); cudaFree(d_bf0); cudaFree(d_bf1); cudaFree(d_bx); cudaFree(d_by);
    cudaFree(d_top128); cudaFree(d_top64);
    cudaFree(d_zf0); cudaFree(d_zf1); cudaFree(d_zf2); cudaFree(d_zx); cudaFree(d_zy); cudaFree(d_zdom); cudaFree(d_zsc);
    cudaFree(d_zf0_tmp); cudaFree(d_zf1_tmp); cudaFree(d_zx_tmp); cudaFree(d_zy_tmp);
    cudaFree(d_cands4); cudaFree(d_cands8); cudaFree(d_ozS); cudaFree(d_ozP); cudaFree(d_ozp0); cudaFree(d_ozH); cudaFree(d_det);

    out.wall_s = torus_wall_sec() - t_wall0;
    return true;
}

} // namespace fermilattice
