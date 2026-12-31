// gpu_torus.cu — 100% Pure-CUDA (FP64_OPS = 0 in all device kernels, Zero CPU Worker Threads!)
// Zero-Lattice Unit-Circle Torus (S^1) Heterodyne C2R cuFFT + 18-Block f72 Semi-Coherent Zoom +
// 84-Bit Ozaki INT8-IMMA Tensor-Core Coherent Pulsar Hunter (4D, 5D +F2 Timing-Noise, 7D Spider-Binary).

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

// GPU bitonic sort of all n_ph (<= 2048) photons by sky-shifted arrival time, centering at t_mid!
__global__ void gpu_torus_sort_photons_kernel(
    const f72* __restrict__ d_S_all, const float* __restrict__ d_w_all, int n_ph,
    f72 dra, f72 ddec,
    f72* __restrict__ d_t_sorted, float* __restrict__ d_w_sorted,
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
                    f72_add(f72_mul(dra, d_S_all[3 * n_ph + i]), f72_mul(ddec, d_S_all[4 * n_ph + i])));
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
        f72 t0 = f72_add(d_S_all[1 * n_ph + i0], f72_add(f72_mul(dra, d_S_all[3 * n_ph + i0]), f72_mul(ddec, d_S_all[4 * n_ph + i0])));
        f72 t1 = f72_add(d_S_all[1 * n_ph + i1], f72_add(f72_mul(dra, d_S_all[3 * n_ph + i1]), f72_mul(ddec, d_S_all[4 * n_ph + i1])));
        *d_t_mid_out  = f72_mul_f(f72_add(t0, t1), 0.5f);
        f72 span = f72_sub(t1, t0);
        *d_t_half_out = 0.5f * (span.hi + span.mid);
    }
    __syncthreads();
    f72 t_mid = *d_t_mid_out;
    for (int i = tid; i < n_ph; i += blockDim.x) {
        int src = s_idx[i];
        f72 t = f72_add(d_S_all[1 * n_ph + src],
                f72_add(f72_mul(dra, d_S_all[3 * n_ph + src]), f72_mul(ddec, d_S_all[4 * n_ph + src])));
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

__global__ void gpu_torus_build_pairs_kernel(
    const f72* __restrict__ d_t_c, const float* __restrict__ d_w,
    const float* __restrict__ d_sin_orb, int n_ph,
    float w_lag_max, float min_pw, int max_pairs,
    f72* __restrict__ d_dt0, float* __restrict__ d_dsin,
    float* __restrict__ d_tbar, float* __restrict__ d_pw, int* __restrict__ d_n_pairs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ph) return;
    f72 ti = d_t_c[i];
    float wi = d_w[i];
    float si = d_sin_orb ? d_sin_orb[i] : 0.0f;
    for (int j = i + 1; j < n_ph; ++j) {
        f72 dt = f72_sub(d_t_c[j], ti);
        float dtf = dt.hi + dt.mid;
        if (dtf > w_lag_max) break;
        float pw = wi * d_w[j];
        if (pw >= min_pw) {
            int idx = atomicAdd(d_n_pairs, 1);
            if (idx < max_pairs) {
                d_dt0[idx]  = dt;
                d_dsin[idx] = d_sin_orb ? (d_sin_orb[j] - si) : 0.0f;
                d_tbar[idx] = 0.5f * ((ti.hi + ti.mid) + (d_t_c[j].hi + d_t_c[j].mid));
                d_pw[idx]   = pw;
            }
        }
    }
}

__global__ void gpu_torus_scatter_c2r_kernel(
    const f72* __restrict__ d_dt0, const float* __restrict__ d_dsin,
    const float* __restrict__ d_tbar, const float* __restrict__ d_pw,
    const int* __restrict__ d_n_pairs, int max_pairs,
    float f_lo, float f1_trial, float a1_trial, float inv_dt_bin, int n_lags_plus1,
    cufftComplex* __restrict__ d_lag_grid)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int np = min(*d_n_pairs, max_pairs);
    if (i >= np) return;
    f72 dt = d_dt0[i];
    if (a1_trial != 0.0f) dt = f72_sub(dt, f72_f(a1_trial * d_dsin[i]));

    f72 fbin = f72_mul_f(dt, inv_dt_bin);
    int b0 = static_cast<int>(floorf(fbin.hi));
    f72 rem_bin = f72_sub(fbin, f72{static_cast<float>(b0), 0.0f, 0.0f});
    int b_adj = static_cast<int>(floorf(rem_bin.hi + rem_bin.mid));
    b0 += b_adj;
    float frac = (rem_bin.hi - static_cast<float>(b_adj)) + rem_bin.mid;
    if (b0 <= 0 || b0 + 1 >= n_lags_plus1) return;

    f72 ph1 = f72_mul_f(dt, f_lo);
    float ph2 = (f1_trial * d_tbar[i]) * (dt.hi + dt.mid);
    df64 acc{frac01_f32(ph1.hi), 0.0f};
    acc_add_frac(acc, ph1.mid);
    acc_add_frac(acc, ph1.lo);
    acc_add_frac(acc, ph2);
    float s, c;
    sincos_2pi_f32(df64_phase_centered(acc), s, c);
    float w = d_pw[i];
    float rx = w * c, ry = w * s;
    atomicAdd(&d_lag_grid[b0].x,     (1.0f - frac) * rx);
    atomicAdd(&d_lag_grid[b0].y,     (1.0f - frac) * ry);
    atomicAdd(&d_lag_grid[b0 + 1].x, frac * rx);
    atomicAdd(&d_lag_grid[b0 + 1].y, frac * ry);
}

__global__ void gpu_torus_whiten_and_peak_kernel(
    const float* __restrict__ d_spec, int n_search_bins, float f_lo, float df_bin,
    float f1_trial, float a1_trial,
    float* __restrict__ d_best_val, float* __restrict__ d_best_f0_off,
    float* __restrict__ d_best_f1, float* __restrict__ d_best_a1)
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
        if (d_best_a1) d_best_a1[chunk] = a1_trial;
    }
}

__global__ void gpu_torus_select_topk_kernel(const float* __restrict__ d_val, int n_items, int K, int* __restrict__ d_topk) {
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    __shared__ int   s_picked[32];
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

// 4D 18-block semi-coherent zoom (262,144 threads: 32 chunks * {1x, 0.5x} * 64 jf * 64 jd)
__global__ void gpu_torus_4d_18blk_kernel(
    const int* __restrict__ d_top32,
    const float* __restrict__ d_c_f0_off, const float* __restrict__ d_c_f1,
    f72 f_band_f72, float step2a_f0, float step2a_f1,
    const f72* __restrict__ d_t_c, const float* __restrict__ d_w_ph, int n_ph,
    f72* __restrict__ d_out_f0, float* __restrict__ d_out_f1, float* __restrict__ d_score_out)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int si  = cid >> 12;
    int jf  = (cid >> 6) & 63;
    int jd  = cid & 63;
    if (si >= 64) return;

    int cidx = d_top32[si >> 1];
    f72 base_f0 = f72_add(f_band_f72, f72_f(d_c_f0_off[cidx]));
    float base_f1 = d_c_f1[cidx];
    if (si & 1) {
        base_f0 = f72_mul_f(base_f0, 0.5f);
        base_f1 *= 0.5f;
    }
    f72 f0 = f72_add(base_f0, f72_f((static_cast<float>(jf) - 31.5f) * step2a_f0));
    float f1 = base_f1 + (static_cast<float>(jd) - 31.5f) * step2a_f1;
    d_out_f0[cid] = f0;
    d_out_f1[cid] = f1;

    float total_power = 0.0f;
    for (int b = 0; b < 18; ++b) {
        int i0 = (b * n_ph) / 18, i1 = ((b + 1) * n_ph) / 18;
        if (i1 <= i0) continue;
        f72 t_ref = d_t_c[(i0 + i1) >> 1];
        f72 f_loc = f72_add(f0, f72_mul_f(t_ref, f1));
        float re1 = 0, im1 = 0, re2 = 0, im2 = 0, re3 = 0, im3 = 0;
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
        }
        total_power += (re1 * re1 + im1 * im1) + (re2 * re2 + im2 * im2) + (re3 * re3 + im3 * im3);
    }
    d_score_out[cid] = total_power;
}

__global__ void gpu_torus_build_4d_ozaki_cands_kernel(
    const int* __restrict__ d_top16,
    const f72* __restrict__ d_z_f0, const float* __restrict__ d_z_f1,
    const f72* __restrict__ d_t_mid, f72 dra, f72 ddec,
    float min_f, float max_f, float step2b_f0, float step2b_f1,
    CandidateP* __restrict__ d_cands)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    int seed_h = cid >> 11; // 0..31 (16 seeds * {1x, 0.5x})
    int jf     = (cid >> 5) & 63;
    int jd     = cid & 31;
    if (seed_h >= 32) return;

    int zidx = d_top16[seed_h >> 1];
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

// 7D Spider-Binary orbital design columns & zoom kernels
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

// Pure-GPU exact f72 HTestDetail scorer for 4D, 5D (+F2), and 7D nonlinear binary winners (FP64_OPS = 0!)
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

    const bool binary_mode = (cfg.binary_pb_sec > 0.0);
    const bool f2_mode     = (!binary_mode && cfg.f2_max > 0.0f);

    double use_ra  = cfg.has_sky_override ? cfg.target_ra_hr   : data.alpha0_hr;
    double use_dec = cfg.has_sky_override ? cfg.target_dec_deg : data.delta0_deg;
    out.ra_hr   = use_ra;
    out.dec_deg = use_dec;
    double dra_hr   = use_ra  - data.alpha0_hr;
    double ddec_deg = use_dec - data.delta0_deg;
    f72 dra72  = f72_from_double(dra_hr);
    f72 ddec72 = f72_from_double(ddec_deg);

    // Choose C2R cuFFT size: 2^26 lags (512 MB) for binary_mode (fast multi-a1 demod), 2^27 lags (1.07 GB) for 4D/5D!
    const int N_LAGS   = binary_mode ? (1 << 26) : (1 << 27);
    const int N_FFT    = N_LAGS << 1;
    const int MAX_CHUNKS = N_LAGS / 4096;
    const int MAX_PAIRS  = 262144;
    const int N_Z2A      = (f2_mode || binary_mode) ? 524288 : 262144;
    const int N_Z2B      = 65536;

    cufftComplex* d_buf = nullptr;
    if (cudaMalloc(&d_buf, static_cast<size_t>(N_LAGS + 2) * sizeof(cufftComplex)) != cudaSuccess) return false;
    float* d_spec = reinterpret_cast<float*>(d_buf);
    cufftHandle plan;
    if (cufftPlan1d(&plan, N_FFT, CUFFT_C2R, 1) != CUFFT_SUCCESS) {
        cudaFree(d_buf);
        return false;
    }

    const int n_ph    = std::min(2048, data.n_total);
    const int n_hstat = data.n_hstat;
    const int n_ph_pad = ((n_hstat + 15) / 16) * 16;

    f72 *d_Sall = nullptr, *d_S8 = nullptr, *d_ts = nullptr, *d_tmid = nullptr, *d_dt0 = nullptr, *d_zf0 = nullptr;
    float *d_wall = nullptr, *d_wh = nullptr, *d_ws = nullptr, *d_thalf = nullptr, *d_h_norm = nullptr;
    float *d_sin0 = nullptr, *d_cos0 = nullptr, *d_dsin = nullptr, *d_tbar = nullptr, *d_pw = nullptr;
    float *d_bval = nullptr, *d_bf0 = nullptr, *d_bf1 = nullptr, *d_ba1 = nullptr;
    float *d_zf1 = nullptr, *d_zf2 = nullptr, *d_za1 = nullptr, *d_zdpsi = nullptr, *d_zdom = nullptr, *d_zsc = nullptr, *d_ozH = nullptr;
    int *d_np = nullptr, *d_top32 = nullptr, *d_top16 = nullptr;
    CandidateP*  d_cands4 = nullptr;
    CandidateP8* d_cands8 = nullptr;
    signed char *d_ozS = nullptr, *d_ozP = nullptr;
    uint32_t*    d_ozp0 = nullptr;
    HTestDetail* d_det = nullptr;

    cudaMalloc(&d_Sall,  5 * 2048 * sizeof(f72));
    cudaMalloc(&d_wall,  2048 * sizeof(float));
    cudaMalloc(&d_S8,    8 * static_cast<size_t>(n_hstat) * sizeof(f72));
    cudaMalloc(&d_wh,    n_hstat * sizeof(float));
    cudaMalloc(&d_h_norm,sizeof(float));
    cudaMalloc(&d_ts,    2048 * sizeof(f72));
    cudaMalloc(&d_ws,    2048 * sizeof(float));
    cudaMalloc(&d_tmid,  sizeof(f72));
    cudaMalloc(&d_thalf, sizeof(float));
    cudaMalloc(&d_sin0,  2048 * sizeof(float));
    cudaMalloc(&d_cos0,  2048 * sizeof(float));
    cudaMalloc(&d_dt0,   MAX_PAIRS * sizeof(f72));
    cudaMalloc(&d_dsin,  MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_tbar,  MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_pw,    MAX_PAIRS * sizeof(float));
    cudaMalloc(&d_np,    sizeof(int));
    cudaMalloc(&d_bval,  MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_bf0,   MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_bf1,   MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_ba1,   MAX_CHUNKS * sizeof(float));
    cudaMalloc(&d_top32, 32 * sizeof(int));
    cudaMalloc(&d_top16, 16 * sizeof(int));
    cudaMalloc(&d_zf0,   (N_Z2A + N_Z2B) * sizeof(f72));
    cudaMalloc(&d_zf1,   (N_Z2A + N_Z2B) * sizeof(float));
    cudaMalloc(&d_zf2,   (N_Z2A + N_Z2B) * sizeof(float));
    cudaMalloc(&d_za1,   N_Z2A * sizeof(float));
    cudaMalloc(&d_zdpsi, N_Z2A * sizeof(float));
    cudaMalloc(&d_zdom,  N_Z2A * sizeof(float));
    cudaMalloc(&d_zsc,   N_Z2A * sizeof(float));
    cudaMalloc(&d_cands4,N_Z2B * sizeof(CandidateP));
    cudaMalloc(&d_cands8,N_Z2B * sizeof(CandidateP8));
    cudaMalloc(&d_ozS,   5ULL * n_ph_pad * 48);
    cudaMalloc(&d_ozP,   5ULL * N_Z2B * 48);
    cudaMalloc(&d_ozp0,  N_Z2B * sizeof(uint32_t));
    cudaMalloc(&d_ozH,   N_Z2B * sizeof(float));
    cudaMalloc(&d_det,   sizeof(HTestDetail));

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

    f72 opt_forb72 = binary_mode ? f72_from_double(1.0 / cfg.binary_pb_sec) : f72_f(0.0f);
    f72 opt_tasc72 = binary_mode ? f72_from_double(cfg.binary_tasc_sec)     : f72_f(0.0f);
    gpu_torus_sort_photons_kernel<<<1, 256>>>(
        d_Sall, d_wall, n_ph, dra72, ddec72, d_ts, d_ws, d_tmid, d_thalf,
        binary_mode ? 1 : 0, opt_forb72, opt_tasc72, d_sin0, d_cos0);
    cudaDeviceSynchronize();

    f72 h_tmid{};
    cudaMemcpy(&h_tmid, d_tmid, sizeof(f72), cudaMemcpyDeviceToHost);
    double tmid_d = f72_to_double(h_tmid);

    float cur_w_lag = -1.0f;
    int   h_np      = 0;

    float f_cursor = std::max(0.0f, cfg.f_min_hz);
    float f_end    = std::max(f_cursor + 0.1f, cfg.f_max_hz);

    while (f_cursor < f_end - 1e-4f && !out.locked_on) {
        bool fast_msp_band = (!binary_mode && !f2_mode && f_cursor >= 160.0f);
        float band_bw = binary_mode ? 4.0f : (fast_msp_band ? 4.0f : 16.0f);
        float W_USE   = fast_msp_band ? 16777216.0f : 4194304.0f;
        float INV_DT  = static_cast<float>(N_LAGS) / W_USE;
        float DF_BIN  = 1.0f / (2.0f * W_USE);
        int   n_search_bins   = binary_mode ? (N_LAGS >> 1) : N_LAGS;
        int   n_search_chunks = n_search_bins / 4096;

        if (W_USE != cur_w_lag) {
            cudaMemsetAsync(d_np, 0, sizeof(int));
            gpu_torus_build_pairs_kernel<<<(n_ph + 255) / 256, 256>>>(
                d_ts, d_ws, binary_mode ? d_sin0 : nullptr, n_ph,
                W_USE, 0.01f, MAX_PAIRS, d_dt0, d_dsin, d_tbar, d_pw, d_np);
            cudaMemcpy(&h_np, d_np, sizeof(int), cudaMemcpyDeviceToHost);
            h_np = std::min(h_np, MAX_PAIRS);
            cur_w_lag = W_USE;
        }

        double ts0 = torus_wall_sec();
        gpu_torus_init_val_kernel<<<(n_search_chunks + 255) / 256, 256>>>(d_bval, n_search_chunks, -1e30f);

        float f1_lo   = (!cfg.user_set_f1 && (fast_msp_band || binary_mode)) ? -2.5e-14f : cfg.f1_min;
        float f1_hi   = cfg.f1_max;
        float f1_step = binary_mode ? 1.8e-15f : (fast_msp_band ? 2.0e-16f : 6.0e-16f);
        int   n_f1    = std::max(1, static_cast<int>(std::ceil((f1_hi - f1_lo) / f1_step)) + 1);
        int   n_a1    = binary_mode ? std::max(1, static_cast<int>(std::ceil((cfg.binary_a1_max - cfg.binary_a1_min) / cfg.binary_a1_step)) + 1) : 1;

        for (int ia = 0; ia < n_a1; ++ia) {
            float a1_tr = binary_mode ? (cfg.binary_a1_min + ia * cfg.binary_a1_step) : 0.0f;
            for (int id = 0; id < n_f1; ++id) {
                float f1_tr = f1_lo + id * f1_step;
                cudaMemsetAsync(d_buf, 0, static_cast<size_t>(N_LAGS + 1) * sizeof(cufftComplex));
                gpu_torus_scatter_c2r_kernel<<<(h_np + 255) / 256, 256>>>(
                    d_dt0, d_dsin, d_tbar, d_pw, d_np, MAX_PAIRS, f_cursor, f1_tr, a1_tr, INV_DT, N_LAGS + 1, d_buf);
                cufftExecC2R(plan, d_buf, d_spec);
                gpu_torus_whiten_and_peak_kernel<<<n_search_chunks, 256>>>(
                    d_spec, n_search_bins, f_cursor, DF_BIN, f1_tr, a1_tr, d_bval, d_bf0, d_bf1, binary_mode ? d_ba1 : nullptr);
                ++out.total_ffts;
            }
        }
        cudaDeviceSynchronize();
        double band_s1_ms = (torus_wall_sec() - ts0) * 1e3;
        out.stage1_ms += band_s1_ms;

        double tz0 = torus_wall_sec();
        float  band_H = 0.0f, band_sig = 0.0f;
        f72    win_p[5] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
        f72    win_f2   = {0,0,0};
        float  win_a1   = 0.0f;
        double win_pb   = 0.0, win_tasc = 0.0;

        if (!f2_mode && !binary_mode) {
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, 32, d_top32);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top32,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float s2a_f0 = (3.0f / W_USE) / 64.0f;
            float s2a_f1 = (1.6f * f1_step) / 64.0f;
            gpu_torus_4d_18blk_kernel<<<N_Z2A / 256, 256>>>(
                d_top32, d_bf0, d_bf1, f72_f(f_cursor), s2a_f0, s2a_f1,
                d_ts, d_ws, n_ph, d_zf0, d_zf1, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A, 16, d_top16);
            float s2b_f0 = (2.5f * s2a_f0) / 64.0f;
            float s2b_f1 = (2.2f * s2a_f1) / 32.0f;
            gpu_torus_build_4d_ozaki_cands_kernel<<<N_Z2B / 256, 256>>>(
                d_top16, d_zf0, d_zf1, d_tmid, dra72, ddec72,
                std::max(0.000176f, cfg.f_min_hz > 0.0f ? cfg.f_min_hz * 0.45f : 0.000176f), cfg.f_max_hz * 1.05f,
                s2b_f0, s2b_f1, d_cands4);

            gpu_ozaki32_slice_cands_kernel<<<N_Z2B / 256, 256>>>(d_cands4, N_Z2B, N_Z2B, oz_map32, d_ozP, d_ozp0);
            gpu_ozaki32_htest_imma_kernel<<<N_Z2B / 16, 128>>>(
                d_ozP, d_ozp0, N_Z2B, N_Z2B, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, N_Z2B, 1, d_top16);
            int bi = 0;
            cudaMemcpy(&bi,     d_top16,    sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H, d_ozH + bi, sizeof(float), cudaMemcpyDeviceToHost);
            CandidateP wc{};
            cudaMemcpy(&wc, d_cands4 + bi, sizeof(CandidateP), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];
        } else if (f2_mode) {
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, 8, d_top16);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top16,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float s2a_f0 = (3.0f / W_USE) / 32.0f;
            float s2a_f1 = (1.6f * f1_step) / 32.0f;
            float s2a_f2 = (2.0f * cfg.f2_max) / 31.0f;
            gpu_torus_5d_18blk_kernel<<<N_Z2A / 256, 256>>>(
                d_top16, d_bf0, d_bf1, f72_f(f_cursor), d_thalf,
                s2a_f0, s2a_f1, -cfg.f2_max, s2a_f2,
                d_ts, d_ws, n_ph, d_zf0, d_zf1, d_zf2, d_zsc);

            // Pass 1: 2 top seeds * 64 jf * 16 jd * 32 jf2 = 65,536 (8.4e-10 Hz coherent step across +-2.7e-8 Hz!)
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A, 2, d_top16);
            float p1_f0 = (2.4f * s2a_f0) / 64.0f;
            float p1_f1 = (2.6f * s2a_f1) / 16.0f;
            float p1_f2 = std::max(5.8e-26f, (3.2f * s2a_f2) / 32.0f);
            gpu_torus_build_5d_ozaki_cands_kernel<<<N_Z2B / 256, 256>>>(
                d_top16, 2, 64, 16, 32, d_zf0, d_zf1, d_zf2, d_tmid, d_thalf, dra72, ddec72,
                p1_f0, p1_f1, p1_f2, d_zf0 + N_Z2A, d_zf1 + N_Z2A, d_zf2 + N_Z2A, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<N_Z2B / 256, 256>>>(d_cands8, N_Z2B, N_Z2B, 0, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<N_Z2B / 16, 128>>>(
                d_ozP, d_ozp0, N_Z2B, N_Z2B, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, N_Z2B, 1, d_top16);
            gpu_torus_build_5d_ozaki_cands_kernel<<<N_Z2B / 256, 256>>>(
                d_top16, 1, 64, 32, 32, d_zf0 + N_Z2A, d_zf1 + N_Z2A, d_zf2 + N_Z2A, d_tmid, d_thalf, dra72, ddec72,
                (3.0f * p1_f0) / 64.0f, (3.0f * p1_f1) / 32.0f, (3.0f * p1_f2) / 32.0f,
                nullptr, nullptr, nullptr, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<N_Z2B / 256, 256>>>(d_cands8, N_Z2B, N_Z2B, 0, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<N_Z2B / 16, 128>>>(
                d_ozP, d_ozp0, N_Z2B, N_Z2B, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, N_Z2B, 1, d_top16);
            int bi = 0;
            cudaMemcpy(&bi,     d_top16,    sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_H, d_ozH + bi, sizeof(float), cudaMemcpyDeviceToHost);
            CandidateP8 wc{};
            cudaMemcpy(&wc, d_cands8 + bi, sizeof(CandidateP8), cudaMemcpyDeviceToHost);
            for (int k = 0; k < 5; ++k) win_p[k] = wc.p[k];
            win_f2 = wc.p[5];
        } else {
            gpu_torus_select_topk_kernel<<<1, 256>>>(d_bval, n_search_chunks, 8, d_top16);
            int top0_c = 0;
            cudaMemcpy(&top0_c,   d_top16,         sizeof(int),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&band_sig, d_bval + top0_c, sizeof(float), cudaMemcpyDeviceToHost);

            float step_f0   = (3.0f / W_USE) / 16.0f;
            float step_a1   = (1.4f * cfg.binary_a1_step) / 8.0f;
            float step_dpsi = 0.0040f / 32.0f;
            float step_dom  = 0.0030f / 16.0f;
            gpu_torus_7d_18blk_kernel<<<N_Z2A / 256, 256>>>(
                d_top16, d_bf0, d_bf1, d_ba1, f72_f(f_cursor),
                step_f0, step_a1, step_dpsi, step_dom,
                d_ts, d_ws, d_sin0, d_cos0, n_ph,
                d_zf0, d_zf1, d_za1, d_zdpsi, d_zdom, d_zsc);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_zsc, N_Z2A, 1, d_top16);
            int zbest = 0;
            cudaMemcpy(&zbest, d_top16, sizeof(int), cudaMemcpyDeviceToHost);
            f72   zf0_mid{};
            float zf1 = 0, za1 = 0, zdpsi = 0, zdom = 0;
            cudaMemcpy(&zf0_mid, d_zf0   + zbest, sizeof(f72),   cudaMemcpyDeviceToHost);
            cudaMemcpy(&zf1,     d_zf1   + zbest, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&za1,     d_za1   + zbest, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zdpsi,   d_zdpsi + zbest, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&zdom,    d_zdom  + zbest, sizeof(float), cudaMemcpyDeviceToHost);

            double f_orb_2a = (1.0 / cfg.binary_pb_sec) + static_cast<double>(zdom) / 134217728.0;
            double psi_mid  = (1.0 / cfg.binary_pb_sec) * (tmid_d - cfg.binary_tasc_sec) - static_cast<double>(zdpsi);
            double tasc_2a  = tmid_d - psi_mid / f_orb_2a;

            gpu_torus_fill_7d_orb_S_kernel<<<(n_hstat + 127) / 128, 128>>>(
                d_S8, n_hstat, dra72, ddec72, f72_from_double(f_orb_2a), f72_from_double(tasc_2a), d_tmid);
            gpu_ozaki48_slice_photons_kernel<<<(n_ph_pad + 127) / 128, 128>>>(d_S8, n_hstat, n_ph_pad, 1, oz_map48, d_ozS);

            float p1_f0 = (2.4f * step_f0) / 64.0f;
            float p1_f1 = (2.4f * f1_step) / 1024.0f;
            gpu_torus_build_7d_ozaki_pass1_kernel<<<N_Z2B / 256, 256>>>(
                zf0_mid, zf1, za1, d_tmid, dra72, ddec72, p1_f0, p1_f1, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<N_Z2B / 256, 256>>>(d_cands8, N_Z2B, N_Z2B, 1, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<N_Z2B / 16, 128>>>(
                d_ozP, d_ozp0, N_Z2B, N_Z2B, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, N_Z2B, 1, d_top16);
            int p1_best = 0;
            cudaMemcpy(&p1_best, d_top16, sizeof(int), cudaMemcpyDeviceToHost);
            CandidateP8 p1_win{};
            cudaMemcpy(&p1_win, d_cands8 + p1_best, sizeof(CandidateP8), cudaMemcpyDeviceToHost);

            float s2b_f0       = (3.0f * p1_f0) / 16.0f;
            float s2b_f1       = (3.0f * p1_f1) / 8.0f;
            float s2b_a1       = (2.4f * step_a1) / 8.0f;
            float s2b_dpsi_cyc = (2.4f * step_dpsi) / 8.0f;
            float s2b_dom_rad  = 6.2831853f * (2.4f * step_dom) / 8.0f;
            gpu_torus_build_7d_ozaki_pass2_kernel<<<N_Z2B / 256, 256>>>(
                p1_win.p[1], p1_win.p[2], za1, dra72, ddec72,
                s2b_f0, s2b_f1, s2b_a1, s2b_dpsi_cyc, s2b_dom_rad, d_cands8);
            gpu_ozaki48_slice_cands_kernel<<<N_Z2B / 256, 256>>>(d_cands8, N_Z2B, N_Z2B, 1, oz_map48, d_ozP, d_ozp0);
            gpu_ozaki48_htest_imma_kernel<<<N_Z2B / 16, 128>>>(
                d_ozP, d_ozp0, N_Z2B, N_Z2B, d_ozS, d_wh, n_hstat, n_ph_pad, d_h_norm, d_ozH);

            gpu_torus_select_topk_kernel<<<1, 256>>>(d_ozH, N_Z2B, 1, d_top16);
            int p2_best = 0;
            cudaMemcpy(&p2_best, d_top16,         sizeof(int),   cudaMemcpyDeviceToHost);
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
                    f_cursor, f_cursor + band_bw, h_np, band_s1_ms * 1e-3, n_a1 * n_f1, band_sig, band_zoom_ms, band_H, cand_f0);
        std::fflush(stdout);

        if (band_H > out.best_H) {
            // Compute exact f72 HTestDetail (including exact nonlinear orbital refold when binary_mode!)
            if (f2_mode) {
                gpu_torus_fill_S5_f2_kernel<<<(n_hstat + 127) / 128, 128>>>(d_S8, n_hstat);
            }
            gpu_torus_winner_detail_kernel<<<1, 128>>>(
                win_p[0], win_p[1], win_p[2], win_p[3], win_p[4], win_f2,
                binary_mode ? 1 : 0, win_a1,
                binary_mode ? f72_from_double(1.0 / win_pb) : f72_f(0.0f),
                binary_mode ? f72_from_double(win_tasc)     : f72_f(0.0f),
                dra72, ddec72, d_S8, d_wh, n_hstat, h_norm, d_det);
            HTestDetail det{};
            cudaMemcpy(&det, d_det, sizeof(HTestDetail), cudaMemcpyDeviceToHost);

            out.best_H            = det.h_max;
            out.best_stage1_sigma = band_sig;
            out.best_detail       = det;
            for (int k = 0; k < 5; ++k) out.best_p_f72[k] = win_p[k];
            out.best_f0           = f72_to_double(win_p[1]);
            out.best_f1           = f72_to_double(win_p[2]);
            out.best_f2           = f72_to_double(win_f2);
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
                std::printf("  a1   = %.6f lt-s | Pb = %.6f s | T_asc = %.3f s  [7D Spider-Binary Lock]\n",
                            out.best_a1_lts, out.best_pb_sec, out.best_tasc_sec);
            }
            std::printf("  RA   = %.10f hr   | DEC = %.10f deg\n", out.ra_hr, out.dec_deg);
            std::printf("***************************************************************************\n");
        }
        f_cursor += band_bw;
    }

    cufftDestroy(plan);
    cudaFree(d_buf);
    cudaFree(d_Sall); cudaFree(d_wall); cudaFree(d_S8); cudaFree(d_wh); cudaFree(d_h_norm);
    cudaFree(d_ts); cudaFree(d_ws); cudaFree(d_tmid); cudaFree(d_thalf); cudaFree(d_sin0); cudaFree(d_cos0);
    cudaFree(d_dt0); cudaFree(d_dsin); cudaFree(d_tbar); cudaFree(d_pw); cudaFree(d_np);
    cudaFree(d_bval); cudaFree(d_bf0); cudaFree(d_bf1); cudaFree(d_ba1);
    cudaFree(d_top32); cudaFree(d_top16);
    cudaFree(d_zf0); cudaFree(d_zf1); cudaFree(d_zf2); cudaFree(d_za1); cudaFree(d_zdpsi); cudaFree(d_zdom); cudaFree(d_zsc);
    cudaFree(d_cands4); cudaFree(d_cands8); cudaFree(d_ozS); cudaFree(d_ozP); cudaFree(d_ozp0); cudaFree(d_ozH); cudaFree(d_det);

    out.wall_s = torus_wall_sec() - t_wall0;
    return true;
}

} // namespace fermilattice
