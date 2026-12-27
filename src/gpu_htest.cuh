#pragma once
// gpu_htest.cuh — Pure-CUDA (FP64_OPS = 0) Monotonicity Filter + df64 p = x*UF +
// 5-Harmonic Weighted H-Statistic Scorer (matching arXiv:2611.26425).

#include "df64.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace fermilattice {

constexpr int kHStatHarmonics = 5;

struct CandidateP {
    df64 p[5];
    int db_idx;
    float norm2;
    int sign_flip; // +1 or -1 applied to x so k is strictly increasing
};

// 1 warp (32 threads) per database vector:
//   - Computes exact int64 k[0..79] = x * U (80-element dot product per j)
//   - Checks strictly increasing or strictly decreasing monotonicity (flipping sign if decreasing)
//   - Computes p[0..4] = sign * x * UF in exact df64 (FP32 Hi-Lo, FP64_OPS = 0)
//   - Filters p[1] >= min_f and compacts physical survivors into d_cands!
__global__ void gpu_prefilter_mono_kernel(
    const int16_t* __restrict__ d_x,       // [M * 80]
    const float*   __restrict__ d_norm2,   // [M]
    const int64_t* __restrict__ d_U,       // [80 * 80] row-major U[i*80 + j]
    const df64*    __restrict__ d_UF,      // [80 * 5]  row-major UF[i*5 + p]
    int M, float min_f, float max_norm2,
    CandidateP* __restrict__ d_cands,
    int* __restrict__ d_n_cands,
    int max_cands)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= M) return;

    float n2 = d_norm2[warp_id];
    if (n2 <= 1e-4f || n2 > max_norm2) return;

    // Load x[0..79] into shared memory per warp (4 warps/block -> 4 * 80 * 2 = 640 B!)
    __shared__ int16_t s_x[8][80];
    const int w_local = threadIdx.x >> 5;
    const int16_t* x_row = d_x + static_cast<size_t>(warp_id) * 80;
    for (int i = lane; i < 80; i += 32) s_x[w_local][i] = x_row[i];
    __syncwarp();

    // Compute k[0..79] across the 32 lanes (each lane handles 2-3 columns j)
    // Check both strictly increasing and strictly decreasing!
    __shared__ int64_t s_k[8][80];
    for (int j = lane; j < 80; j += 32) {
        int64_t acc = 0;
        #pragma unroll 4
        for (int i = 0; i < 80; ++i) {
            int16_t xi = s_x[w_local][i];
            if (xi != 0) acc += static_cast<int64_t>(xi) * d_U[i * 80 + j];
        }
        s_k[w_local][j] = acc;
    }
    __syncwarp();

    // Check monotonicity across j = 0..78
    int inc_ok = 1;
    int dec_ok = 1;
    for (int j = lane; j < 79; j += 32) {
        int64_t a = s_k[w_local][j];
        int64_t b = s_k[w_local][j + 1];
        if (b <= a) inc_ok = 0;
        if (b >= a) dec_ok = 0;
    }
    unsigned mask_inc = __ballot_sync(0xffffffffu, inc_ok);
    unsigned mask_dec = __ballot_sync(0xffffffffu, dec_ok);
    bool is_inc = (mask_inc == 0xffffffffu);
    bool is_dec = (mask_dec == 0xffffffffu);
    if (!is_inc && !is_dec) return;

    int sign = is_inc ? 1 : -1;

    // Lanes 0..4 compute exact df64 p[0..4] = sign * sum_i x[i] * UF[i, lane]
    df64 p_val{0.0f, 0.0f};
    if (lane < 5) {
        for (int i = 0; i < 80; ++i) {
            int16_t xi = s_x[w_local][i];
            if (xi != 0) {
                float xf = static_cast<float>(sign * static_cast<int>(xi));
                p_val = df64_add(p_val, df64_mul_f(d_UF[i * 5 + lane], xf));
            }
        }
    }
    float f0_hi = __shfl_sync(0xffffffffu, p_val.hi, 1);
    if (f0_hi < min_f) return;

    int slot = -1;
    if (lane == 0) {
        slot = atomicAdd(d_n_cands, 1);
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (slot < max_cands) {
        if (lane < 5) d_cands[slot].p[lane] = p_val;
        if (lane == 0) {
            d_cands[slot].db_idx    = warp_id;
            d_cands[slot].norm2     = n2;
            d_cands[slot].sign_flip = sign;
        }
    }
}

// 1 thread block (128 threads = 4 warps) per surviving physical candidate!
// Computes exact 5-harmonic weighted H-statistic across all n_hstat (1000) photons
// using exact df64 phases + __sincosf + warp/block reduction (FP64_OPS = 0!).
__global__ void gpu_eval_htest_kernel(
    const CandidateP* __restrict__ d_cands,
    int n_cands,
    const df64*  __restrict__ d_S_hstat, // [5 * n_hstat] row-major
    const float* __restrict__ d_w_hstat, // [n_hstat]
    int n_hstat,
    float h_norm,                        // 2.0f / sum(w^2)
    float* __restrict__ d_H_out)         // [n_cands]
{
    const int cid = blockIdx.x;
    if (cid >= n_cands) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    df64 p0 = d_cands[cid].p[0];
    df64 p1 = d_cands[cid].p[1];
    df64 p2 = d_cands[cid].p[2];
    df64 p3 = d_cands[cid].p[3];
    df64 p4 = d_cands[cid].p[4];

    // Accumulate real/imag for harmonics m = 1..5 via complex multiplication recurrence!
    float re[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float im[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    constexpr float kTwoPi = 6.2831853071795864769f;

    for (int j = tid; j < n_hstat; j += blockDim.x) {
        // phase = p . S_h[:, j] in exact df64
        df64 ph = df64_mul(p0, d_S_hstat[0 * n_hstat + j]);
        ph = df64_add(ph, df64_mul(p1, d_S_hstat[1 * n_hstat + j]));
        ph = df64_add(ph, df64_mul(p2, d_S_hstat[2 * n_hstat + j]));
        ph = df64_add(ph, df64_mul(p3, d_S_hstat[3 * n_hstat + j]));
        ph = df64_add(ph, df64_mul(p4, d_S_hstat[4 * n_hstat + j]));

        float frac = df64_phase_centered(ph); // [-0.5, 0.5)
        float ang  = kTwoPi * frac;
        float s1, c1;
        __sincosf(ang, &s1, &c1);

        float w = d_w_hstat[j];
        float cr = c1, ci = s1;
        re[0] = fmaf(w, cr, re[0]);
        im[0] = fmaf(w, ci, im[0]);

        #pragma unroll
        for (int m = 1; m < kHStatHarmonics; ++m) {
            float nr = fmaf(cr, c1, -ci * s1);
            float ni = fmaf(cr, s1,  ci * c1);
            cr = nr; ci = ni;
            re[m] = fmaf(w, cr, re[m]);
            im[m] = fmaf(w, ci, im[m]);
        }
    }

    // Warp reduction
    #pragma unroll
    for (int m = 0; m < kHStatHarmonics; ++m) {
        for (int off = 16; off > 0; off >>= 1) {
            re[m] += __shfl_down_sync(0xffffffffu, re[m], off);
            im[m] += __shfl_down_sync(0xffffffffu, im[m], off);
        }
    }

    __shared__ float s_re[4][kHStatHarmonics];
    __shared__ float s_im[4][kHStatHarmonics];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kHStatHarmonics; ++m) {
            s_re[wid][m] = re[m];
            s_im[wid][m] = im[m];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float z2_cum = 0.0f;
        float h_max = -1e30f;
        #pragma unroll
        for (int m = 0; m < kHStatHarmonics; ++m) {
            float tr = s_re[0][m] + s_re[1][m] + s_re[2][m] + s_re[3][m];
            float ti = s_im[0][m] + s_im[1][m] + s_im[2][m] + s_im[3][m];
            float z2 = fmaf(tr, tr, ti * ti) * h_norm;
            z2_cum += z2;
            float hm = z2_cum - 4.0f * static_cast<float>(m);
            if (hm > h_max) h_max = hm;
        }
        d_H_out[cid] = h_max;
    }
}

} // namespace fermilattice
