#pragma once
// gpu_htest.cuh — Pure-CUDA (FP64_OPS = 0) Monotonicity Filter + 72-bit Pure-FP32 (f72)
// p = x*UF + Per-Term Modulo-1 Phase 5-Harmonic Weighted H-Statistic Scorer (arXiv:2611.26425).

#include "df64.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace fermilattice {

constexpr int kHStatHarmonics = 5;

struct CandidateP {
    f72 p[5];
    int db_idx;
    float norm2;
    int sign_flip; // +1 or -1 applied to x so k is strictly increasing
};

struct HTestDetail {
    float h_max;
    int   best_m; // 1-indexed winning harmonic (1..5)
    float h_branches[kHStatHarmonics];
    float re[kHStatHarmonics];
    float im[kHStatHarmonics];
};

// 1 warp (32 threads) per database vector:
//   - Computes exact int64 k[0..79] = x * U (80-element dot product per j)
//   - Checks strictly increasing or strictly decreasing monotonicity (flipping sign if decreasing)
//   - Computes p[0..4] = sign * x * UF in exact 72-bit pure-FP32 (f72, FP64_OPS = 0)
//   - Filters p[1] >= min_f and compacts physical survivors into d_cands!
__global__ void gpu_prefilter_mono_kernel(
    const int16_t* __restrict__ d_x,       // [M * 80]
    const float*   __restrict__ d_norm2,   // [M]
    const int64_t* __restrict__ d_U,       // [80 * 80] row-major U[i*80 + j]
    const f72*     __restrict__ d_UF,      // [80 * 5]  row-major UF[i*5 + p]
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

    __shared__ int16_t s_x[8][80];
    const int w_local = threadIdx.x >> 5;
    const int16_t* x_row = d_x + static_cast<size_t>(warp_id) * 80;
    for (int i = lane; i < 80; i += 32) s_x[w_local][i] = x_row[i];
    __syncwarp();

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

    // Lanes 0..4 compute exact 72-bit pure-FP32 p[0..4] = sign * sum_i x[i] * UF[i, lane]
    f72 p_val{0.0f, 0.0f, 0.0f};
    if (lane < 5) {
        for (int i = 0; i < 80; ++i) {
            int16_t xi = s_x[w_local][i];
            if (xi != 0) {
                float xf = static_cast<float>(sign * static_cast<int>(xi));
                p_val = f72_add(p_val, f72_mul_f(d_UF[i * 5 + lane], xf));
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

// Shared exact phase evaluation helper: per-term modulo-1 phase reduction in pure FP32 (FP64_OPS = 0)
// Eliminates large-cycle (1e11..1e12) cancellation at high MSP spin frequencies (>350..3000+ Hz).
__device__ __forceinline__ float eval_phase_centered_f72(
    f72 p0, f72 p1, f72 p2, f72 p3, f72 p4,
    const f72* __restrict__ d_S_hstat, int n_hstat, int j)
{
    // S[0] == 1.0 exactly: start fractional accumulator with p0
    df64 acc{frac01_f32(p0.hi), 0.0f};
    acc_add_frac(acc, p0.mid);
    acc_add_frac(acc, p0.lo);

    // Dominant F0 * t term (up to ~1e12 cycles at 3 kHz over 18.4 yr): full 72-bit f72 x f72
    f72_add_frac_prod(p1, d_S_hstat[1 * n_hstat + j], acc);

    // Remaining terms (F1*0.5*t^2, F0*dRA*S3, F0*dDEC*S4 <= 1e6 cycles): split df64 modulo-1 (< 1e-9 cyc err)
    f72 s2 = d_S_hstat[2 * n_hstat + j];
    f72 s3 = d_S_hstat[3 * n_hstat + j];
    f72 s4 = d_S_hstat[4 * n_hstat + j];
    df64_add_frac_prod({p2.hi, p2.mid}, {s2.hi, s2.mid}, acc);
    df64_add_frac_prod({p3.hi, p3.mid}, {s3.hi, s3.mid}, acc);
    df64_add_frac_prod({p4.hi, p4.mid}, {s4.hi, s4.mid}, acc);

    return df64_phase_centered(acc); // [-0.5, 0.5)
}

// 1 thread block (128 threads = 4 warps) per surviving physical candidate!
// Computes exact 5-harmonic weighted H-statistic across all n_hstat (1000) photons
// using 72-bit pure-FP32 per-term phase reduction + 0-FP64 minimax sincos (FP64_OPS = 0!).
__global__ void gpu_eval_htest_kernel(
    const CandidateP* __restrict__ d_cands,
    int n_cands,
    const f72*   __restrict__ d_S_hstat, // [5 * n_hstat] row-major
    const float* __restrict__ d_w_hstat, // [n_hstat]
    int n_hstat,
    float h_norm,                        // 2.0f / sum(w^2)
    float* __restrict__ d_H_out)         // [n_cands]
{
    const int cid = blockIdx.x;
    if (cid >= n_cands) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    f72 p0 = d_cands[cid].p[0];
    f72 p1 = d_cands[cid].p[1];
    f72 p2 = d_cands[cid].p[2];
    f72 p3 = d_cands[cid].p[3];
    f72 p4 = d_cands[cid].p[4];

    float re[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float im[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = tid; j < n_hstat; j += blockDim.x) {
        float w = d_w_hstat[j];
        if (w == 0.0f) continue;

        float frac = eval_phase_centered_f72(p0, p1, p2, p3, p4, d_S_hstat, n_hstat, j);
        float s1, c1;
        sincos_2pi_f32(frac, s1, c1);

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

// Single-block detail scorer for the winning candidate (captures exact per-harmonic sums & branches)
__global__ void gpu_eval_htest_detail_kernel(
    const CandidateP* __restrict__ d_cand,
    const f72*   __restrict__ d_S_hstat,
    const float* __restrict__ d_w_hstat,
    int n_hstat,
    float h_norm,
    HTestDetail* __restrict__ d_detail)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    f72 p0 = d_cand->p[0];
    f72 p1 = d_cand->p[1];
    f72 p2 = d_cand->p[2];
    f72 p3 = d_cand->p[3];
    f72 p4 = d_cand->p[4];

    float re[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float im[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = tid; j < n_hstat; j += blockDim.x) {
        float w = d_w_hstat[j];
        if (w == 0.0f) continue;

        float frac = eval_phase_centered_f72(p0, p1, p2, p3, p4, d_S_hstat, n_hstat, j);
        float s1, c1;
        sincos_2pi_f32(frac, s1, c1);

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
        int best_m = 1;
        #pragma unroll
        for (int m = 0; m < kHStatHarmonics; ++m) {
            float tr = s_re[0][m] + s_re[1][m] + s_re[2][m] + s_re[3][m];
            float ti = s_im[0][m] + s_im[1][m] + s_im[2][m] + s_im[3][m];
            d_detail->re[m] = tr;
            d_detail->im[m] = ti;
            float z2 = fmaf(tr, tr, ti * ti) * h_norm;
            z2_cum += z2;
            float hm = z2_cum - 4.0f * static_cast<float>(m);
            d_detail->h_branches[m] = hm;
            if (hm > h_max) {
                h_max = hm;
                best_m = m + 1;
            }
        }
        d_detail->h_max  = h_max;
        d_detail->best_m = best_m;
    }
}

} // namespace fermilattice
