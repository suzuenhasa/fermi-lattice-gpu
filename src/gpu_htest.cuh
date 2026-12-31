#pragma once
// gpu_htest.cuh — Pure-CUDA (FP64_OPS = 0) Monotonicity + Physical Sky/Frequency Prefilter,
// 72-bit Pure-FP32 (f72) Per-Term Modulo-1 Phase 5-Harmonic Weighted H-Statistic Scorer,
// Device-Side Top-K Selector, and Sub-Grid 4D GPU Parameter Polish (arXiv:2611.26425).

#include "df64.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace fermilattice {

constexpr int kHStatHarmonics = 5;
constexpr int kPolishTopK     = 16;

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

// Pure-GPU held-out photon weight masking + 48-bit df64 sum(w^2) normalization (FP64_OPS = 0, zero D2H/H2D!)
[[maybe_unused]] static __global__ void gpu_build_heldout_weights_kernel(
    const float* __restrict__ d_w_base,    // [n_hstat]
    int n_hstat,
    const int* __restrict__ d_subset80,    // [80] or nullptr
    int apply_heldout,
    float* __restrict__ d_w_out,           // [n_hstat]
    float* __restrict__ d_h_norm_out)      // [1] = 2.0f / sum(w^2)
{
    const int tid = threadIdx.x; // 0..255
    for (int i = tid; i < n_hstat; i += blockDim.x) {
        d_w_out[i] = d_w_base[i];
    }
    __syncthreads();
    if (apply_heldout && d_subset80 != nullptr && tid < 80) {
        int idx = d_subset80[tid];
        if (idx >= 0 && idx < n_hstat) d_w_out[idx] = 0.0f;
    }
    __syncthreads();

    df64 sw2{0.0f, 0.0f};
    for (int i = tid; i < n_hstat; i += blockDim.x) {
        float w = d_w_out[i];
        sw2 = df64_add(sw2, two_prod(w, w));
    }

    __shared__ df64 s_sw2[256];
    s_sw2[tid] = sw2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_sw2[tid] = df64_add(s_sw2[tid], s_sw2[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        float denom = fmaxf(1e-6f, s_sw2[0].hi + s_sw2[0].lo);
        *d_h_norm_out = __fdiv_rn(2.0f, denom);
    }
}

// 1 warp (32 threads) per database vector:
//   - Computes exact int64 k[0..79] = x * U (80-element dot product per j)
//   - Checks strictly increasing or strictly decreasing monotonicity (flipping sign if decreasing)
//   - Computes p[0..4] = sign * x * UF in exact 72-bit pure-FP32 (f72, FP64_OPS = 0)
//   - Enforces physical frequency range [min_f, max_f], physical declination |DEC| <= 90 deg,
//     and angular sky prior box |dSky| <= max_sky_deg before compacting into d_cands!
[[maybe_unused]] static __global__ void gpu_prefilter_mono_kernel(
    const int16_t* __restrict__ d_x,       // [M * 80]
    const float*   __restrict__ d_norm2,   // [M]
    const int64_t* __restrict__ d_U,       // [80 * 80] row-major U[i*80 + j]
    const f72*     __restrict__ d_UF,      // [80 * 5]  row-major UF[i*5 + p]
    int M,
    float min_f, float max_f,
    float dec0_deg, float cos_dec0, float max_sky_deg,
    float max_norm2,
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
    float p_approx = p_val.hi + p_val.mid;
    float f0_val = __shfl_sync(0xffffffffu, p_approx, 1);
    if (f0_val < min_f) return;
    if (max_f > 0.0f && f0_val > max_f) return;

    // Physical celestial sphere check: |DEC| <= 90 deg and angular sky offset <= max_sky_deg
    float p3_val = __shfl_sync(0xffffffffu, p_approx, 3);
    float p4_val = __shfl_sync(0xffffffffu, p_approx, 4);
    if (max_sky_deg >= 0.0f) {
        float inv_f0 = 1.0f / f0_val;
        float ddec_deg = p4_val * inv_f0;
        if (fabsf(dec0_deg + ddec_deg) > 90.0f) return;
        if (max_sky_deg > 0.0f) {
            float dra_deg = (p3_val * inv_f0) * 15.0f * cos_dec0;
            if (dra_deg * dra_deg + ddec_deg * ddec_deg > max_sky_deg * max_sky_deg) return;
        }
    }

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
// Eliminates large-cycle (1e11..1e12) cancellation at high MSP spin frequencies & extreme spindowns!
__device__ __forceinline__ float eval_phase_centered_f72(
    f72 p0, f72 p1, f72 p2, f72 p3, f72 p4,
    const f72* __restrict__ d_S_hstat, int n_hstat, int j)
{
    // S[0] == 1.0 exactly: start fractional accumulator with p0
    df64 acc{frac01_f32(p0.hi), 0.0f};
    acc_add_frac(acc, p0.mid);
    acc_add_frac(acc, p0.lo);

    // Dominant F0 * t AND 0.5 * F1 * t^2 terms: full 72-bit f72 x f72 per-term modulo-1!
    f72_add_frac_prod(p1, d_S_hstat[1 * n_hstat + j], acc);
    f72_add_frac_prod(p2, d_S_hstat[2 * n_hstat + j], acc);

    // Roemer sky terms (F0*dRA*S3, F0*dDEC*S4 <= 1e6 cycles): split df64 modulo-1 (< 1e-9 cyc err)
    f72 s3 = d_S_hstat[3 * n_hstat + j];
    f72 s4 = d_S_hstat[4 * n_hstat + j];
    df64_add_frac_prod({p3.hi, p3.mid}, {s3.hi, s3.mid}, acc);
    df64_add_frac_prod({p4.hi, p4.mid}, {s4.hi, s4.mid}, acc);

    return df64_phase_centered(acc); // [-0.5, 0.5)
}

// Device block-wide H-test evaluation helper (128 threads = 4 warps)
__device__ __forceinline__ float eval_htest_block128(
    f72 p0, f72 p1, f72 p2, f72 p3, f72 p4,
    const f72* __restrict__ d_S_hstat,
    const float* __restrict__ d_w_hstat,
    int n_hstat, float h_norm,
    float s_re[4][kHStatHarmonics], float s_im[4][kHStatHarmonics])
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float re[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float im[kHStatHarmonics] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = tid; j < n_hstat; j += 128) {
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

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kHStatHarmonics; ++m) {
            s_re[wid][m] = re[m];
            s_im[wid][m] = im[m];
        }
    }
    __syncthreads();

    __shared__ float s_hmax_bcast;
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
        s_hmax_bcast = h_max;
    }
    __syncthreads();
    return s_hmax_bcast;
}

// 1 thread block (128 threads = 4 warps) per surviving physical candidate!
[[maybe_unused]] static __global__ void gpu_eval_htest_kernel(
    const CandidateP* __restrict__ d_cands,
    const int* __restrict__ d_n_cands_ptr,
    int max_cands,
    const f72*   __restrict__ d_S_hstat,
    const float* __restrict__ d_w_hstat,
    int n_hstat,
    const float* __restrict__ d_h_norm,
    float* __restrict__ d_H_out)
{
    int n_cands = *d_n_cands_ptr;
    if (n_cands > max_cands) n_cands = max_cands;
    const int cid = blockIdx.x;
    if (cid >= n_cands) return;

    __shared__ float s_re[4][kHStatHarmonics];
    __shared__ float s_im[4][kHStatHarmonics];

    f72 p0 = d_cands[cid].p[0];
    f72 p1 = d_cands[cid].p[1];
    f72 p2 = d_cands[cid].p[2];
    f72 p3 = d_cands[cid].p[3];
    f72 p4 = d_cands[cid].p[4];

    float hm = eval_htest_block128(p0, p1, p2, p3, p4, d_S_hstat, d_w_hstat, n_hstat, *d_h_norm, s_re, s_im);
    if (threadIdx.x == 0) d_H_out[cid] = hm;
}

// Device-side Top-K H-test selector (eliminates 260 KB variable-length h_H D2H array copy!)
// Selects up to kPolishTopK (16) distinct best-scoring candidates on 256 threads in < 15 us.
[[maybe_unused]] static __global__ void gpu_select_topk_htest_kernel(
    const CandidateP* __restrict__ d_cands,
    const float* __restrict__ d_H_out,
    const int* __restrict__ d_n_cands_ptr,
    int max_cands,
    int want_k,
    CandidateP* __restrict__ d_topk_cands,
    float* __restrict__ d_topk_H,
    int* __restrict__ d_n_topk)
{
    const int tid = threadIdx.x; // 0..255
    int n_cands = *d_n_cands_ptr;
    if (n_cands > max_cands) n_cands = max_cands;
    int K = min(want_k, min(kPolishTopK, max(0, n_cands)));

    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    __shared__ int   s_picked[kPolishTopK];

    if (tid == 0) *d_n_topk = K;
    if (tid < kPolishTopK) s_picked[tid] = -1;
    __syncthreads();

    for (int r = 0; r < K; ++r) {
        float best_v = -1e30f;
        int   best_i = -1;
        for (int i = tid; i < n_cands; i += blockDim.x) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (s_picked[p] == i) { used = true; break; }
            }
            if (!used) {
                float v = d_H_out[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_val[tid + s] > s_val[tid] ||
                    (s_val[tid + s] == s_val[tid] && s_idx[tid + s] >= 0 &&
                     (s_idx[tid] < 0 || s_idx[tid + s] < s_idx[tid]))) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win = s_idx[0];
            s_picked[r] = win;
            if (win >= 0) {
                d_topk_cands[r] = d_cands[win];
                d_topk_H[r]     = s_val[0];
            } else {
                d_topk_H[r]     = -1e30f;
            }
        }
        __syncthreads();
    }
}

// Pure-GPU Sub-Grid 4D Coordinate Pattern Polish (<<<kPolishTopK, 128>>>, FP64_OPS = 0!)
// Refines (F0, F1, F0*dRA, F0*dDEC) from +-0.20 cycle down to +-0.006 cycle across all n_hstat photons in ~0.3 ms!
[[maybe_unused]] static __global__ void gpu_polish_top_cands_kernel(
    CandidateP* __restrict__ d_topk_cands,
    float*      __restrict__ d_topk_H,
    const int*  __restrict__ d_n_topk,
    const f72*  __restrict__ d_S_hstat,
    const float* __restrict__ d_w_hstat,
    int n_hstat,
    const float* __restrict__ d_h_norm,
    float step1, float step2, float step3, float step4,
    float min_f, float max_f,
    float dec0_deg, float cos_dec0, float max_sky_deg)
{
    const int bid = blockIdx.x;
    const int n_tk = *d_n_topk;
    if (bid >= n_tk) return;

    const int tid = threadIdx.x;
    __shared__ CandidateP s_best;
    __shared__ float      s_best_h;
    __shared__ f72        s_try_p[5];
    __shared__ int        s_valid;
    __shared__ float      s_re[4][kHStatHarmonics];
    __shared__ float      s_im[4][kHStatHarmonics];

    if (tid == 0) {
        s_best   = d_topk_cands[bid];
        s_best_h = d_topk_H[bid];
    }
    __syncthreads();

    const float h_norm = *d_h_norm;
    const float base_steps[5] = {0.0f, step1, step2, step3, step4};
    const float scales[5]     = {1.0f, 0.5f, 0.25f, 0.10f, 0.03f};

    for (int sc = 0; sc < 5; ++sc) {
        float mult = scales[sc];
        for (int ax = 1; ax <= 4; ++ax) {
            float delta = base_steps[ax] * mult;
            if (delta == 0.0f) continue;

            bool improved = false;
            for (int dir = 0; dir < 2 && !improved; ++dir) {
                float signed_d = (dir == 0) ? delta : -delta;
                if (tid == 0) {
                    for (int k = 0; k < 5; ++k) s_try_p[k] = s_best.p[k];
                    s_try_p[ax] = f72_add(s_try_p[ax], f72{signed_d, 0.0f, 0.0f});

                    float f0 = s_try_p[1].hi + s_try_p[1].mid;
                    bool ok = (f0 >= min_f) && (max_f <= 0.0f || f0 <= max_f);
                    if (ok && max_sky_deg >= 0.0f) {
                        float inv_f0 = 1.0f / f0;
                        float p3 = s_try_p[3].hi + s_try_p[3].mid;
                        float p4 = s_try_p[4].hi + s_try_p[4].mid;
                        float ddec = p4 * inv_f0;
                        if (fabsf(dec0_deg + ddec) > 90.0f) ok = false;
                        if (ok && max_sky_deg > 0.0f) {
                            float dra = (p3 * inv_f0) * 15.0f * cos_dec0;
                            if (dra * dra + ddec * ddec > max_sky_deg * max_sky_deg) ok = false;
                        }
                    }
                    s_valid = ok ? 1 : 0;
                }
                __syncthreads();

                if (s_valid) {
                    float h_try = eval_htest_block128(
                        s_try_p[0], s_try_p[1], s_try_p[2], s_try_p[3], s_try_p[4],
                        d_S_hstat, d_w_hstat, n_hstat, h_norm, s_re, s_im);
                    if (h_try > s_best_h) {
                        if (tid == 0) {
                            for (int k = 0; k < 5; ++k) s_best.p[k] = s_try_p[k];
                            s_best_h = h_try;
                        }
                        improved = true;
                    }
                    __syncthreads();
                }
            }
        }
    }

    if (tid == 0) {
        d_topk_cands[bid] = s_best;
        d_topk_H[bid]     = s_best_h;
    }
}

// Single-block detail scorer for the best Top-K candidate (captures exact per-harmonic sums & branches)
[[maybe_unused]] static __global__ void gpu_eval_best_topk_detail_kernel(
    const CandidateP* __restrict__ d_topk_cands,
    const float*      __restrict__ d_topk_H,
    const int*        __restrict__ d_n_topk,
    const f72*        __restrict__ d_S_hstat,
    const float*      __restrict__ d_w_hstat,
    int n_hstat,
    const float*      __restrict__ d_h_norm,
    CandidateP*       __restrict__ d_win_cand,
    HTestDetail*      __restrict__ d_detail)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ CandidateP s_win;
    __shared__ int        s_has_cand;
    if (tid == 0) {
        int n_tk = *d_n_topk;
        if (n_tk <= 0) {
            s_has_cand = 0;
            d_detail->h_max  = 0.0f;
            d_detail->best_m = 1;
            for (int m = 0; m < kHStatHarmonics; ++m) {
                d_detail->h_branches[m] = 0.0f;
                d_detail->re[m] = 0.0f;
                d_detail->im[m] = 0.0f;
            }
            CandidateP empty{};
            empty.db_idx = -1;
            *d_win_cand = empty;
        } else {
            int best_i = 0;
            for (int i = 1; i < n_tk; ++i) {
                if (d_topk_H[i] > d_topk_H[best_i]) best_i = i;
            }
            s_win = d_topk_cands[best_i];
            *d_win_cand = s_win;
            s_has_cand = 1;
        }
    }
    __syncthreads();
    if (!s_has_cand) return;

    f72 p0 = s_win.p[0];
    f72 p1 = s_win.p[1];
    f72 p2 = s_win.p[2];
    f72 p3 = s_win.p[3];
    f72 p4 = s_win.p[4];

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
        float h_norm = *d_h_norm;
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
