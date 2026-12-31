#pragma once
// gpu_lattice_prep.cuh — 100% Pure-CUDA Multi-SM Batched Lattice Basis Preparation
// (FP64_OPS = 0, Zero libquadmath, Zero CPU Prep Threads!)
//
// 1 Threadblock (128 threads = 4 warps) prepares 1 complete 80x80 lattice basis directly in VRAM:
//   1. Portable splitmix64 Fisher-Yates 80-of-120 photon subset selection (or fixed subset on t=0)
//   2. Power-of-2 column-scaled 85x5 f96 (96-bit pure-FP32) Householder QR (cond ~2.8 instead of 10^16!)
//   3. Column-parallel 85x80 f96 Householder QR on PT = (I - QW*QW^T)[:, :80] -> L96 & fit96
//   4. Column-parallel Stage-1 LLL (delta = 0.75) in f96 + exact 128-bit integer U128
//   5. Column-parallel Stage-2 LLL (delta = 0.99) in f72 (72-bit, zero FP64!)
//   6. 128-Thread Parallel-Subtree Schnorr-Euchner BKZ-24 (enumerating 128 disjoint root branches
//      simultaneously in shared memory + registers!)
//   7. Exact f96 reconstruction of B = U128 * L96, GSO -> R_f32, gh_radii, U_i64, and UF_f72!
//
// Across B_batch blocks (e.g., 36 on RTX 2070 or 64+ on RTX 5090), 36-64 trials prepare in parallel!

#include "df64.cuh"
#include "lattice_prep.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fermilattice {

constexpr int kPrepRows = kDim + kParams; // 85

struct GpuPreparedSlot {
    int     subset_idx[kDim];
    float   R_f32[kDim * kDim];
    int64_t U_i64[kDim * kDim];
    f72     UF_f72[kDim * kParams];
    float   gh_radii[kDim];
    int     u_overflow;
};

struct GpuPrepScratch {
    f96  WT[kPrepRows * kParams];  // 6.8 KB
    f96  QW[kPrepRows * kParams];  // 6.8 KB
    f96  vs5[kParams * kPrepRows]; // 6.8 KB
    f96  PT[kPrepRows * kDim];     // 85 * 80 * 16 = 108.8 KB
    f96  L96[kDim * kDim];         // 102.4 KB
    f96  B96[kDim * kDim];         // 102.4 KB
    f96  Bs96[kDim * kDim];        // 102.4 KB
    f96  mu96[kDim * kDim];        // 102.4 KB
    f96  Bn96[kDim];               // 1.28 KB
    f96  fit96[kDim * kParams];    // 6.4 KB
    i128 U128[kDim * kDim];        // 102.4 KB
    f72  B72[kDim * kDim];         // 76.8 KB
    f72  Bs72[kDim * kDim];        // 76.8 KB
    f72  mu72[kDim * kDim];        // 76.8 KB
    f72  Bn72[kDim];               // 0.96 KB
};

__device__ __forceinline__ uint64_t prep_splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Warp-shuffle + 3-warp combine sum reduction of f96 across kDim=80 columns (2 syncs instead of 7!)
__device__ __forceinline__ f96 warp_reduce_sum_f96(f96 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        f96 o{
            __shfl_down_sync(0xffffffffu, v.c0, off),
            __shfl_down_sync(0xffffffffu, v.c1, off),
            __shfl_down_sync(0xffffffffu, v.c2, off),
            __shfl_down_sync(0xffffffffu, v.c3, off)
        };
        v = f96_add(v, o);
    }
    return v;
}

__device__ __forceinline__ f96 block_reduce_sum_f96(f96 val, f96* s_red, int tid) {
    const int lane = tid & 31;
    const int wid  = tid >> 5; // 0..3 (kPrepRows=85 <= 96, so warp 3 is always zero!)
    f96 wsum = (wid < 3) ? warp_reduce_sum_f96(val) : f96_zero();
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    f96 tot = f96_add(f96_add(s_red[0], s_red[1]), s_red[2]);
    __syncthreads();
    return tot;
}

// Warp-shuffle + 3-warp combine sum reduction of f72 across kDim=80 columns
__device__ __forceinline__ f72 warp_reduce_sum_f72(f72 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        f72 o{
            __shfl_down_sync(0xffffffffu, v.hi,  off),
            __shfl_down_sync(0xffffffffu, v.mid, off),
            __shfl_down_sync(0xffffffffu, v.lo,  off)
        };
        v = f72_add(v, o);
    }
    return v;
}

__device__ __forceinline__ f72 block_reduce_sum_f72(f72 val, f72* s_red, int tid) {
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    f72 wsum = (wid < 3) ? warp_reduce_sum_f72(val) : f72{0.0f, 0.0f, 0.0f};
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();
    f72 tot = f72_add(f72_add(s_red[0], s_red[1]), s_red[2]);
    __syncthreads();
    return tot;
}

// Warp-shuffle + 3-warp max float across <= 85 active threads
__device__ __forceinline__ float block_reduce_max_f32(float val, float* s_f, int tid) {
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) s_f[wid] = (wid < 3) ? val : 0.0f;
    __syncthreads();
    float mx = fmaxf(fmaxf(s_f[0], s_f[1]), s_f[2]);
    __syncthreads();
    return mx;
}

// Register-resident Modified 2-pass Gram-Schmidt in f96 across 80 columns (1 global Bs96 write/row!)
__device__ inline void gpu_compute_gso_f96(
    GpuPrepScratch* sc, f96* s_red96, int tid, int start_row = 0, int end_row = kDim)
{
    for (int i = start_row; i < end_row; ++i) {
        f96 bsi = (tid < kDim) ? sc->B96[i * kDim + tid] : f96_zero();
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < i; ++j) {
                f96 bsj = (tid < kDim) ? sc->Bs96[j * kDim + tid] : f96_zero();
                f96 prod = (tid < kDim) ? f96_mul(bsi, bsj) : f96_zero();
                f96 dot = block_reduce_sum_f96(prod, s_red96, tid);
                f96 bnj = sc->Bn96[j];
                f96 dm = (bnj.c0 > 0.0f) ? f96_div(dot, bnj) : f96_zero();
                if (tid == 0) {
                    if (pass == 0) sc->mu96[i * kDim + j] = dm;
                    else           sc->mu96[i * kDim + j] = f96_add(sc->mu96[i * kDim + j], dm);
                }
                if (tid < kDim) {
                    bsi = f96_sub(bsi, f96_mul(dm, bsj));
                }
            }
        }
        if (tid < kDim) sc->Bs96[i * kDim + tid] = bsi;
        // Subnormal-safe squared norm of bsi
        float a0 = (tid < kDim) ? fabsf(bsi.c0) : 0.0f;
        float mx = block_reduce_max_f32(a0, reinterpret_cast<float*>(s_red96), tid);
        f96 n2 = f96_zero();
        if (mx > 0.0f) {
            int sh = -(ilogbf(mx) & ~1);
            sh = max(-55, min(55, sh));
            f96 bs_s = (tid < kDim) ? f96_ldexp(bsi, sh) : f96_zero();
            f96 sq = (tid < kDim) ? f96_mul(bs_s, bs_s) : f96_zero();
            n2 = f96_ldexp(block_reduce_sum_f96(sq, s_red96, tid), -2 * sh);
        }
        if (tid == 0) {
            sc->Bn96[i] = n2;
            sc->mu96[i * kDim + i] = f96_from_f(1.0f);
        }
        __syncthreads();
    }
}

// Register-resident Modified 2-pass Gram-Schmidt in f72 across [start_row, end_row)
__device__ inline void gpu_compute_gso_f72(
    GpuPrepScratch* sc, f72* s_red72, int tid, int start_row = 0, int end_row = kDim)
{
    for (int i = start_row; i < end_row; ++i) {
        f72 bsi = (tid < kDim) ? sc->B72[i * kDim + tid] : f72{0.0f, 0.0f, 0.0f};
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < i; ++j) {
                f72 bsj = (tid < kDim) ? sc->Bs72[j * kDim + tid] : f72{0.0f, 0.0f, 0.0f};
                f72 prod = (tid < kDim) ? f72_mul(bsi, bsj) : f72{0.0f, 0.0f, 0.0f};
                f72 dot = block_reduce_sum_f72(prod, s_red72, tid);
                f72 bnj = sc->Bn72[j];
                f72 dm = (bnj.hi > 0.0f) ? f72_div(dot, bnj) : f72{0.0f, 0.0f, 0.0f};
                if (tid == 0) {
                    if (pass == 0) sc->mu72[i * kDim + j] = dm;
                    else           sc->mu72[i * kDim + j] = f72_add(sc->mu72[i * kDim + j], dm);
                }
                if (tid < kDim) {
                    bsi = f72_sub(bsi, f72_mul(dm, bsj));
                }
            }
        }
        if (tid < kDim) sc->Bs72[i * kDim + tid] = bsi;
        f72 sq = (tid < kDim) ? f72_mul(bsi, bsi) : f72{0.0f, 0.0f, 0.0f};
        f72 n2 = block_reduce_sum_f72(sq, s_red72, tid);
        if (tid == 0) {
            sc->Bn72[i] = n2;
            sc->mu72[i * kDim + i] = {1.0f, 0.0f, 0.0f};
        }
        __syncthreads();
    }
}

// Column-parallel Stage-2 LLL in f72 (72-bit, zero FP64!)
__device__ inline void gpu_run_lll_f72(
    GpuPrepScratch* sc, f72* s_red72, int tid, int k_start, int k_end, float delta = 0.99f)
{
    __shared__ int s_k;
    __shared__ int s_ctr;
    __shared__ int s_next_j;
    __shared__ int64_t s_q;
    __shared__ f72 s_qf;
    __shared__ int s_do_swap;

    if (tid == 0) {
        s_k = max(1, k_start);
        s_ctr = 0;
    }
    __syncthreads();

    int guard = 0;
    while (s_k < k_end && ++guard < 40000) {
        int k = s_k;
        int cur_j = k;
        while (cur_j > 0) {
            if (tid == 0) s_next_j = -1;
            __syncthreads();
            if (tid < cur_j && fabsf(sc->mu72[k * kDim + tid].hi) > 0.5f) {
                atomicMax(&s_next_j, tid);
            }
            __syncthreads();
            int j = s_next_j;
            if (j < 0) break;

            if (tid == 0) {
                f72 mkj = sc->mu72[k * kDim + j];
                f96 q96;
                s_q = f96_rint_i64(f96_from_f72(mkj), q96);
                s_qf = f96_to_f72(q96);
            }
            __syncthreads();
            int64_t q = s_q;
            if (q != 0) {
                f72 qf = s_qf;
                if (tid < kDim) {
                    sc->B72[k * kDim + tid] = f72_sub(sc->B72[k * kDim + tid], f72_mul(qf, sc->B72[j * kDim + tid]));
                    sc->U128[k * kDim + tid] = i128_sub(sc->U128[k * kDim + tid], i128_mul_i64(sc->U128[j * kDim + tid], q));
                    if (tid < j) {
                        sc->mu72[k * kDim + tid] = f72_sub(sc->mu72[k * kDim + tid], f72_mul(qf, sc->mu72[j * kDim + tid]));
                    } else if (tid == j) {
                        sc->mu72[k * kDim + j] = f72_sub(sc->mu72[k * kDim + j], qf);
                    }
                }
                __syncthreads();
            }
            cur_j = j;
        }

        if (tid == 0) {
            f72 mk = sc->mu72[k * kDim + (k - 1)];
            f72 bkm1 = sc->Bn72[k - 1];
            f72 bk = sc->Bn72[k];
            f72 lhs = f72_add(bk, f72_mul(f72_mul(mk, mk), bkm1));
            f72 rhs = f72_mul_f(bkm1, delta);
            s_do_swap = (k > k_start && f72_sub(lhs, rhs).hi < 0.0f) ? 1 : 0;
        }
        __syncthreads();

        if (s_do_swap) {
            f72 mk = sc->mu72[k * kDim + (k - 1)];
            f72 old_Bkm1 = sc->Bn72[k - 1];
            f72 bk = sc->Bn72[k];
            f72 new_Bkm1 = f72_add(bk, f72_mul(f72_mul(mk, mk), old_Bkm1));
            f72 ratio = f72_div(old_Bkm1, new_Bkm1);
            f72 new_mu = f72_mul(mk, ratio);
            f72 new_Bk = f72_mul(bk, ratio);

            if (tid < kDim) {
                f72 tb = sc->B72[k * kDim + tid];
                sc->B72[k * kDim + tid] = sc->B72[(k - 1) * kDim + tid];
                sc->B72[(k - 1) * kDim + tid] = tb;

                i128 tu = sc->U128[k * kDim + tid];
                sc->U128[k * kDim + tid] = sc->U128[(k - 1) * kDim + tid];
                sc->U128[(k - 1) * kDim + tid] = tu;

                if (tid < k - 1) {
                    f72 tm = sc->mu72[k * kDim + tid];
                    sc->mu72[k * kDim + tid] = sc->mu72[(k - 1) * kDim + tid];
                    sc->mu72[(k - 1) * kDim + tid] = tm;
                } else if (tid > k && tid < k_end) {
                    f72 tim = sc->mu72[tid * kDim + (k - 1)];
                    f72 tik = sc->mu72[tid * kDim + k];
                    f72 diff = f72_sub(tim, f72_mul(mk, tik));
                    sc->mu72[tid * kDim + (k - 1)] = f72_add(tik, f72_mul(new_mu, diff));
                    sc->mu72[tid * kDim + k] = diff;
                }
            }
            if (tid == 0) {
                sc->Bn72[k - 1] = new_Bkm1;
                sc->Bn72[k] = new_Bk;
                sc->mu72[k * kDim + (k - 1)] = new_mu;
                s_ctr += 1;
                s_k = max(k - 1, max(1, k_start));
            }
            __syncthreads();
            if (s_ctr >= 256) {
                gpu_compute_gso_f72(sc, s_red72, tid, max(0, k_start - 1), k_end);
                if (tid == 0) s_ctr = 0;
                __syncthreads();
            }
        } else {
            if (tid == 0) s_k = k + 1;
            __syncthreads();
        }
    }
}

// 128-Thread Parallel-Subtree Schnorr-Euchner Enumeration for BKZ-24
// Zero local-memory stack frame (0 LDL/STL): all tree arrays live in bank-conflict-free [level][tid] Shared Memory!
__device__ inline bool gpu_parallel_bkz_enum(
    const float s_mu[24][24], const float s_bn2[24], const float s_prune[24],
    int b, int tid, int8_t out_best_v[24])
{
    __shared__ int8_t  s_roots[128][3];
    __shared__ float   s_root_rho[128];
    __shared__ int     s_nroots;
    __shared__ float   s_best_rho[128];
    __shared__ int8_t  s_best_vec[24][128];
    __shared__ float   s_erho[25][128];
    __shared__ float   s_ecenter[24][128];
    __shared__ int8_t  s_ev[24][128];
    __shared__ uint8_t s_ew[24][128];

    const float init_best = s_bn2[0] * 0.999995f;
    float my_best = init_best;
    #pragma unroll
    for (int i = 0; i < 24; ++i) s_best_vec[i][tid] = 0;

    if (b <= 6) {
        if (tid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_erho[i][0] = 0.0f; s_ecenter[i][0] = 0.0f; s_ev[i][0] = 0; s_ew[i][0] = 0;
            }
            s_ev[0][0] = 1;
            int last_nz = 0, k = 0, nodes = 0;
            while (++nodes <= 2048) {
                float vk = static_cast<float>(s_ev[k][0]);
                float ck = s_ecenter[k][0];
                float d = vk - ck;
                float rk = s_erho[k + 1][0] + d * d * s_bn2[k];
                s_erho[k][0] = rk;
                if (rk < my_best) {
                    if (k == 0) {
                        my_best = rk;
                        for (int i = 0; i < b; ++i) s_best_vec[i][0] = s_ev[i][0];
                    } else {
                        --k;
                        float c = 0.0f;
                        for (int i = k + 1; i < b; ++i) {
                            int8_t vi = s_ev[i][0];
                            if (vi != 0) c -= static_cast<float>(vi) * s_mu[i][k];
                        }
                        s_ecenter[k][0] = c;
                        s_ev[k][0] = static_cast<int8_t>(__float2int_rn(c));
                        s_ew[k][0] = 1;
                    }
                } else {
                    ++k;
                    if (k == b) break;
                    if (k >= last_nz) { last_nz = k; s_ev[k][0] = static_cast<int8_t>(s_ev[k][0] + 1); }
                    else {
                        uint8_t wk = s_ew[k][0];
                        if (static_cast<float>(s_ev[k][0]) > s_ecenter[k][0]) s_ev[k][0] = static_cast<int8_t>(s_ev[k][0] - wk);
                        else                                                  s_ev[k][0] = static_cast<int8_t>(s_ev[k][0] + wk);
                        s_ew[k][0] = static_cast<uint8_t>(wk + 1);
                    }
                }
            }
        }
    } else {
        // Build up to 128 canonical non-negative top-3 root prefixes (1 single full wave of 128 threads!)
        if (tid == 0) {
            int nr = 0;
            s_roots[nr][0] = 0; s_roots[nr][1] = 0; s_roots[nr][2] = 0;
            s_root_rho[nr] = 0.0f;
            ++nr;
            for (int v1 = 0; v1 <= 3 && nr < 128; ++v1) {
                float r1 = static_cast<float>(v1 * v1) * s_bn2[b - 1];
                if (r1 >= init_best * s_prune[b - 1]) continue;
                int v2_lo = (v1 == 0) ? 0 : -4;
                for (int v2 = v2_lo; v2 <= 4 && nr < 128; ++v2) {
                    float c2 = -static_cast<float>(v1) * s_mu[b - 1][b - 2];
                    float d2 = static_cast<float>(v2) - c2;
                    float r2 = r1 + d2 * d2 * s_bn2[b - 2];
                    if (r2 >= init_best * s_prune[b - 2]) continue;
                    int v3_lo = (v1 == 0 && v2 == 0) ? 1 : -5;
                    for (int v3 = v3_lo; v3 <= 5 && nr < 128; ++v3) {
                        float c3 = -static_cast<float>(v1) * s_mu[b - 1][b - 3]
                                   -static_cast<float>(v2) * s_mu[b - 2][b - 3];
                        float d3 = static_cast<float>(v3) - c3;
                        float r3 = r2 + d3 * d3 * s_bn2[b - 3];
                        if (r3 < init_best * s_prune[b - 3]) {
                            s_roots[nr][0] = static_cast<int8_t>(v3);
                            s_roots[nr][1] = static_cast<int8_t>(v2);
                            s_roots[nr][2] = static_cast<int8_t>(v1);
                            s_root_rho[nr] = r3;
                            ++nr;
                        }
                    }
                }
            }
            s_nroots = nr;
        }
        __syncthreads();

        const int top_k = b - 3;
        const int ridx = tid;
        if (ridx < s_nroots) {
            #pragma unroll
            for (int i = 0; i < 24; ++i) {
                s_ev[i][tid] = 0; s_ew[i][tid] = 0; s_erho[i][tid] = 0.0f; s_ecenter[i][tid] = 0.0f;
            }
            s_erho[24][tid] = 0.0f;

            s_ev[b - 3][tid] = s_roots[ridx][0];
            s_ev[b - 2][tid] = s_roots[ridx][1];
            s_ev[b - 1][tid] = s_roots[ridx][2];
            s_erho[top_k][tid] = s_root_rho[ridx];

            if (s_erho[top_k][tid] < my_best * s_prune[top_k]) {
                if (ridx == 0) {
                    s_ev[0][tid] = 1;
                    int last_nz = 0, k = 0, nodes = 0;
                    while (++nodes <= 2048) {
                        float d = static_cast<float>(s_ev[k][tid]) - s_ecenter[k][tid];
                        float rk = s_erho[k + 1][tid] + d * d * s_bn2[k];
                        s_erho[k][tid] = rk;
                        if (rk < my_best * s_prune[k]) {
                            if (k == 0) {
                                my_best = rk;
                                for (int i = 0; i < b; ++i) s_best_vec[i][tid] = s_ev[i][tid];
                            } else {
                                --k;
                                float c = 0.0f;
                                for (int i = k + 1; i < top_k; ++i) {
                                    int8_t vi = s_ev[i][tid];
                                    if (vi != 0) c -= static_cast<float>(vi) * s_mu[i][k];
                                }
                                s_ecenter[k][tid] = c;
                                s_ev[k][tid] = static_cast<int8_t>(__float2int_rn(c));
                                s_ew[k][tid] = 1;
                            }
                        } else {
                            ++k;
                            if (k == top_k) break;
                            if (k >= last_nz) { last_nz = k; s_ev[k][tid] = static_cast<int8_t>(s_ev[k][tid] + 1); }
                            else {
                                uint8_t wk = s_ew[k][tid];
                                if (static_cast<float>(s_ev[k][tid]) > s_ecenter[k][tid]) s_ev[k][tid] = static_cast<int8_t>(s_ev[k][tid] - wk);
                                else                                                      s_ev[k][tid] = static_cast<int8_t>(s_ev[k][tid] + wk);
                                s_ew[k][tid] = static_cast<uint8_t>(wk + 1);
                            }
                        }
                    }
                } else {
                    int k = top_k - 1;
                    float c_init = -static_cast<float>(s_ev[b - 3][tid]) * s_mu[b - 3][k]
                                   -static_cast<float>(s_ev[b - 2][tid]) * s_mu[b - 2][k]
                                   -static_cast<float>(s_ev[b - 1][tid]) * s_mu[b - 1][k];
                    s_ecenter[k][tid] = c_init;
                    s_ev[k][tid] = static_cast<int8_t>(__float2int_rn(c_init));
                    s_ew[k][tid] = 1;
                    int max_nodes = (ridx < 24) ? 640 : 192;
                    int nodes = 0;
                    while (++nodes <= max_nodes) {
                        float d = static_cast<float>(s_ev[k][tid]) - s_ecenter[k][tid];
                        float rk = s_erho[k + 1][tid] + d * d * s_bn2[k];
                        s_erho[k][tid] = rk;
                        if (rk < my_best * s_prune[k]) {
                            if (k == 0) {
                                my_best = rk;
                                for (int i = 0; i < b; ++i) s_best_vec[i][tid] = s_ev[i][tid];
                                uint8_t w0 = s_ew[0][tid];
                                if (static_cast<float>(s_ev[0][tid]) > s_ecenter[0][tid]) s_ev[0][tid] = static_cast<int8_t>(s_ev[0][tid] - w0);
                                else                                                      s_ev[0][tid] = static_cast<int8_t>(s_ev[0][tid] + w0);
                                s_ew[0][tid] = static_cast<uint8_t>(w0 + 1);
                            } else {
                                --k;
                                float c = 0.0f;
                                for (int i = k + 1; i < b; ++i) {
                                    int8_t vi = s_ev[i][tid];
                                    if (vi != 0) c -= static_cast<float>(vi) * s_mu[i][k];
                                }
                                s_ecenter[k][tid] = c;
                                s_ev[k][tid] = static_cast<int8_t>(__float2int_rn(c));
                                s_ew[k][tid] = 1;
                            }
                        } else {
                            ++k;
                            if (k == top_k) break;
                            uint8_t wk = s_ew[k][tid];
                            if (static_cast<float>(s_ev[k][tid]) > s_ecenter[k][tid]) s_ev[k][tid] = static_cast<int8_t>(s_ev[k][tid] - wk);
                            else                                                      s_ev[k][tid] = static_cast<int8_t>(s_ev[k][tid] + wk);
                            s_ew[k][tid] = static_cast<uint8_t>(wk + 1);
                        }
                    }
                }
            }
        }
    }

    s_best_rho[tid] = my_best;
    __syncthreads();

    if (tid == 0) {
        int win = -1;
        float best = init_best;
        for (int t = 0; t < 128; ++t) {
            if (s_best_rho[t] < best) {
                best = s_best_rho[t];
                win = t;
            }
        }
        if (win >= 0) {
            for (int i = 0; i < 24; ++i) out_best_v[i] = s_best_vec[i][win];
            s_nroots = 1;
        } else {
            s_nroots = 0;
        }
    }
    __syncthreads();
    return (s_nroots == 1);
}

// Precomputed log-gamma factor: exp(lgamma(0.5*dim + 1) / dim) / sqrt(pi) for dim = 1..80
__host__ inline void fill_gh_prefactors(float h_pref[kDim + 1]) {
    h_pref[0] = 1.0f;
    for (int d = 1; d <= kDim; ++d) {
        double v = std::exp(std::lgamma(0.5 * d + 1.0) / d) / std::sqrt(3.14159265358979323846);
        h_pref[d] = static_cast<float>(v);
    }
}

// ============================================================================
// Master Multi-SM Batched Pure-GPU Basis Preparation Kernel (FP64_OPS = 0!)
// Launch <<<n_batch, 128>>>: blockIdx.x prepares trial (trial_offset + blockIdx.x)!
// ============================================================================
__global__ void gpu_prepare_lattice_batch_kernel(
    const f72* __restrict__ d_S_hstat,    // [5 * n_hstat]
    const int* __restrict__ d_pool,       // [pool_n]
    int pool_n, int n_hstat,
    const int* __restrict__ d_fixed_sub,  // [80] or nullptr
    int use_fixed_for_t0,
    uint64_t seed_start, int trial_offset, int n_batch,
    f72 eta0, f72 eta1, f72 eta2, f72 eta3, f72 eta4,
    int bkz_beta, int bkz_tours,
    const float* __restrict__ d_gh_pref,  // [81]
    GpuPrepScratch* __restrict__ d_scratch_all,
    GpuPreparedSlot* __restrict__ d_out_slots,
    const float* __restrict__ d_w_base = nullptr,
    int use_ellipsoid = 0)
{
    const int bidx = blockIdx.x;
    if (bidx >= n_batch) return;
    const int tid = threadIdx.x; // 0..127
    const int t_global = trial_offset + bidx;
    const uint64_t seed = seed_start + static_cast<uint64_t>(t_global);

    GpuPrepScratch* sc = d_scratch_all + bidx;
    GpuPreparedSlot* out = d_out_slots + bidx;

    __shared__ f96   s_red96[8];
    __shared__ int   s_sub[256];
    __shared__ float s_key[256];
    __shared__ float s_alpha_ph[kDim];
    __shared__ f96   s_RW[kParams][kParams];   // 400 B
    __shared__ f96   s_v[kPrepRows];           // 1,360 B
    __shared__ f96   s_beta;
    __shared__ f96   s_alpha;
    __shared__ int   s_col_exp[kParams];

    // 1. Subset selection (80 of pool_n) + optional anisotropic probability-weighted ellipsoid scaling!
    if (tid == 0) {
        if (use_fixed_for_t0 && t_global == 0 && d_fixed_sub != nullptr) {
            for (int i = 0; i < kDim; ++i) s_sub[i] = d_fixed_sub[i];
        } else if (use_ellipsoid && d_w_base != nullptr) {
            int p_len = min(256, max(kDim, pool_n));
            uint64_t rng = seed ^ 0xA5A5F0F012345678ULL;
            for (int i = 0; i < p_len; ++i) {
                int idx = d_pool[i];
                float wi = fmaxf(0.05f, fminf(0.999f, d_w_base[idx]));
                float wt = (wi * wi) * (wi * wi); // Efraimidis-Spirakis w_i^4 weighted sampling
                uint64_t r = prep_splitmix64(rng);
                float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, static_cast<float>(r & 0xffffffULL) * (1.0f / 16777216.0f)));
                s_sub[i] = idx;
                s_key[i] = logf(-logf(u)) / wt;
            }
            for (int i = 0; i < kDim; ++i) {
                int best = i;
                for (int j = i + 1; j < p_len; ++j) {
                    if (s_key[j] < s_key[best]) best = j;
                }
                int ti = s_sub[i]; s_sub[i] = s_sub[best]; s_sub[best] = ti;
                float tk = s_key[i]; s_key[i] = s_key[best]; s_key[best] = tk;
            }
            for (int i = 1; i < kDim; ++i) {
                int key = s_sub[i], j = i - 1;
                while (j >= 0 && s_sub[j] > key) { s_sub[j + 1] = s_sub[j]; --j; }
                s_sub[j + 1] = key;
            }
        } else {
            int p_len = min(128, pool_n);
            for (int i = 0; i < p_len; ++i) s_sub[i] = d_pool[i];
            uint64_t rng = seed;
            for (int i = 0; i < kDim; ++i) {
                uint64_t r = prep_splitmix64(rng);
                int j = i + static_cast<int>(r % static_cast<uint64_t>(p_len - i));
                int tmp = s_sub[i]; s_sub[i] = s_sub[j]; s_sub[j] = tmp;
            }
            // Insertion sort ascending on s_sub[0..79]
            for (int i = 1; i < kDim; ++i) {
                int key = s_sub[i], j = i - 1;
                while (j >= 0 && s_sub[j] > key) { s_sub[j + 1] = s_sub[j]; --j; }
                s_sub[j + 1] = key;
            }
        }

        if (use_ellipsoid && d_w_base != nullptr) {
            float tmp_w[kDim];
            for (int i = 0; i < kDim; ++i) tmp_w[i] = d_w_base[s_sub[i]];
            for (int i = 1; i < kDim; ++i) {
                float kw = tmp_w[i]; int j = i - 1;
                while (j >= 0 && tmp_w[j] > kw) { tmp_w[j + 1] = tmp_w[j]; --j; }
                tmp_w[j + 1] = kw;
            }
            float w_slack_cut = tmp_w[16];
            float log_sum = 0.0f;
            for (int i = 0; i < kDim; ++i) {
                float wi = fmaxf(0.02f, fminf(0.999f, d_w_base[s_sub[i]]));
                float var_i = wi * (0.08f * 0.08f) + (1.0f - wi) * (1.0f / 12.0f);
                float a = rsqrtf(var_i);
                if (wi <= w_slack_cut) a *= 0.45f; // slack axes absorb <=16 outliers on noisy fields
                s_alpha_ph[i] = a;
                log_sum += logf(a);
            }
            float inv_gm = expf(-log_sum / static_cast<float>(kDim));
            for (int i = 0; i < kDim; ++i) s_alpha_ph[i] *= inv_gm;
        } else {
            for (int i = 0; i < kDim; ++i) s_alpha_ph[i] = 1.0f;
        }
    }
    __syncthreads();
    if (tid < kDim) out->subset_idx[tid] = s_sub[tid];

    // 2. Load WT (85 x 5) and apply ellipsoid row scaling + exact power-of-2 column scaling!
    if (tid < kDim) {
        int col = s_sub[tid];
        float ai = s_alpha_ph[tid];
        #pragma unroll
        for (int p = 0; p < kParams; ++p) {
            f96 sv = f96_from_f72(d_S_hstat[p * n_hstat + col]);
            sc->WT[tid * kParams + p] = use_ellipsoid ? f96_mul_f(sv, ai) : sv;
        }
    } else if (tid < kPrepRows) {
        int p_row = tid - kDim;
        sc->WT[tid * kParams + 0] = (0 == p_row) ? f96_from_f72(eta0) : f96_zero();
        sc->WT[tid * kParams + 1] = (1 == p_row) ? f96_from_f72(eta1) : f96_zero();
        sc->WT[tid * kParams + 2] = (2 == p_row) ? f96_from_f72(eta2) : f96_zero();
        sc->WT[tid * kParams + 3] = (3 == p_row) ? f96_from_f72(eta3) : f96_zero();
        sc->WT[tid * kParams + 4] = (4 == p_row) ? f96_from_f72(eta4) : f96_zero();
    }
    __syncthreads();

    if (tid < kParams) {
        float mx = 0.0f;
        for (int r = 0; r < kPrepRows; ++r) {
            float a = fabsf(sc->WT[r * kParams + tid].c0);
            if (a > mx) mx = a;
        }
        s_col_exp[tid] = (mx > 0.0f) ? ilogbf(mx) : 0;
    }
    __syncthreads();

    if (tid < kPrepRows) {
        #pragma unroll
        for (int p = 0; p < kParams; ++p) {
            sc->WT[tid * kParams + p] = f96_ldexp(sc->WT[tid * kParams + p], -s_col_exp[p]);
            sc->QW[tid * kParams + p] = (tid == p) ? f96_from_f(1.0f) : f96_zero();
        }
    }
    __syncthreads();

    // Householder QR on scaled 85 x 5 sc->WT (parallel row dot products across 85 threads!)
    __shared__ f96 s_betas5[kParams];

    for (int k = 0; k < kParams; ++k) {
        float a0 = (tid >= k && tid < kPrepRows) ? fabsf(sc->WT[tid * kParams + k].c0) : 0.0f;
        float mx = block_reduce_max_f32(a0, reinterpret_cast<float*>(s_red96), tid);
        int sh = (mx > 0.0f) ? max(-55, min(55, -(ilogbf(mx) & ~1))) : 0;

        f96 wk_s = (tid >= k && tid < kPrepRows) ? f96_ldexp(sc->WT[tid * kParams + k], sh) : f96_zero();
        f96 n2_s = block_reduce_sum_f96(f96_mul(wk_s, wk_s), s_red96, tid);
        if (tid == 0) {
            f96 norm = (mx > 0.0f) ? f96_ldexp(f96_sqrt(n2_s), -sh) : f96_zero();
            f96 x0 = sc->WT[k * kParams + k];
            s_alpha = (x0.c0 >= 0.0f) ? f96_neg(norm) : norm;
        }
        __syncthreads();

        if (tid >= k && tid < kPrepRows) {
            s_v[tid] = (tid == k) ? f96_sub(sc->WT[k * kParams + k], s_alpha) : sc->WT[tid * kParams + k];
            sc->vs5[k * kPrepRows + tid] = s_v[tid];
        } else if (tid < kPrepRows) {
            s_v[tid] = f96_zero();
            sc->vs5[k * kPrepRows + tid] = f96_zero();
        }
        __syncthreads();

        f96 vk_s = (tid >= k && tid < kPrepRows) ? f96_ldexp(s_v[tid], sh) : f96_zero();
        f96 vn2_s = block_reduce_sum_f96(f96_mul(vk_s, vk_s), s_red96, tid);
        if (tid == 0) {
            f96 vn2 = f96_ldexp(vn2_s, -2 * sh);
            s_beta = (vn2.c0 > 0.0f) ? f96_div(f96_from_f(2.0f), vn2) : f96_zero();
            s_betas5[k] = s_beta;
        }
        __syncthreads();

        for (int j = k; j < kParams; ++j) {
            f96 pr = (tid >= k && tid < kPrepRows) ? f96_mul(s_v[tid], sc->WT[tid * kParams + j]) : f96_zero();
            f96 sc_j = f96_mul(s_beta, block_reduce_sum_f96(pr, s_red96, tid));
            if (tid >= k && tid < kPrepRows) {
                sc->WT[tid * kParams + j] = f96_sub(sc->WT[tid * kParams + j], f96_mul(sc_j, s_v[tid]));
            }
            __syncthreads();
        }
        if (tid == k) sc->WT[k * kParams + k] = s_alpha;
        else if (tid > k && tid < kPrepRows) sc->WT[tid * kParams + k] = f96_zero();
        __syncthreads();
    }

    // Extract RW and accumulate QW backwards
    if (tid < kParams) {
        for (int j = 0; j < kParams; ++j) {
            s_RW[tid][j] = (j >= tid) ? sc->WT[tid * kParams + j] : f96_zero();
        }
    }
    __syncthreads();

    for (int k = kParams - 1; k >= 0; --k) {
        f96 beta = s_betas5[k];
        if (beta.c0 == 0.0f) continue;
        for (int j = k; j < kParams; ++j) {
            f96 vk = (tid >= k && tid < kPrepRows) ? sc->vs5[k * kPrepRows + tid] : f96_zero();
            f96 pr = (tid >= k && tid < kPrepRows) ? f96_mul(vk, sc->QW[tid * kParams + j]) : f96_zero();
            f96 sc_j = f96_mul(beta, block_reduce_sum_f96(pr, s_red96, tid));
            if (tid >= k && tid < kPrepRows) {
                sc->QW[tid * kParams + j] = f96_sub(sc->QW[tid * kParams + j], f96_mul(sc_j, vk));
            }
            __syncthreads();
        }
    }

    // Ensure positive diagonal of s_RW
    for (int k = 0; k < kParams; ++k) {
        if (s_RW[k][k].c0 < 0.0f) {
            if (tid >= k && tid < kParams) s_RW[k][tid] = f96_neg(s_RW[k][tid]);
            if (tid < kPrepRows) sc->QW[tid * kParams + k] = f96_neg(sc->QW[tid * kParams + k]);
        }
        __syncthreads();
    }

    // Back-substitute fit96[80 x 5] (80 threads in parallel!) and undo power-of-2 column scaling!
    if (tid < kDim) {
        float ai = s_alpha_ph[tid];
        f96 y0, y1, y2, y3, y4;
        y4 = f96_div(sc->QW[tid * kParams + 4], s_RW[4][4]);
        y3 = f96_div(f96_sub(sc->QW[tid * kParams + 3], f96_mul(s_RW[3][4], y4)), s_RW[3][3]);
        y2 = f96_div(f96_sub(f96_sub(sc->QW[tid * kParams + 2], f96_mul(s_RW[2][4], y4)), f96_mul(s_RW[2][3], y3)), s_RW[2][2]);
        y1 = f96_div(f96_sub(f96_sub(f96_sub(sc->QW[tid * kParams + 1], f96_mul(s_RW[1][4], y4)), f96_mul(s_RW[1][3], y3)), f96_mul(s_RW[1][2], y2)), s_RW[1][1]);
        y0 = f96_div(f96_sub(f96_sub(f96_sub(f96_sub(sc->QW[tid * kParams + 0], f96_mul(s_RW[0][4], y4)), f96_mul(s_RW[0][3], y3)), f96_mul(s_RW[0][2], y2)), f96_mul(s_RW[0][1], y1)), s_RW[0][0]);
        f96 f0 = f96_ldexp(y0, -s_col_exp[0]);
        f96 f1 = f96_ldexp(y1, -s_col_exp[1]);
        f96 f2 = f96_ldexp(y2, -s_col_exp[2]);
        f96 f3 = f96_ldexp(y3, -s_col_exp[3]);
        f96 f4 = f96_ldexp(y4, -s_col_exp[4]);
        sc->fit96[tid * kParams + 0] = use_ellipsoid ? f96_mul_f(f0, ai) : f0;
        sc->fit96[tid * kParams + 1] = use_ellipsoid ? f96_mul_f(f1, ai) : f1;
        sc->fit96[tid * kParams + 2] = use_ellipsoid ? f96_mul_f(f2, ai) : f2;
        sc->fit96[tid * kParams + 3] = use_ellipsoid ? f96_mul_f(f3, ai) : f3;
        sc->fit96[tid * kParams + 4] = use_ellipsoid ? f96_mul_f(f4, ai) : f4;
    }
    __syncthreads();

    // 3. Build PT (85 x 80): PT[r, c] = (QW[r,:] . QW[c,:] - delta_{r,c}) * alpha_c
    if (tid < kDim) {
        float ai = s_alpha_ph[tid];
        for (int r = 0; r < kPrepRows; ++r) {
            f96 dot = f96_zero();
            #pragma unroll
            for (int p = 0; p < kParams; ++p) dot = f96_add(dot, f96_mul(sc->QW[r * kParams + p], sc->QW[tid * kParams + p]));
            if (r == tid) dot = f96_sub(dot, f96_from_f(1.0f));
            sc->PT[r * kDim + tid] = use_ellipsoid ? f96_mul_f(dot, ai) : dot;
        }
    }
    __syncthreads();

    // Column-parallel 85 x 80 Householder QR on sc->PT!
    // First reduce column k across 85 threads, then ALL columns j = k+1..79 update in parallel (1 thread/col)!
    for (int k = 0; k < kDim; ++k) {
        float a0 = (tid >= k && tid < kPrepRows) ? fabsf(sc->PT[tid * kDim + k].c0) : 0.0f;
        float mx = block_reduce_max_f32(a0, reinterpret_cast<float*>(s_red96), tid);
        int sh = (mx > 0.0f) ? max(-55, min(55, -(ilogbf(mx) & ~1))) : 0;

        f96 pk_s = (tid >= k && tid < kPrepRows) ? f96_ldexp(sc->PT[tid * kDim + k], sh) : f96_zero();
        f96 n2_s = block_reduce_sum_f96(f96_mul(pk_s, pk_s), s_red96, tid);
        if (tid == 0) {
            f96 norm = (mx > 0.0f) ? f96_ldexp(f96_sqrt(n2_s), -sh) : f96_zero();
            f96 x0 = sc->PT[k * kDim + k];
            s_alpha = (x0.c0 >= 0.0f) ? f96_neg(norm) : norm;
        }
        __syncthreads();

        if (tid >= k && tid < kPrepRows) {
            s_v[tid] = (tid == k) ? f96_sub(sc->PT[k * kDim + k], s_alpha) : sc->PT[tid * kDim + k];
        }
        __syncthreads();

        f96 vk_s = (tid >= k && tid < kPrepRows) ? f96_ldexp(s_v[tid], sh) : f96_zero();
        f96 vn2_s = block_reduce_sum_f96(f96_mul(vk_s, vk_s), s_red96, tid);
        if (tid == 0) {
            s_beta = (vn2_s.c0 > 0.0f) ? f96_div(f96_from_f(2.0f), vn2_s) : f96_zero();
            // Note: s_beta uses scaled v (vk_s), so we store vk_s into s_v!
        }
        __syncthreads();
        if (tid >= k && tid < kPrepRows) s_v[tid] = vk_s;
        __syncthreads();

        // Parallel column update: thread tid updates column j = tid for all j > k!
        if (tid > k && tid < kDim) {
            f96 dot = f96_zero();
            for (int r = k; r < kPrepRows; ++r) {
                dot = f96_add(dot, f96_mul(s_v[r], sc->PT[r * kDim + tid]));
            }
            f96 sc_j = f96_mul(s_beta, dot);
            for (int r = k; r < kPrepRows; ++r) {
                sc->PT[r * kDim + tid] = f96_sub(sc->PT[r * kDim + tid], f96_mul(sc_j, s_v[r]));
            }
        }
        if (tid == k) {
            sc->PT[k * kDim + k] = s_alpha;
            for (int r = k + 1; r < kPrepRows; ++r) sc->PT[r * kDim + k] = f96_zero();
        }
        __syncthreads();

        // Enforce positive diagonal RP[k, k] > 0
        if (sc->PT[k * kDim + k].c0 < 0.0f) {
            if (tid >= k && tid < kDim) {
                sc->PT[k * kDim + tid] = f96_neg(sc->PT[k * kDim + tid]);
            }
            __syncthreads();
        }
    }

    // Extract L96 = RP^T, and scale initial B96 = 2^32 * L96 so Bn96 = ||B96*||^2 lives in [2^-16, 2^+70]
    // (100% immune to FP32 subnormal underflow across all 4 limbs c0..c3 during Stage-1 LLL!)
    if (tid < kDim) {
        for (int i = 0; i < kDim; ++i) {
            f96 val = (tid <= i) ? sc->PT[tid * kDim + i] : f96_zero();
            sc->L96[i * kDim + tid] = val;
            sc->B96[i * kDim + tid] = f96_ldexp(val, 32);
            sc->U128[i * kDim + tid] = (i == tid) ? i128_from_i64(1) : i128_zero();
        }
    }
    __syncthreads();

    // 4. Column-parallel Stage-1 LLL (delta = 0.75) in f96 + i128 U128!
    gpu_compute_gso_f96(sc, s_red96, tid, 0);

    __shared__ int s_k1;
    __shared__ int s_ctr1;
    __shared__ int s_next_j1;
    __shared__ int64_t s_q1;
    __shared__ f96 s_qf96;
    __shared__ int s_do_swap1;

    if (tid == 0) { s_k1 = 1; s_ctr1 = 0; }
    __syncthreads();

    int guard1 = 0;
    while (s_k1 < kDim && ++guard1 < 40000) {
        int k = s_k1;
        int cur_j = k;
        while (cur_j > 0) {
            if (tid == 0) s_next_j1 = -1;
            __syncthreads();
            if (tid < cur_j && fabsf(sc->mu96[k * kDim + tid].c0) > 0.5f) {
                atomicMax(&s_next_j1, tid);
            }
            __syncthreads();
            int j = s_next_j1;
            if (j < 0) break;

            if (tid == 0) {
                f96 mkj = sc->mu96[k * kDim + j];
                s_q1 = f96_rint_i64(mkj, s_qf96);
            }
            __syncthreads();
            int64_t q = s_q1;
            if (q != 0) {
                f96 qf = s_qf96;
                if (tid < kDim) {
                    sc->B96[k * kDim + tid] = f96_sub(sc->B96[k * kDim + tid], f96_mul(qf, sc->B96[j * kDim + tid]));
                    sc->U128[k * kDim + tid] = i128_sub(sc->U128[k * kDim + tid], i128_mul_i64(sc->U128[j * kDim + tid], q));
                    if (tid < j) {
                        sc->mu96[k * kDim + tid] = f96_sub(sc->mu96[k * kDim + tid], f96_mul(qf, sc->mu96[j * kDim + tid]));
                    } else if (tid == j) {
                        sc->mu96[k * kDim + j] = f96_sub(sc->mu96[k * kDim + j], qf);
                    }
                }
                __syncthreads();
            }
            cur_j = j;
        }

        if (tid == 0) {
            f96 mk = sc->mu96[k * kDim + (k - 1)];
            f96 bkm1 = sc->Bn96[k - 1];
            f96 bk = sc->Bn96[k];
            f96 lhs = f96_add(bk, f96_mul(f96_mul(mk, mk), bkm1));
            f96 rhs = f96_mul_f(bkm1, 0.75f);
            s_do_swap1 = (f96_sub(lhs, rhs).c0 < 0.0f) ? 1 : 0;
        }
        __syncthreads();

        if (s_do_swap1) {
            f96 mk = sc->mu96[k * kDim + (k - 1)];
            f96 old_Bkm1 = sc->Bn96[k - 1];
            f96 bk = sc->Bn96[k];
            f96 new_Bkm1 = f96_add(bk, f96_mul(f96_mul(mk, mk), old_Bkm1));
            f96 ratio = f96_div(old_Bkm1, new_Bkm1);
            f96 new_mu = f96_mul(mk, ratio);
            f96 new_Bk = f96_mul(bk, ratio);

            if (tid < kDim) {
                f96 tb = sc->B96[k * kDim + tid];
                sc->B96[k * kDim + tid] = sc->B96[(k - 1) * kDim + tid];
                sc->B96[(k - 1) * kDim + tid] = tb;

                i128 tu = sc->U128[k * kDim + tid];
                sc->U128[k * kDim + tid] = sc->U128[(k - 1) * kDim + tid];
                sc->U128[(k - 1) * kDim + tid] = tu;

                if (tid < k - 1) {
                    f96 tm = sc->mu96[k * kDim + tid];
                    sc->mu96[k * kDim + tid] = sc->mu96[(k - 1) * kDim + tid];
                    sc->mu96[(k - 1) * kDim + tid] = tm;
                } else if (tid > k) {
                    f96 tim = sc->mu96[tid * kDim + (k - 1)];
                    f96 tik = sc->mu96[tid * kDim + k];
                    f96 diff = f96_sub(tim, f96_mul(mk, tik));
                    sc->mu96[tid * kDim + (k - 1)] = f96_add(tik, f96_mul(new_mu, diff));
                    sc->mu96[tid * kDim + k] = diff;
                }
            }
            if (tid == 0) {
                sc->Bn96[k - 1] = new_Bkm1;
                sc->Bn96[k] = new_Bk;
                sc->mu96[k * kDim + (k - 1)] = new_mu;
                s_ctr1 += 1;
                s_k1 = max(k - 1, 1);
            }
            __syncthreads();
            if (s_ctr1 >= 256) {
                gpu_compute_gso_f96(sc, s_red96, tid, 0);
                if (tid == 0) s_ctr1 = 0;
                __syncthreads();
            }
        } else {
            if (tid == 0) s_k1 = k + 1;
            __syncthreads();
        }
    }

    // 5. Stage-2 LLL (delta = 0.99) in f72 (undoing the 2^32 Stage-1 pre-scale!)
    f72* s_red72 = reinterpret_cast<f72*>(s_red96);
    if (tid < kDim) {
        for (int i = 0; i < kDim; ++i) sc->B72[i * kDim + tid] = f96_to_f72(f96_ldexp(sc->B96[i * kDim + tid], -32));
    }
    __syncthreads();
    gpu_compute_gso_f72(sc, s_red72, tid, 0);
    gpu_run_lll_f72(sc, s_red72, tid, 0, kDim, 0.99f);

    // 6. 128-Thread Parallel-Subtree Schnorr-Euchner BKZ-24!
    __shared__ float  s_mu_sub[24][24];
    __shared__ float  s_bn2_sub[24];
    __shared__ float  s_prune_sub[24];
    __shared__ int8_t s_win_v[24];
    __shared__ int    s_bkz_changed;
    __shared__ int    s_apply_pos;
    __shared__ int    s_lll_end;

    if (bkz_beta >= 10 && bkz_tours > 0) {
        int beta_use = min(24, bkz_beta);
        gpu_compute_gso_f72(sc, s_red72, tid, 0);

        for (int tour = 0; tour < bkz_tours; ++tour) {
            if (tid == 0) s_bkz_changed = 0;
            __syncthreads();

            for (int kappa = 0; kappa < kDim - 1; ++kappa) {
                int b = min(beta_use, kDim - kappa);
                if (b < 2) break;

                if (tid < 24) {
                    s_bn2_sub[tid] = (tid < b) ? (sc->Bn72[kappa + tid].hi + sc->Bn72[kappa + tid].mid) : 0.0f;
                    if (b >= 20 && tid < b) {
                        float frac = static_cast<float>(b - tid) / static_cast<float>(b);
                        s_prune_sub[tid] = fminf(1.0f, 0.30f + 0.85f * frac);
                    } else {
                        s_prune_sub[tid] = 1.0f;
                    }
                    for (int j = 0; j < 24; ++j) {
                        s_mu_sub[tid][j] = (tid < b && j < tid)
                            ? (sc->mu72[(kappa + tid) * kDim + (kappa + j)].hi + sc->mu72[(kappa + tid) * kDim + (kappa + j)].mid)
                            : 0.0f;
                    }
                }
                __syncthreads();

                if (gpu_parallel_bkz_enum(s_mu_sub, s_bn2_sub, s_prune_sub, b, tid, s_win_v)) {
                    if (tid == 0) {
                        bool trivial = (abs(static_cast<int>(s_win_v[0])) == 1);
                        for (int i = 1; i < b && trivial; ++i) if (s_win_v[i] != 0) trivial = false;
                        int unit_idx = -1, last_nz = 0;
                        for (int i = 0; i < b; ++i) {
                            if (s_win_v[i] != 0) last_nz = i;
                            if (abs(static_cast<int>(s_win_v[i])) == 1) unit_idx = i;
                        }
                        if (trivial || unit_idx < 0) {
                            s_apply_pos = -1;
                        } else {
                            s_apply_pos = kappa + unit_idx;
                            s_lll_end = min(kDim, kappa + max(unit_idx, last_nz) + 2);
                            s_bkz_changed += 1;
                        }
                    }
                    __syncthreads();

                    if (s_apply_pos >= 0) {
                        if (tid < kDim) {
                            f72 nb{0.0f, 0.0f, 0.0f};
                            i128 nu = i128_zero();
                            for (int i = 0; i < b; ++i) {
                                int vi = static_cast<int>(s_win_v[i]);
                                if (vi == 0) continue;
                                nb = f72_add(nb, f72_mul_f(sc->B72[(kappa + i) * kDim + tid], static_cast<float>(vi)));
                                nu = i128_add(nu, i128_mul_i64(sc->U128[(kappa + i) * kDim + tid], static_cast<int64_t>(vi)));
                            }
                            int pos = s_apply_pos;
                            for (int r = pos; r > kappa; --r) {
                                sc->B72[r * kDim + tid] = sc->B72[(r - 1) * kDim + tid];
                                sc->U128[r * kDim + tid] = sc->U128[(r - 1) * kDim + tid];
                            }
                            sc->B72[kappa * kDim + tid] = nb;
                            sc->U128[kappa * kDim + tid] = nu;
                        }
                        __syncthreads();
                        // Subspace-invariant partial GSO on [kappa, s_lll_end) ONLY (Bs72/Bn72 for >= s_lll_end are invariant!)
                        int lll_end = s_lll_end;
                        gpu_compute_gso_f72(sc, s_red72, tid, kappa, lll_end);
                        gpu_run_lll_f72(sc, s_red72, tid, kappa, lll_end, 0.99f);
                        gpu_compute_gso_f72(sc, s_red72, tid, kappa, lll_end);

                        // Row-parallel tail mu72 update: 1 thread per row i >= lll_end, zero inner barriers!
                        if (tid >= lll_end && tid < kDim) {
                            const int row_i = tid;
                            for (int j = kappa; j < lll_end; ++j) {
                                f72 bnj = sc->Bn72[j];
                                f72 dot{0.0f, 0.0f, 0.0f};
                                if (bnj.hi > 0.0f) {
                                    for (int c = 0; c < kDim; ++c) {
                                        dot = f72_add(dot, f72_mul(sc->B72[row_i * kDim + c], sc->Bs72[j * kDim + c]));
                                    }
                                    sc->mu72[row_i * kDim + j] = f72_div(dot, bnj);
                                } else {
                                    sc->mu72[row_i * kDim + j] = {0.0f, 0.0f, 0.0f};
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            if (s_bkz_changed == 0) break;
        }
    }

    // 7. Exact f96 reconstruction: B96 = U128 * L96, GSO -> R_f32, gh_radii, U_i64, UF_f72!
    if (tid < kDim) {
        int j = tid;
        for (int i = 0; i < kDim; ++i) {
            f96 sum = f96_zero();
            for (int c = j; c < kDim; ++c) {
                i128 u = sc->U128[i * kDim + c];
                if (u.lo != 0ULL || u.hi != 0LL) {
                    sum = f96_add(sum, f96_mul(i128_to_f96(u), sc->L96[c * kDim + j]));
                }
            }
            sc->B96[i * kDim + j] = sum;
        }
    }
    __syncthreads();

    gpu_compute_gso_f96(sc, s_red96, tid, 0);

    __shared__ float s_bnorm[kDim];
    __shared__ int   s_u_ovf;
    if (tid == 0) s_u_ovf = 0;
    if (tid < kDim) {
        f96 bn = f96_sqrt(sc->Bn96[tid]);
        s_bnorm[tid] = bn.c0 + bn.c1;
    }
    __syncthreads();

    // Write R_f32, U_i64, and check int64 overflow
    if (tid < kDim) {
        int j = tid;
        float bnj = s_bnorm[j];
        for (int i = 0; i < kDim; ++i) {
            out->R_f32[i * kDim + j] = (j <= i) ? ((sc->mu96[i * kDim + j].c0 + sc->mu96[i * kDim + j].c1) * bnj) : 0.0f;

            i128 u = sc->U128[i * kDim + j];
            bool neg = (u.hi < 0);
            i128 ua = neg ? i128_neg(u) : u;
            // Must fit comfortably in int64 / 1000 so 80 * 32000 * U_ij cannot overflow int64 in mono kernel!
            if (ua.hi != 0LL || ua.lo > (static_cast<uint64_t>(INT64_MAX) / 1000ULL)) {
                atomicExch(&s_u_ovf, 1);
            }
            int64_t u64 = neg ? -static_cast<int64_t>(ua.lo) : static_cast<int64_t>(ua.lo);
            out->U_i64[i * kDim + j] = u64;
        }

        // Row i = tid of UF_f72 = U128[i, :] * fit96[:, p] in exact 96-bit f96 -> 3-limb f72!
        int i = tid;
        for (int p = 0; p < kParams; ++p) {
            f96 sum = f96_zero();
            for (int c = 0; c < kDim; ++c) {
                i128 u = sc->U128[i * kDim + c];
                if (u.lo != 0ULL || u.hi != 0LL) {
                    sum = f96_add(sum, f96_mul(i128_to_f96(u), sc->fit96[c * kParams + p]));
                }
            }
            out->UF_f72[i * kParams + p] = f96_to_f72(sum);
        }
    }
    __syncthreads();

    if (tid == 0) {
        out->u_overflow = s_u_ovf;
        float log_det_tail = 0.0f;
        for (int l = kDim - 1; l >= 0; --l) {
            log_det_tail += logf(fmaxf(1e-30f, s_bnorm[l]));
            int dim_l = kDim - l;
            float det_1_d = expf(log_det_tail / static_cast<float>(dim_l));
            out->gh_radii[l] = d_gh_pref[dim_l] * det_1_d;
        }
    }
}

} // namespace fermilattice
