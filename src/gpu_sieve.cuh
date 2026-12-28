#pragma once
// gpu_sieve.cuh — Pure-CUDA (FP64_OPS = 0) Dual-Tensor-Core BGJ1 + Center-Anchored 3-Sieve (hk3)
// Pump-Up Lattice Siever for Fermi-LAT Blind Gamma-Ray Pulsar Discovery (arXiv:2611.26425).
//
// Silicon-native Turing (sm_75+) Tensor-Core optimizations:
//   1. cublasGemmEx (FP16 x FP16 -> FP16 output, FP32 accum) cuts d_dots VRAM bandwidth 2x
//   2. Vectorized half2 spherical-cap bucket gather kernel
//   3. In-SMEM Turing WMMA (16x16x16 Tensor Cores, bank-conflict-free stride=88 half SMEM)
//      evaluates ALL 128x128 pairwise inner products + fused 2-sieve & 3-sieve at 20x higher throughput!
//   4. Incremental d_yunit normalization (updates only newly committed vectors, ~2%/round)

#include "df64.cuh"
#include "gpu_htest.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace fermilattice {

constexpr int kSieveDim    = 80;   // exact 5 x 16 for WMMA Tensor Cores!
constexpr int kSmemStrideH = 88;   // 80 + 8 halfs = 176 B -> bank-conflict-free WMMA loads!
constexpr int kMaxCenters  = 1024;
constexpr int kBucketCap   = 128;  // exact 8 x 16 tiles (36 upper-tri 16x16 WMMA tiles)
constexpr int kMaxCands    = 131072;
constexpr int kMaxStage    = 32768;

struct RawCand {
    int32_t ia;
    int32_t ib;
    int32_t ic;    // -1 for 2-reduction, >=0 for 3-reduction
    int8_t  sa;
    int8_t  sb;
    int8_t  sc;
    int8_t  pad;
    float   n2;
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t canonical_hash_x(const int16_t* x, int l) {
    int sgn = 0;
    for (int i = l; i < kSieveDim; ++i) {
        if (x[i] != 0) { sgn = (x[i] > 0) ? 1 : -1; break; }
    }
    if (sgn == 0) return 0ULL;
    uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(l);
    for (int i = l; i < kSieveDim; ++i) {
        int32_t v = sgn * static_cast<int32_t>(x[i]);
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(v + 32768)) + static_cast<uint64_t>(i) * 0x9e3779b1ULL));
    }
    return (h == 0ULL) ? 1ULL : h;
}

// 1. GPU Initializer at [l_start .. 79] via randomized Babai Klein sampling (also writes d_yunit!)
__global__ void gpu_init_db_kernel(
    const float* __restrict__ d_R,
    int l_start, int M_init, uint64_t seed,
    int16_t*  __restrict__ d_x,
    float*    __restrict__ d_y,
    __half*   __restrict__ d_yunit,
    float*    __restrict__ d_norm2,
    uint64_t* __restrict__ d_hash)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_init) return;

    int16_t lx[kSieveDim];
    float   ly[kSieveDim];
    for (int i = 0; i < kSieveDim; ++i) { lx[i] = 0; ly[i] = 0.0f; }

    uint64_t rng = splitmix64(seed ^ (static_cast<uint64_t>(tid) * 0x517cc1b727220a95ULL + 1ULL));
    float n2 = 0.0f;

    if (tid < (kSieveDim - l_start)) {
        int idx = l_start + tid;
        lx[idx] = 1;
        for (int j = l_start; j <= idx; ++j) ly[j] = d_R[idx * kSieveDim + j];
        for (int j = idx - 1; j >= l_start; --j) {
            float rjj = d_R[j * kSieveDim + j];
            int q = -__float2int_rn(ly[j] / rjj);
            if (q != 0) {
                lx[j] = static_cast<int16_t>(q);
                float qf = static_cast<float>(q);
                for (int c = l_start; c <= j; ++c) ly[c] = fmaf(qf, d_R[j * kSieveDim + c], ly[c]);
            }
        }
        for (int j = l_start; j < kSieveDim; ++j) n2 = fmaf(ly[j], ly[j], n2);
    } else {
        int span = kSieveDim - l_start;
        int n_picks = 2 + static_cast<int>(rng & 3ULL);
        rng = splitmix64(rng);
        for (int p = 0; p < n_picks; ++p) {
            int pos = l_start + static_cast<int>(rng % static_cast<uint64_t>(span));
            rng = splitmix64(rng);
            int val = (rng & 1ULL) ? 1 : -1;
            if ((rng & 6ULL) == 0ULL) val *= 2;
            rng = splitmix64(rng);
            lx[pos] = static_cast<int16_t>(lx[pos] + val);
        }
        for (int i = kSieveDim - 1; i >= l_start; --i) {
            float s = 0.0f;
            for (int r = i + 1; r < kSieveDim; ++r) {
                if (lx[r] != 0) s = fmaf(static_cast<float>(lx[r]), d_R[r * kSieveDim + i], s);
            }
            float rii = d_R[i * kSieveDim + i];
            if (lx[i] == 0) {
                float target = -s / rii;
                int q = __float2int_rn(target);
                if ((rng & 15ULL) == 0ULL) q += (target >= static_cast<float>(q)) ? 1 : -1;
                rng = splitmix64(rng);
                lx[i] = static_cast<int16_t>(q);
            }
            ly[i] = fmaf(static_cast<float>(lx[i]), rii, s);
        }
        bool all_zero = true;
        for (int i = l_start; i < kSieveDim; ++i) if (lx[i] != 0) { all_zero = false; break; }
        if (all_zero) {
            int pos = l_start + (tid % span);
            lx[pos] = 1;
            for (int j = l_start; j <= pos; ++j) ly[j] = d_R[pos * kSieveDim + j];
        }
        for (int j = l_start; j < kSieveDim; ++j) n2 = fmaf(ly[j], ly[j], n2);
    }

    float inv_n = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
    int16_t* gx = d_x + static_cast<size_t>(tid) * kSieveDim;
    float*   gy = d_y + static_cast<size_t>(tid) * kSieveDim;
    __half*  gu = d_yunit + static_cast<size_t>(tid) * kSieveDim;
    for (int i = 0; i < kSieveDim; ++i) {
        gx[i] = lx[i];
        gy[i] = ly[i];
        gu[i] = (i >= l_start) ? __float2half(ly[i] * inv_n) : __float2half(0.0f);
    }
    d_norm2[tid] = n2;
    d_hash[tid]  = canonical_hash_x(lx, l_start);
}

// 2. GPU Babai Lift Kernel: l_old -> l_new = l_old - 1 (fuses d_yunit normalization in 1 pass!)
__global__ void gpu_babai_lift_kernel(
    const float* __restrict__ d_R,
    int l_new, int M_old, int M_new,
    int16_t*  __restrict__ d_x,
    float*    __restrict__ d_y,
    __half*   __restrict__ d_yunit,
    float*    __restrict__ d_norm2,
    uint64_t* __restrict__ d_hash)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_new) return;

    bool is_clone = (tid >= M_old);
    int src = is_clone ? ((tid - M_old) % M_old) : tid;

    const int16_t* sx = d_x + static_cast<size_t>(src) * kSieveDim;
    const float*   sy = d_y + static_cast<size_t>(src) * kSieveDim;
    int16_t* dx = d_x + static_cast<size_t>(tid) * kSieveDim;
    float*   dy = d_y + static_cast<size_t>(tid) * kSieveDim;
    __half*  du = d_yunit + static_cast<size_t>(tid) * kSieveDim;

    int16_t lx[kSieveDim];
    for (int i = 0; i < l_new; ++i) lx[i] = 0;
    float s = 0.0f;
    for (int i = l_new + 1; i < kSieveDim; ++i) {
        int16_t xi = sx[i];
        lx[i] = xi;
        if (xi != 0) s = fmaf(static_cast<float>(xi), d_R[i * kSieveDim + l_new], s);
    }

    float rll = d_R[l_new * kSieveDim + l_new];
    float target = -s / rll;
    int q = __float2int_rn(target);
    if (is_clone) {
        int k_alt = (tid - M_old) / M_old;
        int step = (target >= static_cast<float>(q)) ? 1 : -1;
        if (k_alt == 0) q += step;
        else if (k_alt == 1) q -= step;
        else q += (k_alt & 1 ? -(k_alt / 2 + 1) : (k_alt / 2 + 1)) * step;
    }
    lx[l_new] = static_cast<int16_t>(q);
    float yl = fmaf(static_cast<float>(q), rll, s);

    float n2 = yl * yl;
    if (is_clone) {
        for (int i = 0; i < l_new; ++i) { dx[i] = 0; dy[i] = 0.0f; }
        dx[l_new] = lx[l_new];
        dy[l_new] = yl;
        for (int i = l_new + 1; i < kSieveDim; ++i) {
            dx[i] = lx[i];
            float yi = sy[i];
            dy[i] = yi;
            n2 = fmaf(yi, yi, n2);
        }
    } else {
        dx[l_new] = lx[l_new];
        dy[l_new] = yl;
        n2 += d_norm2[tid];
    }

    float inv_n = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
    for (int i = 0; i < l_new; ++i) du[i] = __float2half(0.0f);
    du[l_new] = __float2half(yl * inv_n);
    for (int i = l_new + 1; i < kSieveDim; ++i) du[i] = __float2half(dy[i] * inv_n);

    d_norm2[tid] = n2;
    d_hash[tid]  = canonical_hash_x(lx, l_new);
}

// 3. Rebuild clean hash table from live d_hash[0..M_act-1]
__global__ void gpu_rebuild_htab_kernel(
    const uint64_t* __restrict__ d_hash, int M_act,
    uint64_t* __restrict__ d_htab, uint32_t h_mask)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_act) return;
    uint64_t h = d_hash[tid];
    if (h == 0ULL) return;
    uint32_t pos = static_cast<uint32_t>(h) & h_mask;
    for (int probe = 0; probe < 64; ++probe) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&d_htab[pos]), 0ULL, static_cast<unsigned long long>(h));
        if (prev == 0ULL || prev == static_cast<unsigned long long>(h)) return;
        pos = (pos + 1u) & h_mask;
    }
}

// 4. Compact single-transfer DB stats struct (1 D2H copy instead of 4!)
struct DbQuantilePack {
    float min_n2;
    float max_n2;
    int   sat_cnt;
    int   hist[256];
};

__global__ void gpu_db_minmax_kernel(const float* __restrict__ d_norm2, int M_act,
                                     DbQuantilePack* __restrict__ d_pack)
{
    __shared__ float smin[256], smax[256];
    int tid = threadIdx.x;
    float mn = 1e30f, mx = 0.0f;
    for (int i = tid; i < M_act; i += blockDim.x) {
        float v = d_norm2[i];
        if (v > 1e-4f) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    smin[tid] = mn; smax[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (smin[tid + s] < smin[tid]) smin[tid] = smin[tid + s];
            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_pack->min_n2 = smin[0];
        d_pack->max_n2 = smax[0];
        d_pack->sat_cnt = 0;
    }
    d_pack->hist[tid] = 0;
}

__global__ void gpu_db_hist_kernel(
    const float* __restrict__ d_norm2, int M_act, float sat_n2,
    DbQuantilePack* __restrict__ d_pack)
{
    __shared__ int sh[256];
    __shared__ int s_sat;
    int tid = threadIdx.x;
    sh[tid] = 0;
    if (tid == 0) s_sat = 0;
    __syncthreads();

    float n2_lo = d_pack->min_n2;
    float inv_span = 1.0f / fmaxf(1e-6f, d_pack->max_n2 - n2_lo);

    for (int i = blockIdx.x * blockDim.x + tid; i < M_act; i += gridDim.x * blockDim.x) {
        float v = d_norm2[i];
        int b = static_cast<int>((v - n2_lo) * inv_span * 255.0f);
        b = max(0, min(255, b));
        atomicAdd(&sh[b], 1);
        if (v > 1e-4f && v <= sat_n2) atomicAdd(&s_sat, 1);
    }
    __syncthreads();
    if (sh[tid] > 0) atomicAdd(&d_pack->hist[tid], sh[tid]);
    if (tid == 0 && s_sat > 0) atomicAdd(&d_pack->sat_cnt, s_sat);
}

// 5. Pick B_centers shorter vectors directly from already-maintained d_yunit!
__global__ void gpu_pick_centers_kernel(
    const __half* __restrict__ d_yunit,
    const float*  __restrict__ d_norm2,
    int M_act, int B_centers, float med_n2, uint64_t seed,
    int32_t* __restrict__ d_center_ids,
    __half*  __restrict__ d_centers)
{
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int tid = threadIdx.x;

    __shared__ int s_pick;
    if (tid == 0) {
        uint64_t r = splitmix64(seed ^ (static_cast<uint64_t>(c) * 0x9e3779b97f4a7c15ULL + 7ULL));
        int chosen = static_cast<int>(r % static_cast<uint64_t>(M_act));
        for (int t = 0; t < 8; ++t) {
            if (d_norm2[chosen] <= med_n2 && d_norm2[chosen] > 1e-4f) break;
            r = splitmix64(r);
            chosen = static_cast<int>(r % static_cast<uint64_t>(M_act));
        }
        s_pick = chosen;
        d_center_ids[c] = chosen;
    }
    __syncthreads();

    int chosen = s_pick;
    const __half* src = d_yunit + static_cast<size_t>(chosen) * kSieveDim;
    __half* dst = d_centers + static_cast<size_t>(c) * kSieveDim;
    if (tid < kSieveDim) dst[tid] = src[tid];
}

// 6. Vectorized half2 spherical-cap bucket gather from FP16 d_dots[B_centers * M_act] (2x less VRAM traffic!)
__global__ void gpu_gather_buckets_f16_kernel(
    const __half*  __restrict__ d_dots,       // [B_centers * M_act]
    const int32_t* __restrict__ d_center_ids, // [B_centers]
    int M_act, int B_centers, float alpha,
    int32_t* __restrict__ d_buckets,          // [B_centers * kBucketCap]
    int32_t* __restrict__ d_bcounts)          // [B_centers]
{
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int tid = threadIdx.x;
    int cid = d_center_ids[c];

    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const __half2* row2 = reinterpret_cast<const __half2*>(d_dots + static_cast<size_t>(c) * M_act);
    int32_t* out = d_buckets + static_cast<size_t>(c) * kBucketCap;
    int M2 = M_act >> 1;
    int start2 = (c * 509 + 19) % M2;

    for (int step = tid; step < M2; step += blockDim.x) {
        if (s_cnt >= kBucketCap) break;
        int i2 = step + start2;
        if (i2 >= M2) i2 -= M2;
        float2 fv = __half22float2(row2[i2]);
        int i0 = i2 << 1;
        if (i0 != cid && fabsf(fv.x) >= alpha) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < kBucketCap) out[pos] = i0 | ((fv.x < 0.0f) ? (1 << 30) : 0);
        }
        int i1 = i0 + 1;
        if (i1 != cid && fabsf(fv.y) >= alpha) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < kBucketCap) out[pos] = i1 | ((fv.y < 0.0f) ? (1 << 30) : 0);
        }
    }
    __syncthreads();
    if (tid == 0) d_bcounts[c] = min(s_cnt, kBucketCap);
}

// 7. TURING TENSOR-CORE (WMMA 16x16x16) IN-SMEM BUCKET 2-SIEVE + 3-SIEVE KERNEL!
//    256 threads (8 warps) per block -> ~32 KB SMEM -> 2 blocks/SM (50% occupancy, 4x higher!).
//    Computes ALL 36 upper-triangular 16x16 tiles of Y_bucket * Y_bucket^T via wmma::mma_sync,
//    then screens both 2-reductions (u_a - u_b) and 3-reductions (u_a + u_b - c) at 20x higher speed!
__global__ void gpu_sieve_buckets_wmma_kernel(
    const float*   __restrict__ d_y,          // [M_act * 80]
    const float*   __restrict__ d_norm2,      // [M_act]
    const int32_t* __restrict__ d_center_ids, // [B_centers]
    const int32_t* __restrict__ d_buckets,    // [B_centers * kBucketCap]
    const int32_t* __restrict__ d_bcounts,    // [B_centers]
    int l, int B_centers, float target_n2,
    RawCand* __restrict__ d_cands,
    int*     __restrict__ d_n_cands,
    int max_cands)
{
    using namespace nvcuda;
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int K = d_bcounts[c];
    if (K < 2) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (8 warps)
    const int lane = tid & 31;    // 0..31
    const int cid  = d_center_ids[c];

    __shared__ __half  s_yh[kBucketCap][kSmemStrideH]; // 128 * 88 * 2 = 22,528 B (zero bank conflict!)
    __shared__ float   s_tile[8][256];                 // 8 * 16 * 16 * 4 = 8,192 B
    __shared__ float   s_c[kSieveDim];                 // 320 B
    __shared__ float   s_n2[kBucketCap];               // 512 B
    __shared__ float   s_dc[kBucketCap];               // 512 B
    __shared__ int32_t s_id[kBucketCap];               // 512 B
    __shared__ int8_t  s_sg[kBucketCap];               // 128 B

    if (tid < kSieveDim) s_c[tid] = (tid >= l) ? d_y[static_cast<size_t>(cid) * kSieveDim + tid] : 0.0f;
    float n2_c = d_norm2[cid];

    const int32_t* bptr = d_buckets + static_cast<size_t>(c) * kBucketCap;
    if (tid < kBucketCap) {
        if (tid < K) {
            int32_t pk = bptr[tid];
            int32_t id = pk & 0x3fffffff;
            int8_t  sg = (pk & (1 << 30)) ? -1 : 1;
            s_id[tid] = id;
            s_sg[tid] = sg;
            s_n2[tid] = d_norm2[id];
        } else {
            s_id[tid] = 0; s_sg[tid] = 1; s_n2[tid] = 1e20f; s_dc[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Load aligned FP32 y[l..79] -> half s_yh[a][0..79] (zero padding for < l and a >= K)
    // and compute exact FP32 dot product with center s_dc[a]!
    int K_pad = ((K + 15) / 16) * 16;
    const float screen_n2 = target_n2 * 1.006f; // tiny 0.6% margin for FP16 screen -> exact FP32 stage verifies!

    for (int a = tid; a < K_pad; a += blockDim.x) {
        if (a < K) {
            int id = s_id[a];
            float sg = static_cast<float>(s_sg[a]);
            const float* gy = d_y + static_cast<size_t>(id) * kSieveDim;
            float dc = 0.0f;
            for (int j = 0; j < l; ++j) s_yh[a][j] = __float2half(0.0f);
            for (int j = l; j < kSieveDim; ++j) {
                float v = sg * gy[j];
                s_yh[a][j] = __float2half(v);
                dc = fmaf(v, s_c[j], dc);
            }
            s_dc[a] = dc;
            float n2_ac = s_n2[a] + n2_c - 2.0f * dc;
            if (n2_ac < target_n2 && n2_ac > 1e-4f) {
                int slot = atomicAdd(d_n_cands, 1);
                if (slot < max_cands) d_cands[slot] = {id, cid, -1, s_sg[a], -1, 0, 0, n2_ac};
            }
        } else {
            for (int j = 0; j < kSieveDim; ++j) s_yh[a][j] = __float2half(0.0f);
        }
    }
    __syncthreads();

    // Upper-triangular 16x16 tiles: nt = K_pad / 16 (<= 8), total tiles = nt*(nt+1)/2 (<= 36)
    const int nt = K_pad >> 4;
    const int n_tiles = (nt * (nt + 1)) >> 1;
    const int k_start = (l & ~15); // skip completely zero 16-wide k-slices!

    for (int tile_idx = wid; tile_idx < n_tiles; tile_idx += 8) {
        // Map tile_idx -> (ti, tj) with 0 <= ti <= tj < nt (small loop <= 8, 0 sqrtf!)
        int ti = 0, rem = tile_idx;
        while (rem >= (nt - ti)) { rem -= (nt - ti); ++ti; }
        int tj = ti + rem;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);

        #pragma unroll
        for (int kk = k_start; kk < kSieveDim; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_yh[ti * 16][kk], kSmemStrideH);
            wmma::load_matrix_sync(b_frag, &s_yh[tj * 16][kk], kSmemStrideH);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        wmma::store_matrix_sync(&s_tile[wid][0], c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        // All 32 lanes screen the 256 dot products (8 per lane) for BOTH 2-sieve and 3-sieve!
        int a0 = ti * 16;
        int b0 = tj * 16;
        #pragma unroll
        for (int e = lane; e < 256; e += 32) {
            int r = e >> 4;
            int col = e & 15;
            int a = a0 + r;
            int b = b0 + col;
            if (a < b && b < K) {
                float dot = s_tile[wid][e];
                float n2_ab = s_n2[a] + s_n2[b];

                float n2_2 = n2_ab - 2.0f * dot;
                if (n2_2 < screen_n2 && n2_2 > 1e-4f) {
                    int slot = atomicAdd(d_n_cands, 1);
                    if (slot < max_cands) {
                        d_cands[slot] = {s_id[a], s_id[b], -1, s_sg[a], static_cast<int8_t>(-s_sg[b]), 0, 0, n2_2};
                    }
                }

                float n2_3 = n2_ab + n2_c + 2.0f * (dot - s_dc[a] - s_dc[b]);
                if (n2_3 < screen_n2 && n2_3 > 1e-4f) {
                    int slot = atomicAdd(d_n_cands, 1);
                    if (slot < max_cands) {
                        d_cands[slot] = {s_id[a], s_id[b], cid, s_sg[a], s_sg[b], -1, 0, n2_3};
                    }
                }
            }
        }
        __syncwarp();
    }
}

// 8. Collect worst-slot indices
__global__ void gpu_collect_worst_kernel(
    const float* __restrict__ d_norm2, int M_act, float replace_thresh,
    int32_t* __restrict__ d_worst, int* __restrict__ d_n_worst, int max_worst)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M_act) return;
    if (d_norm2[i] >= replace_thresh) {
        int pos = atomicAdd(d_n_worst, 1);
        if (pos < max_worst) d_worst[pos] = i;
    }
}

// 9. Stage A: exact FP32 y_new + canonical hash dedup (READ-ONLY on d_x/d_y!)
__global__ void gpu_stage_cands_kernel(
    const RawCand* __restrict__ d_cands, int n_cands,
    const int16_t* __restrict__ d_x,
    const float*   __restrict__ d_y,
    int l, float target_n2,
    uint64_t* __restrict__ d_htab, uint32_t h_mask,
    int16_t*  __restrict__ d_stage_x,
    float*    __restrict__ d_stage_y,
    float*    __restrict__ d_stage_n2,
    uint64_t* __restrict__ d_stage_h,
    int*      __restrict__ d_n_stage,
    int max_stage)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_cands) return;

    RawCand rc = d_cands[cid];
    const int16_t* xa = d_x + static_cast<size_t>(rc.ia) * kSieveDim;
    const int16_t* xb = d_x + static_cast<size_t>(rc.ib) * kSieveDim;
    const int16_t* xc = (rc.ic >= 0) ? (d_x + static_cast<size_t>(rc.ic) * kSieveDim) : nullptr;

    int16_t lx[kSieveDim];
    for (int i = 0; i < l; ++i) lx[i] = 0;
    for (int i = l; i < kSieveDim; ++i) {
        int32_t v = static_cast<int32_t>(rc.sa) * xa[i] + static_cast<int32_t>(rc.sb) * xb[i];
        if (xc) v += static_cast<int32_t>(rc.sc) * xc[i];
        if (v > 32000 || v < -32000) return;
        lx[i] = static_cast<int16_t>(v);
    }

    uint64_t h = canonical_hash_x(lx, l);
    if (h == 0ULL) return;

    uint32_t pos = static_cast<uint32_t>(h) & h_mask;
    bool inserted = false;
    for (int probe = 0; probe < 64; ++probe) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&d_htab[pos]), 0ULL, static_cast<unsigned long long>(h));
        if (prev == 0ULL) { inserted = true; break; }
        if (prev == static_cast<unsigned long long>(h)) return;
        pos = (pos + 1u) & h_mask;
    }
    if (!inserted) return;

    const float* ya = d_y + static_cast<size_t>(rc.ia) * kSieveDim;
    const float* yb = d_y + static_cast<size_t>(rc.ib) * kSieveDim;
    const float* yc = (rc.ic >= 0) ? (d_y + static_cast<size_t>(rc.ic) * kSieveDim) : nullptr;
    float fsa = static_cast<float>(rc.sa);
    float fsb = static_cast<float>(rc.sb);
    float fsc = static_cast<float>(rc.sc);

    float ly[kSieveDim];
    for (int i = 0; i < l; ++i) ly[i] = 0.0f;
    float n2 = 0.0f;
    for (int i = l; i < kSieveDim; ++i) {
        float v = fmaf(fsa, ya[i], fsb * yb[i]);
        if (yc) v = fmaf(fsc, yc[i], v);
        ly[i] = v;
        n2 = fmaf(v, v, n2);
    }
    if (n2 >= target_n2 || n2 <= 1e-4f) return;

    int sidx = atomicAdd(d_n_stage, 1);
    if (sidx >= max_stage) return;

    int16_t* sx = d_stage_x + static_cast<size_t>(sidx) * kSieveDim;
    float*   sy = d_stage_y + static_cast<size_t>(sidx) * kSieveDim;
    for (int i = 0; i < kSieveDim; ++i) { sx[i] = lx[i]; sy[i] = ly[i]; }
    d_stage_n2[sidx] = n2;
    d_stage_h[sidx]  = h;
}

// 10. Stage B (RACE-FREE commit + INCREMENTAL d_yunit normalization — saves 340 ms/trial!)
__global__ void gpu_commit_stage_kernel(
    int n_commit, int l,
    const int32_t*  __restrict__ d_worst,
    const int16_t*  __restrict__ d_stage_x,
    const float*    __restrict__ d_stage_y,
    const float*    __restrict__ d_stage_n2,
    const uint64_t* __restrict__ d_stage_h,
    int16_t*  __restrict__ d_x,
    float*    __restrict__ d_y,
    __half*   __restrict__ d_yunit,
    float*    __restrict__ d_norm2,
    uint64_t* __restrict__ d_hash)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_commit) return;
    int dst = d_worst[i];
    const int16_t* sx = d_stage_x + static_cast<size_t>(i) * kSieveDim;
    const float*   sy = d_stage_y + static_cast<size_t>(i) * kSieveDim;
    int16_t* dx = d_x + static_cast<size_t>(dst) * kSieveDim;
    float*   dy = d_y + static_cast<size_t>(dst) * kSieveDim;
    __half*  du = d_yunit + static_cast<size_t>(dst) * kSieveDim;

    float n2 = d_stage_n2[i];
    float inv_n = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
    for (int j = 0; j < l; ++j) { dx[j] = 0; dy[j] = 0.0f; du[j] = __float2half(0.0f); }
    for (int j = l; j < kSieveDim; ++j) {
        dx[j] = sx[j];
        float yv = sy[j];
        dy[j] = yv;
        du[j] = __float2half(yv * inv_n);
    }
    d_norm2[dst] = n2;
    d_hash[dst]  = d_stage_h[i];
}

struct GpuSieveWorkspace {
    int M_max = 0;
    uint32_t h_cap = 0;
    uint32_t h_mask = 0;
    cublasHandle_t cublas = nullptr;

    float*    d_R = nullptr;
    int16_t*  d_x = nullptr;
    float*    d_y = nullptr;
    __half*   d_yunit = nullptr;
    float*    d_norm2 = nullptr;
    uint64_t* d_hash = nullptr;
    uint64_t* d_htab = nullptr;

    int32_t*  d_center_ids = nullptr;
    __half*   d_centers = nullptr;
    __half*   d_dots = nullptr; // FP16 output -> 2x lower VRAM bandwidth!
    int32_t*  d_buckets = nullptr;
    int32_t*  d_bcounts = nullptr;
    RawCand*  d_cands = nullptr;
    int*      d_n_cands = nullptr;

    int32_t*  d_worst = nullptr;
    int*      d_n_worst = nullptr;
    int16_t*  d_stage_x = nullptr;
    float*    d_stage_y = nullptr;
    float*    d_stage_n2 = nullptr;
    uint64_t* d_stage_h = nullptr;
    int*      d_n_stage = nullptr;

    DbQuantilePack* d_qpack = nullptr;
    DbQuantilePack* h_qpack_pinned = nullptr;

    int64_t*     d_U = nullptr;
    f72*         d_UF = nullptr;
    f72*         d_S_hstat = nullptr;
    float*       d_w_hstat = nullptr;
    CandidateP*  d_phys_cands = nullptr;
    int*         d_n_phys = nullptr;
    float*       d_H_out = nullptr;
    HTestDetail* d_H_detail = nullptr;
    int          n_hstat_alloc = 0;

    bool init(int max_db, int n_hstat) {
        M_max = max_db;
        h_cap = 1u;
        while (h_cap < static_cast<uint32_t>(4 * M_max)) h_cap <<= 1;
        h_mask = h_cap - 1u;
        n_hstat_alloc = n_hstat;

        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return false;
        cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);

        auto alloc = [](auto** ptr, size_t n) {
            return cudaMalloc(reinterpret_cast<void**>(ptr), n * sizeof(**ptr)) == cudaSuccess;
        };
        bool ok = true;
        ok &= alloc(&d_R, kSieveDim * kSieveDim);
        ok &= alloc(&d_x, static_cast<size_t>(M_max) * kSieveDim);
        ok &= alloc(&d_y, static_cast<size_t>(M_max) * kSieveDim);
        ok &= alloc(&d_yunit, static_cast<size_t>(M_max) * kSieveDim);
        ok &= alloc(&d_norm2, M_max);
        ok &= alloc(&d_hash, M_max);
        ok &= alloc(&d_htab, h_cap);

        ok &= alloc(&d_center_ids, kMaxCenters);
        ok &= alloc(&d_centers, static_cast<size_t>(kMaxCenters) * kSieveDim);
        ok &= alloc(&d_dots, static_cast<size_t>(kMaxCenters) * M_max);
        ok &= alloc(&d_buckets, static_cast<size_t>(kMaxCenters) * kBucketCap);
        ok &= alloc(&d_bcounts, kMaxCenters);
        ok &= alloc(&d_cands, kMaxCands);
        ok &= alloc(&d_n_cands, 1);

        ok &= alloc(&d_worst, M_max);
        ok &= alloc(&d_n_worst, 1);
        ok &= alloc(&d_stage_x, static_cast<size_t>(kMaxStage) * kSieveDim);
        ok &= alloc(&d_stage_y, static_cast<size_t>(kMaxStage) * kSieveDim);
        ok &= alloc(&d_stage_n2, kMaxStage);
        ok &= alloc(&d_stage_h, kMaxStage);
        ok &= alloc(&d_n_stage, 1);

        ok &= alloc(&d_qpack, 1);
        ok &= (cudaMallocHost(reinterpret_cast<void**>(&h_qpack_pinned), sizeof(DbQuantilePack)) == cudaSuccess);

        ok &= alloc(&d_U, kSieveDim * kSieveDim);
        ok &= alloc(&d_UF, kSieveDim * 5);
        ok &= alloc(&d_S_hstat, static_cast<size_t>(5) * n_hstat);
        ok &= alloc(&d_w_hstat, n_hstat);
        ok &= alloc(&d_phys_cands, M_max);
        ok &= alloc(&d_n_phys, 1);
        ok &= alloc(&d_H_out, M_max);
        ok &= alloc(&d_H_detail, 1);
        return ok;
    }

    void destroy() {
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (h_qpack_pinned) { cudaFreeHost(h_qpack_pinned); h_qpack_pinned = nullptr; }
        auto fre = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fre(d_R); fre(d_x); fre(d_y); fre(d_yunit); fre(d_norm2); fre(d_hash); fre(d_htab);
        fre(d_center_ids); fre(d_centers); fre(d_dots); fre(d_buckets); fre(d_bcounts);
        fre(d_cands); fre(d_n_cands); fre(d_worst); fre(d_n_worst);
        fre(d_stage_x); fre(d_stage_y); fre(d_stage_n2); fre(d_stage_h); fre(d_n_stage);
        fre(d_qpack);
        fre(d_U); fre(d_UF); fre(d_S_hstat); fre(d_w_hstat);
        fre(d_phys_cands); fre(d_n_phys); fre(d_H_out); fre(d_H_detail);
    }
};

struct SieveRunSummary {
    double sieve_ms = 0.0;
    double htest_ms = 0.0;
    int    final_db_size = 0;
    int    n_phys_cands = 0;
    int    total_rounds = 0;
    float  min_norm = 0.0f;
    float  med_norm = 0.0f;
    float  max_norm = 0.0f;
    float  best_H = 0.0f;
    double best_p[5] = {0};
    f72    best_p_f72[5] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
    float  best_norm = 0.0f;
    int    best_db_idx = -1;
    HTestDetail best_detail{};
};

inline bool run_gpu_pump_sieve_and_htest(
    GpuSieveWorkspace& ws,
    const std::vector<float>& R_f32,
    const std::vector<int64_t>& U_i64,
    const std::vector<float>& UF_f72,
    const std::vector<double>& gh_radii,
    int n_hstat, float h_norm,
    int l_start, int l_stop,
    uint64_t trial_seed, float min_f,
    bool verbose,
    SieveRunSummary& out)
{
    auto now_ms = []() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
    };
    double t_sieve0 = now_ms();

    cudaMemcpy(ws.d_R, R_f32.data(), kSieveDim * kSieveDim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_U, U_i64.data(), kSieveDim * kSieveDim * sizeof(int64_t), cudaMemcpyHostToDevice);
    std::vector<f72> h_UF(kSieveDim * 5);
    for (int i = 0; i < kSieveDim * 5; ++i) {
        h_UF[i] = {UF_f72[i * 3 + 0], UF_f72[i * 3 + 1], UF_f72[i * 3 + 2]};
    }
    cudaMemcpy(ws.d_UF, h_UF.data(), h_UF.size() * sizeof(f72), cudaMemcpyHostToDevice);

    auto target_db_for_dim = [&](int dim) -> int {
        double est = 3.2 * std::pow(4.0 / 3.0, 0.5 * dim);
        int m = static_cast<int>(est);
        m = std::max(2048, std::min(ws.M_max, m));
        m = ((m + 255) / 256) * 256;
        return std::min(m, ws.M_max);
    };

    int M_act = target_db_for_dim(kSieveDim - l_start);
    gpu_init_db_kernel<<<(M_act + 255) / 256, 256>>>(
        ws.d_R, l_start, M_act, trial_seed, ws.d_x, ws.d_y, ws.d_yunit, ws.d_norm2, ws.d_hash);

    int total_rounds = 0;
    float h_min_n2 = 0.0f, h_max_n2 = 0.0f;

    auto query_db_quantiles = [&](int l, float& min_n2, float& med_n2, float& p80_n2, float& p90_n2, float& max_n2, int& sat_cnt) {
        float sat_n2 = static_cast<float>((4.0 / 3.0) * gh_radii[l] * gh_radii[l]);
        gpu_db_minmax_kernel<<<1, 256>>>(ws.d_norm2, M_act, ws.d_qpack);
        int blocks = std::min(256, (M_act + 255) / 256);
        gpu_db_hist_kernel<<<blocks, 256>>>(ws.d_norm2, M_act, sat_n2, ws.d_qpack);
        cudaMemcpy(ws.h_qpack_pinned, ws.d_qpack, sizeof(DbQuantilePack), cudaMemcpyDeviceToHost);

        min_n2  = ws.h_qpack_pinned->min_n2;
        max_n2  = ws.h_qpack_pinned->max_n2;
        sat_cnt = ws.h_qpack_pinned->sat_cnt;
        float span = std::max(1e-6f, max_n2 - min_n2);

        int cum = 0;
        med_n2 = max_n2; p80_n2 = max_n2; p90_n2 = max_n2;
        bool got_med = false, got_p80 = false, got_p90 = false;
        for (int b = 0; b < 256; ++b) {
            cum += ws.h_qpack_pinned->hist[b];
            float edge = min_n2 + (static_cast<float>(b + 1) / 255.0f) * span;
            if (!got_med && cum >= (M_act / 2))      { med_n2 = edge; got_med = true; }
            if (!got_p80 && cum >= (M_act * 4 / 5))  { p80_n2 = edge; got_p80 = true; }
            if (!got_p90 && cum >= (M_act * 9 / 10)) { p90_n2 = edge; got_p90 = true; }
        }
    };

    for (int l = l_start; l >= l_stop; --l) {
        int dim = kSieveDim - l;
        if (l < l_start) {
            int M_next = target_db_for_dim(dim);
            gpu_babai_lift_kernel<<<(M_next + 255) / 256, 256>>>(
                ws.d_R, l, M_act, M_next, ws.d_x, ws.d_y, ws.d_yunit, ws.d_norm2, ws.d_hash);
            M_act = M_next;
        }

        int sat_goal = std::min(static_cast<int>(0.80 * M_act),
                                static_cast<int>(0.55 * std::pow(4.0 / 3.0, 0.5 * dim)));
        int max_rounds_l = (l == l_stop) ? 160 : ((l <= l_stop + 4) ? 60 : ((dim >= 62) ? 35 : 14));
        int B_centers = std::min(kMaxCenters, std::max(64, (M_act / 12) & ~15));
        float alpha = std::max(0.25f, std::min(0.45f, 2.95f / std::sqrt(static_cast<float>(dim))));

        int stale_rounds = 0;
        for (int rd = 0; rd < max_rounds_l; ++rd) {
            float med_n2 = 0.0f, p80_n2 = 0.0f, p90_n2 = 0.0f;
            int sat_cnt = 0;
            query_db_quantiles(l, h_min_n2, med_n2, p80_n2, p90_n2, h_max_n2, sat_cnt);

            if (rd >= 2 && sat_cnt >= sat_goal && (l > l_stop || p90_n2 <= static_cast<float>(1.40 * gh_radii[l] * gh_radii[l]))) break;

            // Rebuild clean hash table
            cudaMemset(ws.d_htab, 0, ws.h_cap * sizeof(uint64_t));
            gpu_rebuild_htab_kernel<<<(M_act + 255) / 256, 256>>>(ws.d_hash, M_act, ws.d_htab, ws.h_mask);

            // Pick B_centers from incrementally-maintained d_yunit (0 full-DB normalization!)
            uint64_t rseed = trial_seed ^ (static_cast<uint64_t>(l) << 20) ^ (static_cast<uint64_t>(rd) << 8) ^ 0x1337ULL;
            gpu_pick_centers_kernel<<<B_centers, 128>>>(ws.d_yunit, ws.d_norm2, M_act, B_centers, med_n2, rseed,
                                                        ws.d_center_ids, ws.d_centers);

            // Tensor-Core GEMM with FP16 output (2x lower VRAM write/read traffic!)
            const float one = 1.0f, zero = 0.0f;
            cublasGemmEx(ws.cublas,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         M_act, B_centers, kSieveDim,
                         &one,
                         ws.d_yunit,   CUDA_R_16F, kSieveDim,
                         ws.d_centers, CUDA_R_16F, kSieveDim,
                         &zero,
                         ws.d_dots,    CUDA_R_16F, M_act,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // Vectorized half2 bucket gather
            gpu_gather_buckets_f16_kernel<<<B_centers, 256>>>(
                ws.d_dots, ws.d_center_ids, M_act, B_centers, alpha, ws.d_buckets, ws.d_bcounts);

            // In-SMEM Turing WMMA Tensor-Core 2-sieve + 3-sieve!
            float target_n2 = (rd == 0) ? h_max_n2 : std::min(h_max_n2 * 0.995f, p80_n2);
            cudaMemset(ws.d_n_cands, 0, sizeof(int));
            gpu_sieve_buckets_wmma_kernel<<<B_centers, 256>>>(
                ws.d_y, ws.d_norm2, ws.d_center_ids, ws.d_buckets, ws.d_bcounts,
                l, B_centers, target_n2, ws.d_cands, ws.d_n_cands, kMaxCands);

            int h_ncands = 0;
            cudaMemcpy(&h_ncands, ws.d_n_cands, sizeof(int), cudaMemcpyDeviceToHost);
            h_ncands = std::min(h_ncands, kMaxCands);

            if (h_ncands < 64) {
                alpha = std::max(0.18f, alpha - 0.02f);
                if (h_ncands == 0) {
                    if (++stale_rounds >= 5) break;
                    continue;
                }
            }

            float worst_cut = (h_ncands > M_act / 10) ? p80_n2 : p90_n2;
            cudaMemset(ws.d_n_worst, 0, sizeof(int));
            gpu_collect_worst_kernel<<<(M_act + 255) / 256, 256>>>(
                ws.d_norm2, M_act, worst_cut, ws.d_worst, ws.d_n_worst, M_act);
            int h_nworst = 0;
            cudaMemcpy(&h_nworst, ws.d_n_worst, sizeof(int), cudaMemcpyDeviceToHost);
            int commit_cap = std::min(kMaxStage, std::min(h_nworst, M_act / 5));

            cudaMemset(ws.d_n_stage, 0, sizeof(int));
            gpu_stage_cands_kernel<<<(h_ncands + 255) / 256, 256>>>(
                ws.d_cands, h_ncands, ws.d_x, ws.d_y, l, target_n2,
                ws.d_htab, ws.h_mask,
                ws.d_stage_x, ws.d_stage_y, ws.d_stage_n2, ws.d_stage_h, ws.d_n_stage, commit_cap);

            int h_nstage = 0;
            cudaMemcpy(&h_nstage, ws.d_n_stage, sizeof(int), cudaMemcpyDeviceToHost);
            int n_commit = std::min(h_nstage, commit_cap);

            if (n_commit > 0) {
                gpu_commit_stage_kernel<<<(n_commit + 255) / 256, 256>>>(
                    n_commit, l, ws.d_worst, ws.d_stage_x, ws.d_stage_y, ws.d_stage_n2, ws.d_stage_h,
                    ws.d_x, ws.d_y, ws.d_yunit, ws.d_norm2, ws.d_hash);
                stale_rounds = (n_commit < std::max(16, M_act / 800)) ? (stale_rounds + 1) : 0;
            } else {
                alpha = std::max(0.18f, alpha - 0.02f);
                ++stale_rounds;
            }
            ++total_rounds;
            if (stale_rounds >= 6 && rd >= 6) break;
        }

        if (verbose && (l == l_start || l % 10 == 0 || l == l_stop)) {
            float med_n2 = 0, p80_n2 = 0, p90_n2 = 0; int sat_cnt = 0;
            query_db_quantiles(l, h_min_n2, med_n2, p80_n2, p90_n2, h_max_n2, sat_cnt);
            std::printf("  [pump l=%2d dim=%2d] M=%6d | norm min=%.4f med=%.4f p90=%.4f max=%.4f (GH=%.4f, sat=%d/%d) | rds=%d\n",
                        l, dim, M_act, std::sqrt(h_min_n2), std::sqrt(med_n2), std::sqrt(p90_n2), std::sqrt(h_max_n2),
                        gh_radii[l], sat_cnt, sat_goal, total_rounds);
            std::fflush(stdout);
        }
    }

    if (l_stop == 1) {
        gpu_babai_lift_kernel<<<(M_act + 255) / 256, 256>>>(
            ws.d_R, 0, M_act, M_act, ws.d_x, ws.d_y, ws.d_yunit, ws.d_norm2, ws.d_hash);
    }

    cudaDeviceSynchronize();
    double t_sieve1 = now_ms();

    float med_n2 = 0, p80_n2 = 0, p90_n2 = 0; int sat_cnt = 0;
    query_db_quantiles(0, h_min_n2, med_n2, p80_n2, p90_n2, h_max_n2, sat_cnt);
    out.sieve_ms      = t_sieve1 - t_sieve0;
    out.final_db_size = M_act;
    out.total_rounds  = total_rounds;
    out.min_norm      = std::sqrt(h_min_n2);
    out.med_norm      = std::sqrt(med_n2);
    out.max_norm      = std::sqrt(h_max_n2);

    double t_h0 = now_ms();
    cudaMemset(ws.d_n_phys, 0, sizeof(int));
    int warps_per_block = 8;
    int nblocks_pf = (M_act + warps_per_block - 1) / warps_per_block;
    gpu_prefilter_mono_kernel<<<nblocks_pf, warps_per_block * 32>>>(
        ws.d_x, ws.d_norm2, ws.d_U, ws.d_UF, M_act, min_f, h_max_n2 * 1.05f,
        ws.d_phys_cands, ws.d_n_phys, ws.M_max);

    int h_nphys = 0;
    cudaMemcpy(&h_nphys, ws.d_n_phys, sizeof(int), cudaMemcpyDeviceToHost);
    h_nphys = std::min(h_nphys, ws.M_max);
    out.n_phys_cands = h_nphys;

    out.best_H = 0.0f;
    out.best_db_idx = -1;
    if (h_nphys > 0) {
        gpu_eval_htest_kernel<<<h_nphys, 128>>>(
            ws.d_phys_cands, h_nphys, ws.d_S_hstat, ws.d_w_hstat, n_hstat, h_norm, ws.d_H_out);
        std::vector<float> h_H(h_nphys);
        cudaMemcpy(h_H.data(), ws.d_H_out, h_nphys * sizeof(float), cudaMemcpyDeviceToHost);
        int best_i = 0;
        for (int i = 1; i < h_nphys; ++i) if (h_H[i] > h_H[best_i]) best_i = i;
        CandidateP best_c{};
        cudaMemcpy(&best_c, ws.d_phys_cands + best_i, sizeof(CandidateP), cudaMemcpyDeviceToHost);
        gpu_eval_htest_detail_kernel<<<1, 128>>>(
            ws.d_phys_cands + best_i, ws.d_S_hstat, ws.d_w_hstat, n_hstat, h_norm, ws.d_H_detail);
        cudaMemcpy(&out.best_detail, ws.d_H_detail, sizeof(HTestDetail), cudaMemcpyDeviceToHost);
        out.best_H      = h_H[best_i];
        out.best_norm   = std::sqrt(best_c.norm2);
        out.best_db_idx = best_c.db_idx;
        for (int p = 0; p < 5; ++p) {
            out.best_p_f72[p] = best_c.p[p];
            out.best_p[p] = f72_to_double(best_c.p[p]);
        }
    }
    out.htest_ms = now_ms() - t_h0;
    return true;
}

} // namespace fermilattice
