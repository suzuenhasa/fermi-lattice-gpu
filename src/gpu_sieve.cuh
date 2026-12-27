#pragma once
// gpu_sieve.cuh — Pure-CUDA (FP64_OPS = 0) Tensor-Core BGJ1 + Center-Anchored 3-Sieve (hk3)
// Pump-Up Lattice Siever for Fermi-LAT Blind Gamma-Ray Pulsar Discovery (arXiv:2611.26425).
//
// Zero CPU vector round-tripping during sieving:
//   1. GPU Klein/Babai initializer at projected sublattice [l_start .. 79]
//   2. GPU Babai lift kernel (l -> l-1) with automatic DB growth via 2nd-closest lifts
//   3. Turing Tensor-Core cublasGemmEx (FP16 x FP16 -> FP32) spherical cap bucketing
//   4. Fused SMEM-tiled 2-sieve (u_a - u_b) + 3-sieve (u_a + u_b - c) kernel (0 extra dot products!)
//   5. Race-free staged lock-free GPU hash deduplication + worst-slot replacement

#include "df64.cuh"
#include "gpu_htest.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace fermilattice {

constexpr int kSieveDim   = 80;
constexpr int kMaxCenters = 1024;
constexpr int kBucketCap  = 128; // 128 * 80 * 4B = 40,960 B exact FP32 SMEM!
constexpr int kMaxCands   = 131072;
constexpr int kMaxStage   = 32768;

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

// Canonical 64-bit hash of x[l..79]: hash(+x) == hash(-x), never returns 0 (0 = empty hash slot).
__device__ __forceinline__ uint64_t canonical_hash_x(const int16_t* x, int l) {
    int sgn = 0;
    for (int i = l; i < kSieveDim; ++i) {
        if (x[i] != 0) { sgn = (x[i] > 0) ? 1 : -1; break; }
    }
    if (sgn == 0) return 0ULL; // zero vector
    uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(l);
    for (int i = l; i < kSieveDim; ++i) {
        int32_t v = sgn * static_cast<int32_t>(x[i]);
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(v + 32768)) + static_cast<uint64_t>(i) * 0x9e3779b1ULL));
    }
    return (h == 0ULL) ? 1ULL : h;
}

// 1. GPU Initializer at projected dimension [l_start .. 79] via randomized Babai Klein sampling
__global__ void gpu_init_db_kernel(
    const float* __restrict__ d_R, // [80 * 80] lower-triangular R[i*80 + j]
    int l_start, int M_init, uint64_t seed,
    int16_t* __restrict__ d_x,
    float*   __restrict__ d_y,
    float*   __restrict__ d_norm2,
    uint64_t* __restrict__ d_hash)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_init) return;

    int16_t lx[kSieveDim];
    float   ly[kSieveDim];
    for (int i = 0; i < kSieveDim; ++i) { lx[i] = 0; ly[i] = 0.0f; }

    uint64_t rng = splitmix64(seed ^ (static_cast<uint64_t>(tid) * 0x517cc1b727220a95ULL + 1ULL));

    if (tid < (kSieveDim - l_start)) {
        // First (80 - l_start) slots: exact projected basis vectors e_{l_start + tid}!
        int idx = l_start + tid;
        lx[idx] = 1;
        float n2 = 0.0f;
        for (int j = l_start; j <= idx; ++j) {
            float r = d_R[idx * kSieveDim + j];
            ly[j] = r;
            n2 = fmaf(r, r, n2);
        }
        // Babai size-reduce against j = idx-1 down to l_start
        for (int j = idx - 1; j >= l_start; --j) {
            float rjj = d_R[j * kSieveDim + j];
            int q = -__float2int_rn(ly[j] / rjj);
            if (q != 0) {
                lx[j] = static_cast<int16_t>(q);
                float qf = static_cast<float>(q);
                for (int c = l_start; c <= j; ++c) ly[c] = fmaf(qf, d_R[j * kSieveDim + c], ly[c]);
            }
        }
        n2 = 0.0f;
        for (int j = l_start; j < kSieveDim; ++j) n2 = fmaf(ly[j], ly[j], n2);
        d_norm2[tid] = n2;
    } else {
        // Randomized short combinations of tail basis vectors + Babai rounding!
        // Pick 2-4 nonzero coordinates in [l_start..79], then Babai-reduce remaining lower coords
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
        // Accumulate y from chosen coordinates, then Babai-round from top to bottom with slight jitter
        for (int i = kSieveDim - 1; i >= l_start; --i) {
            float s = 0.0f;
            for (int r = i + 1; r < kSieveDim; ++r) {
                if (lx[r] != 0) s = fmaf(static_cast<float>(lx[r]), d_R[r * kSieveDim + i], s);
            }
            float rii = d_R[i * kSieveDim + i];
            if (lx[i] == 0) {
                float target = -s / rii;
                int q = __float2int_rn(target);
                // 15% chance of +/-1 perturbation for high-entropy initial coverage
                if ((rng & 15ULL) == 0ULL) q += (target >= static_cast<float>(q)) ? 1 : -1;
                rng = splitmix64(rng);
                lx[i] = static_cast<int16_t>(q);
            }
            ly[i] = fmaf(static_cast<float>(lx[i]), rii, s);
        }
        // Guard against accidental zero vector
        bool all_zero = true;
        for (int i = l_start; i < kSieveDim; ++i) if (lx[i] != 0) { all_zero = false; break; }
        if (all_zero) {
            int pos = l_start + (tid % span);
            lx[pos] = 1;
            for (int j = l_start; j <= pos; ++j) ly[j] = d_R[pos * kSieveDim + j];
        }
        float n2 = 0.0f;
        for (int j = l_start; j < kSieveDim; ++j) n2 = fmaf(ly[j], ly[j], n2);
        d_norm2[tid] = n2;
    }

    int16_t* gx = d_x + static_cast<size_t>(tid) * kSieveDim;
    float*   gy = d_y + static_cast<size_t>(tid) * kSieveDim;
    for (int i = 0; i < kSieveDim; ++i) {
        gx[i] = lx[i];
        gy[i] = ly[i];
    }
    d_hash[tid] = canonical_hash_x(lx, l_start);
}

// 2. GPU Babai Lift Kernel: l_old -> l_new = l_old - 1.
//    Slots [0 .. M_old-1]: lift with optimal Babai rounding q0.
//    Slots [M_old .. M_new-1]: clone slot (tid - M_old) % M_old and lift with 2nd-closest q0 +- 1!
__global__ void gpu_babai_lift_kernel(
    const float* __restrict__ d_R,
    int l_new, int M_old, int M_new,
    int16_t* __restrict__ d_x,
    float*   __restrict__ d_y,
    float*   __restrict__ d_norm2,
    uint64_t* __restrict__ d_hash)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_new) return;

    bool is_clone = (tid >= M_old);
    int src = is_clone ? ((tid - M_old) % M_old) : tid;

    int16_t* sx = d_x + static_cast<size_t>(src) * kSieveDim;
    float*   sy = d_y + static_cast<size_t>(src) * kSieveDim;
    int16_t* dx = d_x + static_cast<size_t>(tid) * kSieveDim;
    float*   dy = d_y + static_cast<size_t>(tid) * kSieveDim;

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
        // 2nd closest (or 3rd if > 2*M_old) guarantees distinctness from original slot!
        int k_alt = (tid - M_old) / M_old; // 0 -> +-1, 1 -> -+1
        int step = (target >= static_cast<float>(q)) ? 1 : -1;
        if (k_alt == 0) q += step;
        else if (k_alt == 1) q -= step;
        else q += (k_alt & 1 ? -(k_alt/2 + 1) : (k_alt/2 + 1)) * step;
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
    d_norm2[tid] = n2;
    d_hash[tid]  = canonical_hash_x(lx, l_new);
}

// 3. Rebuild clean lock-free hash table from live d_hash[0..M_act-1] (0 tombstones!)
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

// 4. Stats + 256-bin norm2 histogram + 4/3-saturation counter (single pass!)
struct DbStats {
    float min_n2;
    float max_n2;
    int   sat_count;
    int   hist[256];
};

__global__ void gpu_db_minmax_kernel(const float* __restrict__ d_norm2, int M_act,
                                     float* __restrict__ d_min_out, float* __restrict__ d_max_out)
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
    if (tid == 0) { *d_min_out = smin[0]; *d_max_out = smax[0]; }
}

__global__ void gpu_db_hist_kernel(
    const float* __restrict__ d_norm2, int M_act,
    float n2_lo, float inv_span, float sat_n2,
    int* __restrict__ d_hist, int* __restrict__ d_sat_cnt)
{
    __shared__ int sh[256];
    __shared__ int s_sat;
    int tid = threadIdx.x;
    if (tid < 256) sh[tid] = 0;
    if (tid == 0) s_sat = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + tid; i < M_act; i += gridDim.x * blockDim.x) {
        float v = d_norm2[i];
        int b = static_cast<int>((v - n2_lo) * inv_span * 255.0f);
        b = max(0, min(255, b));
        atomicAdd(&sh[b], 1);
        if (v > 1e-4f && v <= sat_n2) atomicAdd(&s_sat, 1);
    }
    __syncthreads();
    if (tid < 256 && sh[tid] > 0) atomicAdd(&d_hist[tid], sh[tid]);
    if (tid == 0 && s_sat > 0) atomicAdd(d_sat_cnt, s_sat);
}

// 5. Normalize y[l..79] -> half d_yunit[M_act * 80] (zeroing < l) for Tensor-Core GEMM!
__global__ void gpu_normalize_y16_kernel(
    const float* __restrict__ d_y,
    const float* __restrict__ d_norm2,
    int l, int M_act,
    __half* __restrict__ d_yunit)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M_act) return;
    float n2 = d_norm2[idx];
    float inv_n = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
    const float* sy = d_y + static_cast<size_t>(idx) * kSieveDim;
    __half* dy = d_yunit + static_cast<size_t>(idx) * kSieveDim;
    for (int j = 0; j < l; ++j) dy[j] = __float2half(0.0f);
    for (int j = l; j < kSieveDim; ++j) dy[j] = __float2half(sy[j] * inv_n);
}

// 6. Pick B_centers random shorter vectors as spherical-cap centers into d_centers[B * 80]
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
        // Try up to 8 probes to pick a shorter-half center for stronger 3-reductions!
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

// 7. Gather spherical buckets from Tensor-Core dot-product matrix d_dots[B_centers * M_act]
//    Note: cuBLAS column-major C = Yunit^T * Centers => row-major d_dots[c * M_act + i]!
__global__ void gpu_gather_buckets_kernel(
    const float*   __restrict__ d_dots,       // [B_centers * M_act]
    const int32_t* __restrict__ d_center_ids, // [B_centers]
    int M_act, int B_centers, float alpha,
    int32_t* __restrict__ d_buckets,          // [B_centers * kBucketCap] (bit 30 = neg sign)
    int32_t* __restrict__ d_bcounts)          // [B_centers]
{
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int tid = threadIdx.x;
    int cid = d_center_ids[c];

    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const float* row = d_dots + static_cast<size_t>(c) * M_act;
    int32_t* out = d_buckets + static_cast<size_t>(c) * kBucketCap;

    // Strided random start offset + prefer shorter vectors when bucket is selective
    int start_off = (c * 1009 + 37) % M_act;
    for (int step = tid; step < M_act; step += blockDim.x) {
        if (s_cnt >= kBucketCap) break;
        int i = step + start_off;
        if (i >= M_act) i -= M_act;
        if (i == cid) continue;
        float dv = row[i];
        float adv = fabsf(dv);
        if (adv >= alpha) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < kBucketCap) {
                int32_t packed = i | ((dv < 0.0f) ? (1 << 30) : 0);
                out[pos] = packed;
            }
        }
    }
    __syncthreads();
    if (tid == 0) d_bcounts[c] = min(s_cnt, kBucketCap);
}

// 8. Fused SMEM-Tiled 2-Sieve (u_a - u_b) + Center-Anchored 3-Sieve (u_a + u_b - c) Kernel!
//    1 block (128 threads) per bucket. Loads exact FP32 y[l..79] into 40 KB SMEM -> ZERO FP16 error!
__global__ void gpu_sieve_buckets_kernel(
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
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int K = d_bcounts[c];
    if (K < 2) return;

    int tid = threadIdx.x;
    int cid = d_center_ids[c];

    __shared__ float   s_y[kBucketCap][kSieveDim]; // 40,960 B
    __shared__ float   s_c[kSieveDim];             // 320 B
    __shared__ float   s_n2[kBucketCap];           // 512 B
    __shared__ float   s_dc[kBucketCap];           // 512 B
    __shared__ int32_t s_id[kBucketCap];           // 512 B
    __shared__ int8_t  s_sg[kBucketCap];           // 128 B

    if (tid < kSieveDim) s_c[tid] = (tid >= l) ? d_y[static_cast<size_t>(cid) * kSieveDim + tid] : 0.0f;
    float n2_c = d_norm2[cid];

    const int32_t* bptr = d_buckets + static_cast<size_t>(c) * kBucketCap;
    if (tid < K) {
        int32_t pk = bptr[tid];
        int32_t id = pk & 0x3fffffff;
        int8_t  sg = (pk & (1 << 30)) ? -1 : 1;
        s_id[tid] = id;
        s_sg[tid] = sg;
        s_n2[tid] = d_norm2[id];
    }
    __syncthreads();

    // Load exact aligned FP32 y[l..79] for all K bucket vectors and compute exact dot with center c!
    const int dim = kSieveDim - l;
    for (int a = tid; a < K; a += blockDim.x) {
        int id = s_id[a];
        float sg = static_cast<float>(s_sg[a]);
        const float* gy = d_y + static_cast<size_t>(id) * kSieveDim;
        float dc = 0.0f;
        for (int j = l; j < kSieveDim; ++j) {
            float v = sg * gy[j];
            s_y[a][j] = v;
            dc = fmaf(v, s_c[j], dc);
        }
        s_dc[a] = dc;

        // Direct 2-reduction with center: u_a - c!
        float n2_ac = s_n2[a] + n2_c - 2.0f * dc;
        if (n2_ac < target_n2 && n2_ac > 1e-4f) {
            int slot = atomicAdd(d_n_cands, 1);
            if (slot < max_cands) {
                d_cands[slot] = {id, cid, -1, s_sg[a], -1, 0, 0, n2_ac};
            }
        }
    }
    __syncthreads();

    // Check ALL K*(K-1)/2 pairs (a, b) in parallel!
    // Each thread checks a subset of pairs using linear index p -> (a, b)
    int total_pairs = (K * (K - 1)) >> 1;
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        // Triangular index decode: a = floor((sqrt(8p+1) - 1) / 2), wait: row-major b*(b-1)/2 + a
        int b = static_cast<int>(0.5f * (1.0f + sqrtf(fmaf(8.0f, static_cast<float>(p), 1.0f))));
        while (((b * (b - 1)) >> 1) > p) --b;
        while ((((b + 1) * b) >> 1) <= p) ++b;
        int a = p - ((b * (b - 1)) >> 1);

        // Exact FP32 dot product in SMEM (4x unrolled)
        float dot = 0.0f;
        int j = l;
        for (; j + 3 < kSieveDim; j += 4) {
            dot = fmaf(s_y[a][j],     s_y[b][j],     dot);
            dot = fmaf(s_y[a][j + 1], s_y[b][j + 1], dot);
            dot = fmaf(s_y[a][j + 2], s_y[b][j + 2], dot);
            dot = fmaf(s_y[a][j + 3], s_y[b][j + 3], dot);
        }
        for (; j < kSieveDim; ++j) dot = fmaf(s_y[a][j], s_y[b][j], dot);

        float n2_ab_sum = s_n2[a] + s_n2[b];

        // 1) 2-Sieve: ||u_a - u_b||^2
        float n2_2 = n2_ab_sum - 2.0f * dot;
        if (n2_2 < target_n2 && n2_2 > 1e-4f) {
            int slot = atomicAdd(d_n_cands, 1);
            if (slot < max_cands) {
                d_cands[slot] = {s_id[a], s_id[b], -1, s_sg[a], static_cast<int8_t>(-s_sg[b]), 0, 0, n2_2};
            }
        }

        // 2) Fused 3-Sieve (hk3): ||u_a + u_b - c||^2 (ZERO extra dot products!)
        float n2_3 = n2_ab_sum + n2_c + 2.0f * (dot - s_dc[a] - s_dc[b]);
        if (n2_3 < target_n2 && n2_3 > 1e-4f) {
            int slot = atomicAdd(d_n_cands, 1);
            if (slot < max_cands) {
                d_cands[slot] = {s_id[a], s_id[b], cid, s_sg[a], s_sg[b], -1, 0, n2_3};
            }
        }
    }
    (void)dim;
}

// 9. Collect worst-slot indices (d_norm2[i] >= replace_thresh) for safe replacement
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

// 10. Stage A (READ-ONLY from d_x/d_y -> WRITE to staging buffers):
//     Constructs x_new, checks int16 range & canonical hash dedup in d_htab, computes exact y_new & n2_new!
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
    if (h == 0ULL) return; // zero vector

    // Lock-free atomic insert into d_htab (rejects duplicates!)
    uint32_t pos = static_cast<uint32_t>(h) & h_mask;
    bool inserted = false;
    for (int probe = 0; probe < 64; ++probe) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&d_htab[pos]), 0ULL, static_cast<unsigned long long>(h));
        if (prev == 0ULL) { inserted = true; break; }
        if (prev == static_cast<unsigned long long>(h)) return; // already in DB or staged!
        pos = (pos + 1u) & h_mask;
    }
    if (!inserted) return;

    // Exact FP32 y_new and norm2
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

// 11. Stage B (RACE-FREE commit): copy n_commit staged vectors into worst slots of d_x/d_y!
__global__ void gpu_commit_stage_kernel(
    int n_commit,
    const int32_t*  __restrict__ d_worst,
    const int16_t*  __restrict__ d_stage_x,
    const float*    __restrict__ d_stage_y,
    const float*    __restrict__ d_stage_n2,
    const uint64_t* __restrict__ d_stage_h,
    int16_t*  __restrict__ d_x,
    float*    __restrict__ d_y,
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
    for (int j = 0; j < kSieveDim; ++j) { dx[j] = sx[j]; dy[j] = sy[j]; }
    d_norm2[dst] = d_stage_n2[i];
    d_hash[dst]  = d_stage_h[i];
}

// Persistent VRAM Workspace for GPU Sieving + H-Test Scoring (zero per-trial cudaMalloc!)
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
    float*    d_dots = nullptr;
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

    float*    d_min_n2 = nullptr;
    float*    d_max_n2 = nullptr;
    int*      d_hist = nullptr;
    int*      d_sat_cnt = nullptr;

    // H-test buffers
    int64_t*    d_U = nullptr;
    df64*       d_UF = nullptr;
    df64*       d_S_hstat = nullptr;
    float*      d_w_hstat = nullptr;
    CandidateP* d_phys_cands = nullptr;
    int*        d_n_phys = nullptr;
    float*      d_H_out = nullptr;
    int         n_hstat_alloc = 0;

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

        ok &= alloc(&d_min_n2, 1);
        ok &= alloc(&d_max_n2, 1);
        ok &= alloc(&d_hist, 256);
        ok &= alloc(&d_sat_cnt, 1);

        ok &= alloc(&d_U, kSieveDim * kSieveDim);
        ok &= alloc(&d_UF, kSieveDim * 5);
        ok &= alloc(&d_S_hstat, static_cast<size_t>(5) * n_hstat);
        ok &= alloc(&d_w_hstat, n_hstat);
        ok &= alloc(&d_phys_cands, M_max);
        ok &= alloc(&d_n_phys, 1);
        ok &= alloc(&d_H_out, M_max);
        return ok;
    }

    void destroy() {
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        auto fre = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fre(d_R); fre(d_x); fre(d_y); fre(d_yunit); fre(d_norm2); fre(d_hash); fre(d_htab);
        fre(d_center_ids); fre(d_centers); fre(d_dots); fre(d_buckets); fre(d_bcounts);
        fre(d_cands); fre(d_n_cands); fre(d_worst); fre(d_n_worst);
        fre(d_stage_x); fre(d_stage_y); fre(d_stage_n2); fre(d_stage_h); fre(d_n_stage);
        fre(d_min_n2); fre(d_max_n2); fre(d_hist); fre(d_sat_cnt);
        fre(d_U); fre(d_UF); fre(d_S_hstat); fre(d_w_hstat);
        fre(d_phys_cands); fre(d_n_phys); fre(d_H_out);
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
    float  best_norm = 0.0f;
    int    best_db_idx = -1;
};

// Host orchestrator for GPU Pump-Up Sieve (l = l_start -> 1, then Babai lift -> 0, then GPU H-Test!)
inline bool run_gpu_pump_sieve_and_htest(
    GpuSieveWorkspace& ws,
    const std::vector<float>& R_f32,
    const std::vector<int64_t>& U_i64,
    const std::vector<double>& UF_f64,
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
    std::vector<df64> h_UF(kSieveDim * 5);
    for (int i = 0; i < kSieveDim * 5; ++i) h_UF[i] = df64_from_double(UF_f64[i]);
    cudaMemcpy(ws.d_UF, h_UF.data(), h_UF.size() * sizeof(df64), cudaMemcpyHostToDevice);

    // Smoothly scale DB size with projected dimension: ~3.0 * (4/3)^(dim/2) capped at M_max
    auto target_db_for_dim = [&](int dim) -> int {
        double est = 3.2 * std::pow(4.0 / 3.0, 0.5 * dim);
        int m = static_cast<int>(est);
        m = std::max(2048, std::min(ws.M_max, m));
        m = ((m + 255) / 256) * 256;
        return std::min(m, ws.M_max);
    };

    int M_act = target_db_for_dim(kSieveDim - l_start);
    gpu_init_db_kernel<<<(M_act + 255) / 256, 256>>>(
        ws.d_R, l_start, M_act, trial_seed, ws.d_x, ws.d_y, ws.d_norm2, ws.d_hash);

    int total_rounds = 0;
    float h_min_n2 = 0.0f, h_max_n2 = 0.0f;
    int h_hist[256];

    auto query_db_quantiles = [&](int l, float& min_n2, float& med_n2, float& p80_n2, float& p90_n2, float& max_n2, int& sat_cnt) {
        gpu_db_minmax_kernel<<<1, 256>>>(ws.d_norm2, M_act, ws.d_min_n2, ws.d_max_n2);
        cudaMemcpy(&min_n2, ws.d_min_n2, sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&max_n2, ws.d_max_n2, sizeof(float), cudaMemcpyDeviceToHost);
        float span = std::max(1e-6f, max_n2 - min_n2);
        float sat_n2 = static_cast<float>((4.0 / 3.0) * gh_radii[l] * gh_radii[l]);
        cudaMemset(ws.d_hist, 0, 256 * sizeof(int));
        cudaMemset(ws.d_sat_cnt, 0, sizeof(int));
        int blocks = std::min(256, (M_act + 255) / 256);
        gpu_db_hist_kernel<<<blocks, 256>>>(ws.d_norm2, M_act, min_n2, 1.0f / span, sat_n2, ws.d_hist, ws.d_sat_cnt);
        cudaMemcpy(h_hist, ws.d_hist, 256 * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&sat_cnt, ws.d_sat_cnt, sizeof(int), cudaMemcpyDeviceToHost);

        int cum = 0;
        med_n2 = max_n2; p80_n2 = max_n2; p90_n2 = max_n2;
        bool got_med = false, got_p80 = false, got_p90 = false;
        for (int b = 0; b < 256; ++b) {
            cum += h_hist[b];
            float edge = min_n2 + (static_cast<float>(b + 1) / 255.0f) * span;
            if (!got_med && cum >= (M_act / 2))       { med_n2 = edge; got_med = true; }
            if (!got_p80 && cum >= (M_act * 4 / 5))   { p80_n2 = edge; got_p80 = true; }
            if (!got_p90 && cum >= (M_act * 9 / 10))  { p90_n2 = edge; got_p90 = true; }
        }
    };

    // Pump-up loop: l = l_start down to l_stop (typically l_stop = 1, skipping trivial b_0=0.100!)
    for (int l = l_start; l >= l_stop; --l) {
        int dim = kSieveDim - l;
        if (l < l_start) {
            int M_next = target_db_for_dim(dim);
            gpu_babai_lift_kernel<<<(M_next + 255) / 256, 256>>>(
                ws.d_R, l, M_act, M_next, ws.d_x, ws.d_y, ws.d_norm2, ws.d_hash);
            M_act = M_next;
        }

        // Target saturation: >= 0.55 * (4/3)^(dim/2) vectors below sqrt(4/3)*GH_l (up to 0.80 * M_act)
        int sat_goal = std::min(static_cast<int>(0.80 * M_act),
                                static_cast<int>(0.55 * std::pow(4.0 / 3.0, 0.5 * dim)));
        int max_rounds_l = (l == l_stop) ? 160 : ((l <= l_stop + 4) ? 60 : ((dim >= 62) ? 35 : 14));
        int B_centers = std::min(kMaxCenters, std::max(64, (M_act / 12) & ~15));
        // Tighter spherical cap alpha = ~2.95/sqrt(dim) -> stronger inner products inside 128-cap buckets!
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

            // Normalize y -> half yunit + pick B_centers
            gpu_normalize_y16_kernel<<<(M_act + 255) / 256, 256>>>(ws.d_y, ws.d_norm2, l, M_act, ws.d_yunit);
            uint64_t rseed = trial_seed ^ (static_cast<uint64_t>(l) << 20) ^ (static_cast<uint64_t>(rd) << 8) ^ 0x1337ULL;
            gpu_pick_centers_kernel<<<B_centers, 128>>>(ws.d_yunit, ws.d_norm2, M_act, B_centers, med_n2, rseed,
                                                        ws.d_center_ids, ws.d_centers);

            const float one = 1.0f, zero = 0.0f;
            cublasGemmEx(ws.cublas,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         M_act, B_centers, kSieveDim,
                         &one,
                         ws.d_yunit,   CUDA_R_16F, kSieveDim,
                         ws.d_centers, CUDA_R_16F, kSieveDim,
                         &zero,
                         ws.d_dots,    CUDA_R_32F, M_act,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            gpu_gather_buckets_kernel<<<B_centers, 256>>>(
                ws.d_dots, ws.d_center_ids, M_act, B_centers, alpha, ws.d_buckets, ws.d_bcounts);

            // Replace genuinely longest tail (top 10-20%), target strictly shorter than p80!
            float target_n2 = (rd == 0) ? h_max_n2 : std::min(h_max_n2 * 0.995f, p80_n2);
            cudaMemset(ws.d_n_cands, 0, sizeof(int));
            gpu_sieve_buckets_kernel<<<B_centers, 128>>>(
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

            // Collect worst slots: prefer top 10% longest (or top 20% if lots of candidates!)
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
                    n_commit, ws.d_worst, ws.d_stage_x, ws.d_stage_y, ws.d_stage_n2, ws.d_stage_h,
                    ws.d_x, ws.d_y, ws.d_norm2, ws.d_hash);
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
            ws.d_R, 0, M_act, M_act, ws.d_x, ws.d_y, ws.d_norm2, ws.d_hash);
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

    // Fused Pure-CUDA df64 Monotonicity Filter + 5-Harmonic Weighted H-Statistic Scorer!
    double t_h0 = now_ms();
    cudaMemset(ws.d_n_phys, 0, sizeof(int));
    int warps_per_block = 8; // 256 threads/block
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
        out.best_H      = h_H[best_i];
        out.best_norm   = std::sqrt(best_c.norm2);
        out.best_db_idx = best_c.db_idx;
        for (int p = 0; p < 5; ++p)
            out.best_p[p] = static_cast<double>(best_c.p[p].hi) + static_cast<double>(best_c.p[p].lo);
    }
    out.htest_ms = now_ms() - t_h0;
    return true;
}

} // namespace fermilattice
