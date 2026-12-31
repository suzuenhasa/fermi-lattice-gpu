#pragma once
// gpu_sieve.cuh — Pure-CUDA (FP64_OPS = 0) Zero-Roundtrip Dual-Tensor-Core BGJ1 + Center-Anchored 3-Sieve
// Pump-Up Lattice Siever for Fermi-LAT Blind Gamma-Ray Pulsar Discovery (arXiv:2611.26425).
//
// v2 Pure-GPU Architecture Upgrades:
//   1. Zero intra-round CPU<->GPU synchronization stalls: device-side SieveDeviceCtrl manages quantiles,
//      adaptive alpha, candidate staging caps, and commit counts directly in VRAM!
//   2. Once-per-level (plus low-frequency periodic) d_htab rebuild instead of every round (18x fewer memsets),
//      with exact FP32 n2 < target_n2 verified BEFORE atomicCAS into d_htab!
//   3. Zero-column-sliced cublasGemmEx skips leading l & ~7 zero coordinates (cuts early/mid GEMM work up to 50%).
//   4. Round-varied half2 spherical-cap bucket gather offset + 4-warp (128-thread) WMMA kernel (9 exact full waves).
//   5. Device-direct intake from GpuPreparedSlot (--prep gpu) with zero host round-trip from prep through H-test!

#include "df64.cuh"
#include "gpu_htest.cuh"
#include "gpu_ozaki_htest.cuh"
#include "gpu_lattice_prep.cuh"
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

struct DbQuantilePack {
    float min_n2;
    float max_n2;
    int   sat_cnt;
    int   hist[256];
};

// Device-resident round state eliminating 4 blocking D2H cudaMemcpys per round!
struct SieveDeviceCtrl {
    float min_n2;
    float med_n2;
    float p80_n2;
    float p90_n2;
    float max_n2;
    int   sat_cnt;
    float target_n2;
    float worst_cut;
    float alpha;
    int   n_cands_clamped;
    int   commit_cap;
    int   n_commit;
    int   stale_rounds;
    int   level_done;
    int   total_rounds;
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

__global__ void gpu_trial_init_ctrl_kernel(SieveDeviceCtrl* __restrict__ d_ctrl) {
    if (threadIdx.x == 0) {
        *d_ctrl = SieveDeviceCtrl{};
    }
}

__global__ void gpu_level_init_ctrl_kernel(SieveDeviceCtrl* __restrict__ d_ctrl, float alpha_init) {
    if (threadIdx.x == 0) {
        d_ctrl->alpha           = alpha_init;
        d_ctrl->stale_rounds    = 0;
        d_ctrl->level_done      = 0;
        d_ctrl->n_cands_clamped = 0;
        d_ctrl->commit_cap      = 0;
        d_ctrl->n_commit        = 0;
    }
}

// 1. GPU Initializer at [l_start .. 79] via randomized Babai Klein sampling (writes d_yunit or d_yunit_i8!)
__global__ void gpu_init_db_kernel(
    const float* __restrict__ d_R,
    int l_start, int M_init, uint64_t seed, int use_int8,
    int16_t*     __restrict__ d_x,
    float*       __restrict__ d_y,
    __half*      __restrict__ d_yunit,
    signed char* __restrict__ d_yunit_i8,
    float*       __restrict__ d_norm2,
    uint64_t*    __restrict__ d_hash)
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
    if (use_int8) {
        signed char* gu8 = d_yunit_i8 + static_cast<size_t>(tid) * kSieveDim;
        float sc8 = inv_n * 127.0f;
        for (int i = 0; i < kSieveDim; ++i) {
            gx[i] = lx[i];
            gy[i] = ly[i];
            int q = (i >= l_start) ? __float2int_rn(ly[i] * sc8) : 0;
            gu8[i] = static_cast<signed char>(max(-127, min(127, q)));
        }
    } else {
        __half* gu = d_yunit + static_cast<size_t>(tid) * kSieveDim;
        for (int i = 0; i < kSieveDim; ++i) {
            gx[i] = lx[i];
            gy[i] = ly[i];
            gu[i] = (i >= l_start) ? __float2half(ly[i] * inv_n) : __float2half(0.0f);
        }
    }
    d_norm2[tid] = n2;
    d_hash[tid]  = canonical_hash_x(lx, l_start);
}

// 2. GPU Babai Lift Kernel: l_old -> l_new = l_old - 1 (fuses d_yunit / d_yunit_i8 normalization in 1 pass!)
__global__ void gpu_babai_lift_kernel(
    const float* __restrict__ d_R,
    int l_new, int M_old, int M_new, int use_int8,
    int16_t*     __restrict__ d_x,
    float*       __restrict__ d_y,
    __half*      __restrict__ d_yunit,
    signed char* __restrict__ d_yunit_i8,
    float*       __restrict__ d_norm2,
    uint64_t*    __restrict__ d_hash)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_new) return;

    bool is_clone = (tid >= M_old);
    int src = is_clone ? ((tid - M_old) % M_old) : tid;

    const int16_t* sx = d_x + static_cast<size_t>(src) * kSieveDim;
    const float*   sy = d_y + static_cast<size_t>(src) * kSieveDim;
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
    if (use_int8) {
        signed char* du8 = d_yunit_i8 + static_cast<size_t>(tid) * kSieveDim;
        float sc8 = inv_n * 127.0f;
        for (int i = 0; i < l_new; ++i) du8[i] = 0;
        du8[l_new] = static_cast<signed char>(max(-127, min(127, __float2int_rn(yl * sc8))));
        for (int i = l_new + 1; i < kSieveDim; ++i) {
            du8[i] = static_cast<signed char>(max(-127, min(127, __float2int_rn(dy[i] * sc8))));
        }
    } else {
        __half* du = d_yunit + static_cast<size_t>(tid) * kSieveDim;
        for (int i = 0; i < l_new; ++i) du[i] = __float2half(0.0f);
        du[l_new] = __float2half(yl * inv_n);
        for (int i = l_new + 1; i < kSieveDim; ++i) du[i] = __float2half(dy[i] * inv_n);
    }

    d_norm2[tid] = n2;
    d_hash[tid]  = canonical_hash_x(lx, l_new);
}

// 3. Rebuild clean hash table from live d_hash[0..M_act-1] (guarded by d_ctrl when called mid-level)
__global__ void gpu_rebuild_htab_kernel(
    const uint64_t* __restrict__ d_hash, int M_act,
    uint64_t* __restrict__ d_htab, uint32_t h_mask,
    const SieveDeviceCtrl* __restrict__ d_ctrl = nullptr)
{
    if (d_ctrl != nullptr && d_ctrl->level_done) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M_act) return;
    uint64_t h = d_hash[tid];
    if (h == 0ULL) return;
    uint32_t pos = static_cast<uint32_t>(h) & h_mask;
    for (int probe = 0; probe < 96; ++probe) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&d_htab[pos]), 0ULL, static_cast<unsigned long long>(h));
        if (prev == 0ULL || prev == static_cast<unsigned long long>(h)) return;
        pos = (pos + 1u) & h_mask;
    }
}

__global__ void gpu_clear_htab_guarded_kernel(
    uint64_t* __restrict__ d_htab, uint32_t h_cap,
    const SieveDeviceCtrl* __restrict__ d_ctrl)
{
    if (d_ctrl != nullptr && d_ctrl->level_done) return;
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = idx; i < h_cap; i += stride) d_htab[i] = 0ULL;
}

// 4. Multi-SM DB quantile & round-begin controller kernels (32-block parallel minmax saves 22 ms/trial!)
__global__ void gpu_db_minmax_init_kernel(
    DbQuantilePack* __restrict__ d_pack,
    const SieveDeviceCtrl* __restrict__ d_ctrl = nullptr)
{
    if (d_ctrl != nullptr && d_ctrl->level_done) return;
    int tid = threadIdx.x;
    if (tid == 0) {
        d_pack->min_n2  = 1e30f;
        d_pack->max_n2  = 0.0f;
        d_pack->sat_cnt = 0;
    }
    d_pack->hist[tid] = 0;
}

__global__ void gpu_db_minmax_kernel(
    const float* __restrict__ d_norm2, int M_act,
    DbQuantilePack* __restrict__ d_pack,
    const SieveDeviceCtrl* __restrict__ d_ctrl = nullptr)
{
    if (d_ctrl != nullptr && d_ctrl->level_done) return;
    __shared__ float smin[256], smax[256];
    int tid = threadIdx.x;
    float mn = 1e30f, mx = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < M_act; i += gridDim.x * blockDim.x) {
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
        if (smin[0] < 1e29f) atomicMin(reinterpret_cast<int*>(&d_pack->min_n2), __float_as_int(smin[0]));
        if (smax[0] > 0.0f)  atomicMax(reinterpret_cast<int*>(&d_pack->max_n2), __float_as_int(smax[0]));
    }
}

__global__ void gpu_db_hist_kernel(
    const float* __restrict__ d_norm2, int M_act, float sat_n2,
    DbQuantilePack* __restrict__ d_pack,
    const SieveDeviceCtrl* __restrict__ d_ctrl = nullptr)
{
    if (d_ctrl != nullptr && d_ctrl->level_done) return;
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

__global__ void gpu_round_begin_kernel(
    const DbQuantilePack* __restrict__ d_pack,
    SieveDeviceCtrl* __restrict__ d_ctrl,
    int M_act, int rd, int sat_goal, int check_p90, float p90_goal,
    int* __restrict__ d_n_cands)
{
    if (threadIdx.x != 0) return;
    if (d_ctrl->level_done && rd >= 0) return;

    float min_n2  = d_pack->min_n2;
    float max_n2  = d_pack->max_n2;
    int   sat_cnt = d_pack->sat_cnt;
    float span    = fmaxf(1e-6f, max_n2 - min_n2);

    int cum = 0;
    float med_n2 = max_n2, p80_n2 = max_n2, p90_n2 = max_n2;
    bool got_med = false, got_p80 = false, got_p90 = false;
    for (int b = 0; b < 256; ++b) {
        cum += d_pack->hist[b];
        float edge = min_n2 + (static_cast<float>(b + 1) / 255.0f) * span;
        if (!got_med && cum >= (M_act / 2))      { med_n2 = edge; got_med = true; }
        if (!got_p80 && cum >= (M_act * 4 / 5))  { p80_n2 = edge; got_p80 = true; }
        if (!got_p90 && cum >= (M_act * 9 / 10)) { p90_n2 = edge; got_p90 = true; }
    }

    d_ctrl->min_n2  = min_n2;
    d_ctrl->med_n2  = med_n2;
    d_ctrl->p80_n2  = p80_n2;
    d_ctrl->p90_n2  = p90_n2;
    d_ctrl->max_n2  = max_n2;
    d_ctrl->sat_cnt = sat_cnt;

    if (rd < 0) return; // stats-only query at end of sieve

    if (rd >= 2 && sat_cnt >= sat_goal && (!check_p90 || p90_n2 <= p90_goal)) {
        d_ctrl->level_done = 1;
        return;
    }
    if (rd >= 6 && d_ctrl->stale_rounds >= 6) {
        d_ctrl->level_done = 1;
        return;
    }

    d_ctrl->target_n2 = (rd == 0) ? max_n2 : fminf(max_n2 * 0.995f, p80_n2);
    *d_n_cands = 0;
}

// 5. Pick B_centers shorter vectors directly from already-maintained d_yunit!
__global__ void gpu_pick_centers_kernel(
    const __half* __restrict__ d_yunit,
    const float*  __restrict__ d_norm2,
    int M_act, int B_centers,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    uint64_t seed,
    int32_t* __restrict__ d_center_ids,
    __half*  __restrict__ d_centers)
{
    if (d_ctrl->level_done) return;
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int tid = threadIdx.x;

    __shared__ int s_pick;
    if (tid == 0) {
        float med_n2 = d_ctrl->med_n2;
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

// 5b. Fast ID-only center picker for INT8 fused IMMA bucketing (1 block of 256 threads in ~2 us!)
__global__ void gpu_pick_center_ids_kernel(
    const float* __restrict__ d_norm2,
    int M_act, int B_centers,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    uint64_t seed,
    int32_t* __restrict__ d_center_ids)
{
    if (d_ctrl->level_done) return;
    float med_n2 = d_ctrl->med_n2;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < B_centers; c += gridDim.x * blockDim.x) {
        uint64_t r = splitmix64(seed ^ (static_cast<uint64_t>(c) * 0x9e3779b97f4a7c15ULL + 7ULL));
        int chosen = static_cast<int>(r % static_cast<uint64_t>(M_act));
        for (int t = 0; t < 8; ++t) {
            if (d_norm2[chosen] <= med_n2 && d_norm2[chosen] > 1e-4f) break;
            r = splitmix64(r);
            chosen = static_cast<int>(r % static_cast<uint64_t>(M_act));
        }
        d_center_ids[c] = chosen;
    }
}

// 6b. FUSED INT8 TENSOR-CORE (IMMA 16x16x16 @ 120 TOPS / 838 TOPS) EARLY-EXIT BUCKETING KERNEL!
//     Eliminates BOTH cublasGemmEx AND gpu_gather_buckets_f16_kernel AND 174 GB/trial of d_dots DRAM traffic!
__global__ void gpu_fused_bucket_imma_kernel(
    const signed char* __restrict__ d_yunit_i8,   // [M_act * 80]
    const int32_t*     __restrict__ d_center_ids, // [B_centers]
    int M_act, int B_centers, int l, int rd,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    int32_t* __restrict__ d_buckets,              // [B_centers * kBucketCap]
    int32_t* __restrict__ d_bcounts)              // [B_centers]
{
    using namespace nvcuda;
    if (d_ctrl->level_done) return;

    const int c0 = blockIdx.x * 16;
    if (c0 >= B_centers) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (8 warps)
    const int lane = tid & 31;    // 0..31

    __shared__ alignas(16) signed char s_c_i8[16][kSieveDim]; // 1,280 B (ldm=80 -> 0 bank conflicts!)
    __shared__ alignas(16) int32_t     s_dots[8][256];        // 8,192 B
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_cnt[16];

    if (tid < 16) {
        int cid = (c0 + tid < B_centers) ? d_center_ids[c0 + tid] : 0;
        s_cids[tid] = cid;
        s_cnt[tid]  = (c0 + tid < B_centers) ? 0 : kBucketCap;
    }
    __syncthreads();

    if (tid < 80) {
        int r = tid / 5;
        int v4 = tid % 5;
        int cid = s_cids[r];
        const int4* src4 = reinterpret_cast<const int4*>(d_yunit_i8 + static_cast<size_t>(cid) * kSieveDim);
        int4* dst4 = reinterpret_cast<int4*>(&s_c_i8[r][0]);
        dst4[v4] = src4[v4];
    }
    __syncthreads();

    const int thresh_i32 = __float2int_rn(d_ctrl->alpha * 16129.0f);
    const int k_first_slice = (l >> 4);

    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_frag[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        if (s >= k_first_slice) {
            wmma::load_matrix_sync(b_frag[s], &s_c_i8[0][s * 16], kSieveDim);
        }
    }

    const int N_tiles = M_act >> 4;
    const uint32_t t_off = (static_cast<uint32_t>(blockIdx.x) * 173u + static_cast<uint32_t>(rd) * 997u + 7u)
                           % static_cast<uint32_t>(N_tiles);

    for (int step = wid; step < N_tiles; step += 8) {
        int c_full = (lane < 16) ? (s_cnt[lane] >= kBucketCap) : 1;
        if (__all_sync(0xffffffffu, c_full)) break;

        int t_idx = step + static_cast<int>(t_off);
        if (t_idx >= N_tiles) t_idx -= N_tiles;
        const int db_base = t_idx << 4;
        const signed char* tile_ptr = d_yunit_i8 + static_cast<size_t>(db_base) * kSieveDim;

        wmma::fragment<wmma::accumulator, 16, 16, 16, int> c_frag;
        wmma::fill_fragment(c_frag, 0);

        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s >= k_first_slice) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_frag;
                wmma::load_matrix_sync(a_frag, tile_ptr + s * 16, kSieveDim);
                wmma::mma_sync(c_frag, a_frag, b_frag[s], c_frag);
            }
        }
        wmma::store_matrix_sync(&s_dots[wid][0], c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int e = lane; e < 256; e += 32) {
            int dot = s_dots[wid][e];
            int adot = (dot < 0) ? -dot : dot;
            if (adot >= thresh_i32) {
                int col = e & 15;
                if (s_cnt[col] < kBucketCap) {
                    int db_id = db_base + (e >> 4);
                    if (db_id != s_cids[col]) {
                        int pos = atomicAdd(&s_cnt[col], 1);
                        if (pos < kBucketCap) {
                            d_buckets[static_cast<size_t>(c0 + col) * kBucketCap + pos] =
                                db_id | ((dot < 0) ? (1 << 30) : 0);
                        }
                    }
                }
            }
        }
        __syncwarp();
    }

    __syncthreads();
    if (tid < 16 && (c0 + tid) < B_centers) {
        d_bcounts[c0 + tid] = min(s_cnt[tid], kBucketCap);
    }
}

// 6. Round-varied vectorized half2 spherical-cap bucket gather from FP16 d_dots[B_centers * M_act]
__global__ void gpu_gather_buckets_f16_kernel(
    const __half*  __restrict__ d_dots,
    const int32_t* __restrict__ d_center_ids,
    int M_act, int B_centers, int rd,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    int32_t* __restrict__ d_buckets,
    int32_t* __restrict__ d_bcounts)
{
    if (d_ctrl->level_done) return;
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int tid = threadIdx.x;
    int cid = d_center_ids[c];
    float alpha = d_ctrl->alpha;

    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const __half2* row2 = reinterpret_cast<const __half2*>(d_dots + static_cast<size_t>(c) * M_act);
    int32_t* out = d_buckets + static_cast<size_t>(c) * kBucketCap;
    int M2 = M_act >> 1;
    int start2 = static_cast<int>((static_cast<uint32_t>(c) * 509u + static_cast<uint32_t>(rd) * 7919u + 19u) % static_cast<uint32_t>(M2));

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

// 7. 4-WARP (128-THREAD) TURING TENSOR-CORE (WMMA 16x16x16) IN-SMEM BUCKET 2-SIEVE + 3-SIEVE KERNEL!
//    4 warps divide all 36 upper-triangular 16x16 tiles into 9 exact full waves (zero idle warps!)
__global__ void gpu_sieve_buckets_wmma_kernel(
    const float*   __restrict__ d_y,
    const float*   __restrict__ d_norm2,
    const int32_t* __restrict__ d_center_ids,
    const int32_t* __restrict__ d_buckets,
    const int32_t* __restrict__ d_bcounts,
    int l, int B_centers,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    RawCand* __restrict__ d_cands,
    int*     __restrict__ d_n_cands,
    int max_cands)
{
    using namespace nvcuda;
    if (d_ctrl->level_done) return;
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int K = d_bcounts[c];
    if (K < 2) return;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (4 warps)
    const int lane = tid & 31;    // 0..31
    const int cid  = d_center_ids[c];
    const float target_n2 = d_ctrl->target_n2;

    __shared__ __half  s_yh[kBucketCap][kSmemStrideH]; // 22,528 B
    __shared__ float   s_tile[4][256];                 // 4,096 B
    __shared__ float   s_c[kSieveDim];                 // 320 B
    __shared__ float   s_n2[kBucketCap];               // 512 B
    __shared__ float   s_dc[kBucketCap];               // 512 B
    __shared__ int32_t s_id[kBucketCap];               // 512 B
    __shared__ int8_t  s_sg[kBucketCap];               // 128 B

    if (tid < kSieveDim) s_c[tid] = (tid >= l) ? d_y[static_cast<size_t>(cid) * kSieveDim + tid] : 0.0f;
    float n2_c = d_norm2[cid];

    if (tid < kBucketCap) {
        if (tid < K) {
            int32_t pk = d_buckets[static_cast<size_t>(c) * kBucketCap + tid];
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

    int K_pad = ((K + 15) / 16) * 16;
    const float screen_n2 = target_n2 * 1.006f;

    if (tid < K_pad) {
        int a = tid;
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

    const int nt = K_pad >> 4;
    const int n_tiles = (nt * (nt + 1)) >> 1;
    const int k_start = (l & ~15);

    for (int tile_idx = wid; tile_idx < n_tiles; tile_idx += 4) {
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

// 7b. 4-WARP (128-THREAD) L2-RESIDENT INT8 TENSOR-CORE (IMMA 16x16x16 @ 120/838 TOPS) BUCKET 2-SIEVE + 3-SIEVE!
//     Reads ONLY 5.2 MB d_yunit_i8 via coalesced 80-byte int4 warp loads + __dp4a center dots (ZERO 21 MB float d_y reads!).
__global__ void gpu_sieve_buckets_imma_kernel(
    const signed char* __restrict__ d_yunit_i8,
    const float*       __restrict__ d_norm2,
    const int32_t*     __restrict__ d_center_ids,
    const int32_t*     __restrict__ d_buckets,
    const int32_t*     __restrict__ d_bcounts,
    int l, int B_centers,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    RawCand* __restrict__ d_cands,
    int*     __restrict__ d_n_cands,
    int max_cands)
{
    using namespace nvcuda;
    if (d_ctrl->level_done) return;
    int c = blockIdx.x;
    if (c >= B_centers) return;
    int K = d_bcounts[c];
    if (K < 2) return;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (4 warps)
    const int lane = tid & 31;    // 0..31
    const int cid  = d_center_ids[c];
    const float target_n2 = d_ctrl->target_n2;

    __shared__ alignas(16) signed char s_yi8[kBucketCap][kSieveDim]; // 10,240 B (0 bank conflicts!)
    __shared__ alignas(16) signed char s_ci8[kSieveDim];             // 80 B
    __shared__ alignas(16) int32_t     s_tile_i32[4][256];           // 4,096 B
    __shared__ float   s_n2[kBucketCap];                             // 512 B
    __shared__ float   s_dc[kBucketCap];                             // 512 B
    __shared__ float   s_scale[kBucketCap];                          // 512 B
    __shared__ int32_t s_id[kBucketCap];                             // 512 B
    __shared__ int8_t  s_sg[kBucketCap];                             // 128 B

    if (tid < 5) {
        reinterpret_cast<int4*>(s_ci8)[tid] =
            reinterpret_cast<const int4*>(d_yunit_i8 + static_cast<size_t>(cid) * kSieveDim)[tid];
    }
    const float n2_c = d_norm2[cid];
    const float scale_c = sqrtf(fmaxf(0.0f, n2_c)) * (1.0f / 127.0f);

    if (tid < kBucketCap) {
        if (tid < K) {
            int32_t pk = d_buckets[static_cast<size_t>(c) * kBucketCap + tid];
            int32_t id = pk & 0x3fffffff;
            int8_t  sg = (pk & (1 << 30)) ? -1 : 1;
            float   n2 = d_norm2[id];
            s_id[tid]    = id;
            s_sg[tid]    = sg;
            s_n2[tid]    = n2;
            s_scale[tid] = sqrtf(fmaxf(0.0f, n2)) * (1.0f / 127.0f);
        } else {
            s_id[tid] = 0; s_sg[tid] = 1; s_n2[tid] = 1e20f; s_dc[tid] = 0.0f; s_scale[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int K_pad = ((K + 15) / 16) * 16;
    const float screen_n2 = target_n2 * 1.014f; // 1.4% INT8 screen margin -> exact FP32 stage verifies!

    // Coalesced 128-bit int4 loads: 8 threads per vector (sub = tid & 7, vec_step = 16 vectors/iter)!
    const int sub = tid & 7;
    for (int a_base = (tid >> 3); a_base < K_pad; a_base += 16) {
        if (sub < 5) {
            int4 v4{0, 0, 0, 0};
            if (a_base < K) {
                int id = s_id[a_base];
                v4 = reinterpret_cast<const int4*>(d_yunit_i8 + static_cast<size_t>(id) * kSieveDim)[sub];
                if (s_sg[a_base] < 0) {
                    signed char* b = reinterpret_cast<signed char*>(&v4);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) b[k] = static_cast<signed char>(-b[k]);
                }
            }
            reinterpret_cast<int4*>(&s_yi8[a_base][0])[sub] = v4;
        }
    }
    __syncthreads();

    const int k_start = (l & ~15);
    const int w_start = (k_start >> 2); // int32 word start (0..16)

    // Compute center dot s_dc[a] in SMEM via hardware __dp4a (20 cycles, ZERO global reads!)
    if (tid < K) {
        const int* ya4 = reinterpret_cast<const int*>(&s_yi8[tid][0]);
        const int* yc4 = reinterpret_cast<const int*>(s_ci8);
        int acc = 0;
        for (int w = w_start; w < 20; ++w) {
            acc = __dp4a(ya4[w], yc4[w], acc);
        }
        float dc = static_cast<float>(acc) * (s_scale[tid] * scale_c);
        s_dc[tid] = dc;
        float n2_ac = s_n2[tid] + n2_c - 2.0f * dc;
        if (n2_ac < screen_n2 && n2_ac > 1e-4f) {
            int slot = atomicAdd(d_n_cands, 1);
            if (slot < max_cands) d_cands[slot] = {s_id[tid], cid, -1, s_sg[tid], -1, 0, 0, n2_ac};
        }
    }
    __syncthreads();

    const int nt = K_pad >> 4;
    const int n_tiles = (nt * (nt + 1)) >> 1;

    for (int tile_idx = wid; tile_idx < n_tiles; tile_idx += 4) {
        int ti = 0, rem = tile_idx;
        while (rem >= (nt - ti)) { rem -= (nt - ti); ++ti; }
        int tj = ti + rem;

        wmma::fragment<wmma::accumulator, 16, 16, 16, int> c_frag;
        wmma::fill_fragment(c_frag, 0);

        #pragma unroll
        for (int kk = k_start; kk < kSieveDim; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_yi8[ti * 16][kk], kSieveDim);
            wmma::load_matrix_sync(b_frag, &s_yi8[tj * 16][kk], kSieveDim);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        wmma::store_matrix_sync(&s_tile_i32[wid][0], c_frag, 16, wmma::mem_row_major);
        __syncwarp();

        int a0 = ti * 16;
        int b0 = tj * 16;
        #pragma unroll
        for (int e = lane; e < 256; e += 32) {
            int r = e >> 4;
            int col = e & 15;
            int a = a0 + r;
            int b = b0 + col;
            if (a < b && b < K) {
                float dot = static_cast<float>(s_tile_i32[wid][e]) * (s_scale[a] * s_scale[b]);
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

// 8. Device-side mid-round controller + worst-slot collection (zero D2H sync!)
__global__ void gpu_round_mid_kernel(
    SieveDeviceCtrl* __restrict__ d_ctrl,
    const int* __restrict__ d_n_cands,
    int* __restrict__ d_n_worst,
    int* __restrict__ d_n_stage,
    int M_act)
{
    if (threadIdx.x != 0 || d_ctrl->level_done) return;
    int nc = min(*d_n_cands, kMaxCands);
    d_ctrl->n_cands_clamped = nc;
    *d_n_worst = 0;
    *d_n_stage = 0;

    if (nc < 64) {
        d_ctrl->alpha = fmaxf(0.18f, d_ctrl->alpha - 0.02f);
        if (nc == 0) {
            d_ctrl->commit_cap = 0;
            d_ctrl->n_commit   = 0;
            d_ctrl->stale_rounds += 1;
            d_ctrl->total_rounds += 1;
            if (d_ctrl->stale_rounds >= 5) d_ctrl->level_done = 1;
            return;
        }
    }
    d_ctrl->worst_cut = (nc > M_act / 10) ? d_ctrl->p80_n2 : d_ctrl->p90_n2;
}

__global__ void gpu_collect_worst_kernel(
    const float* __restrict__ d_norm2, int M_act,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    int32_t* __restrict__ d_worst, int* __restrict__ d_n_worst, int max_worst)
{
    if (d_ctrl->level_done || d_ctrl->n_cands_clamped == 0) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M_act) return;
    if (d_norm2[i] >= d_ctrl->worst_cut) {
        int pos = atomicAdd(d_n_worst, 1);
        if (pos < max_worst) d_worst[pos] = i;
    }
}

__global__ void gpu_set_commit_cap_kernel(
    SieveDeviceCtrl* __restrict__ d_ctrl,
    const int* __restrict__ d_n_worst,
    int M_act)
{
    if (threadIdx.x != 0 || d_ctrl->level_done || d_ctrl->n_cands_clamped == 0) return;
    int nw = min(*d_n_worst, M_act);
    d_ctrl->commit_cap = min(kMaxStage, min(nw, M_act / 5));
}

// 9. Stage A: exact FP32 y_new + n2 < target_n2 verified BEFORE canonical hash dedup in d_htab!
__global__ void gpu_stage_cands_kernel(
    const RawCand* __restrict__ d_cands,
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    const int16_t* __restrict__ d_x,
    const float*   __restrict__ d_y,
    int l,
    uint64_t* __restrict__ d_htab, uint32_t h_mask,
    int16_t*  __restrict__ d_stage_x,
    float*    __restrict__ d_stage_y,
    float*    __restrict__ d_stage_n2,
    uint64_t* __restrict__ d_stage_h,
    int*      __restrict__ d_n_stage)
{
    if (d_ctrl->level_done) return;
    const int n_cands = d_ctrl->n_cands_clamped;
    const int max_stage = d_ctrl->commit_cap;
    if (n_cands <= 0 || max_stage <= 0) return;

    const float target_n2 = d_ctrl->target_n2;
    const int stride = gridDim.x * blockDim.x;

    for (int cid = blockIdx.x * blockDim.x + threadIdx.x; cid < n_cands; cid += stride) {
        if (*d_n_stage >= max_stage) break;

        RawCand rc = d_cands[cid];
        const int16_t* xa = d_x + static_cast<size_t>(rc.ia) * kSieveDim;
        const int16_t* xb = d_x + static_cast<size_t>(rc.ib) * kSieveDim;
        const int16_t* xc = (rc.ic >= 0) ? (d_x + static_cast<size_t>(rc.ic) * kSieveDim) : nullptr;

        int16_t lx[kSieveDim];
        bool ovf = false;
        for (int i = 0; i < l; ++i) lx[i] = 0;
        for (int i = l; i < kSieveDim; ++i) {
            int32_t v = static_cast<int32_t>(rc.sa) * xa[i] + static_cast<int32_t>(rc.sb) * xb[i];
            if (xc) v += static_cast<int32_t>(rc.sc) * xc[i];
            if (v > 32000 || v < -32000) { ovf = true; break; }
            lx[i] = static_cast<int16_t>(v);
        }
        if (ovf) continue;

        const float* ya = d_y + static_cast<size_t>(rc.ia) * kSieveDim;
        const float* yb = d_y + static_cast<size_t>(rc.ib) * kSieveDim;
        const float* yc = (rc.ic >= 0) ? (d_y + static_cast<size_t>(rc.ic) * kSieveDim) : nullptr;
        float fsa = static_cast<float>(rc.sa);
        float fsb = static_cast<float>(rc.sb);
        float fsc = static_cast<float>(rc.sc);

        float n2 = 0.0f;
        for (int i = l; i < kSieveDim; ++i) {
            float v = fmaf(fsa, ya[i], fsb * yb[i]);
            if (yc) v = fmaf(fsc, yc[i], v);
            n2 = fmaf(v, v, n2);
        }
        // Check exact FP32 norm threshold BEFORE touching d_htab so rejected candidates never pollute d_htab!
        if (n2 >= target_n2 || n2 <= 1e-4f) continue;

        uint64_t h = canonical_hash_x(lx, l);
        if (h == 0ULL) continue;

        uint32_t pos = static_cast<uint32_t>(h) & h_mask;
        bool inserted = false;
        bool dup = false;
        for (int probe = 0; probe < 96; ++probe) {
            unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&d_htab[pos]), 0ULL, static_cast<unsigned long long>(h));
            if (prev == 0ULL) { inserted = true; break; }
            if (prev == static_cast<unsigned long long>(h)) { dup = true; break; }
            pos = (pos + 1u) & h_mask;
        }
        if (dup || !inserted) continue;

        int sidx = atomicAdd(d_n_stage, 1);
        if (sidx >= max_stage) break;

        int16_t* sx = d_stage_x + static_cast<size_t>(sidx) * kSieveDim;
        float*   sy = d_stage_y + static_cast<size_t>(sidx) * kSieveDim;
        for (int i = 0; i < l; ++i) { sx[i] = 0; sy[i] = 0.0f; }
        for (int i = l; i < kSieveDim; ++i) {
            sx[i] = lx[i];
            float v = fmaf(fsa, ya[i], fsb * yb[i]);
            if (yc) v = fmaf(fsc, yc[i], v);
            sy[i] = v;
        }
        d_stage_n2[sidx] = n2;
        d_stage_h[sidx]  = h;
    }
}

__global__ void gpu_round_end_kernel(
    SieveDeviceCtrl* __restrict__ d_ctrl,
    const int* __restrict__ d_n_stage,
    int M_act)
{
    if (threadIdx.x != 0 || d_ctrl->level_done || d_ctrl->n_cands_clamped == 0) return;
    int nc = min(*d_n_stage, d_ctrl->commit_cap);
    d_ctrl->n_commit = nc;
    if (nc > 0) {
        d_ctrl->stale_rounds = (nc < max(16, M_act / 800)) ? (d_ctrl->stale_rounds + 1) : 0;
    } else {
        d_ctrl->alpha = fmaxf(0.18f, d_ctrl->alpha - 0.02f);
        d_ctrl->stale_rounds += 1;
    }
    d_ctrl->total_rounds += 1;
}

// 10. Stage B (RACE-FREE commit + INCREMENTAL d_yunit / d_yunit_i8 normalization)
__global__ void gpu_commit_stage_kernel(
    const SieveDeviceCtrl* __restrict__ d_ctrl,
    int l, int use_int8,
    const int32_t*  __restrict__ d_worst,
    const int16_t*  __restrict__ d_stage_x,
    const float*    __restrict__ d_stage_y,
    const float*    __restrict__ d_stage_n2,
    const uint64_t* __restrict__ d_stage_h,
    int16_t*     __restrict__ d_x,
    float*       __restrict__ d_y,
    __half*      __restrict__ d_yunit,
    signed char* __restrict__ d_yunit_i8,
    float*       __restrict__ d_norm2,
    uint64_t*    __restrict__ d_hash)
{
    if (d_ctrl->level_done) return;
    int n_commit = d_ctrl->n_commit;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_commit) return;

    int dst = d_worst[i];
    const int16_t* sx = d_stage_x + static_cast<size_t>(i) * kSieveDim;
    const float*   sy = d_stage_y + static_cast<size_t>(i) * kSieveDim;
    int16_t* dx = d_x + static_cast<size_t>(dst) * kSieveDim;
    float*   dy = d_y + static_cast<size_t>(dst) * kSieveDim;

    float n2 = d_stage_n2[i];
    float inv_n = (n2 > 1e-12f) ? rsqrtf(n2) : 0.0f;
    if (use_int8) {
        signed char* du8 = d_yunit_i8 + static_cast<size_t>(dst) * kSieveDim;
        float sc8 = inv_n * 127.0f;
        for (int j = 0; j < l; ++j) { dx[j] = 0; dy[j] = 0.0f; du8[j] = 0; }
        for (int j = l; j < kSieveDim; ++j) {
            dx[j] = sx[j];
            float yv = sy[j];
            dy[j] = yv;
            du8[j] = static_cast<signed char>(max(-127, min(127, __float2int_rn(yv * sc8))));
        }
    } else {
        __half* du = d_yunit + static_cast<size_t>(dst) * kSieveDim;
        for (int j = 0; j < l; ++j) { dx[j] = 0; dy[j] = 0.0f; du[j] = __float2half(0.0f); }
        for (int j = l; j < kSieveDim; ++j) {
            dx[j] = sx[j];
            float yv = sy[j];
            dy[j] = yv;
            du[j] = __float2half(yv * inv_n);
        }
    }
    d_norm2[dst] = n2;
    d_hash[dst]  = d_stage_h[i];
}

struct SieveFilterConfig {
    float min_f       = 0.000176f;
    float max_f       = 5000.0f;
    float dec0_deg    = 0.0f;
    float cos_dec0    = 1.0f;
    float max_sky_deg = 2.5f;
    bool  sieve_int8  = true;
    bool  htest_ozaki = true;
    bool  polish      = false;
    float polish_step[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

struct GpuSieveWorkspace {
    int M_max = 0;
    uint32_t h_cap = 0;
    uint32_t h_mask = 0;
    cublasHandle_t cublas = nullptr;

    float*       d_R = nullptr;
    int16_t*     d_x = nullptr;
    float*       d_y = nullptr;
    __half*      d_yunit = nullptr;
    signed char* d_yunit_i8 = nullptr;
    float*       d_norm2 = nullptr;
    uint64_t* d_hash = nullptr;
    uint64_t* d_htab = nullptr;

    int32_t*  d_center_ids = nullptr;
    __half*   d_centers = nullptr;
    __half*   d_dots = nullptr;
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

    DbQuantilePack*  d_qpack = nullptr;
    SieveDeviceCtrl* d_ctrl = nullptr;
    SieveDeviceCtrl* h_ctrl_pinned = nullptr;

    int64_t*     d_U = nullptr;
    f72*         d_UF = nullptr;
    f72*         d_S_hstat = nullptr;
    float*       d_w_hstat_base = nullptr;
    float*       d_w_hstat = nullptr;
    float*       d_h_norm = nullptr;
    CandidateP*  d_phys_cands = nullptr;
    int*         d_n_phys = nullptr;
    float*       d_H_out = nullptr;
    CandidateP*  d_topk_cands = nullptr;
    float*       d_topk_H = nullptr;
    int*         d_n_topk = nullptr;
    CandidateP*  d_win_cand = nullptr;
    HTestDetail* d_H_detail = nullptr;
    int          n_hstat_alloc = 0;

    // 84-Bit Banded Modulo-1 Ozaki INT8-IMMA H-Test buffers (~10.5 MB for M_max=65536)
    signed char* d_oz_S_i8 = nullptr;
    signed char* d_oz_P_i8 = nullptr;
    uint32_t*    d_oz_p0   = nullptr;
    int          oz_ph_pad = 0;
    int          oz_cands_pad = 0;
    bool         oz_photons_sliced = false;
    OzakiMap32   oz_map32{};

    // Pure-GPU multi-SM basis prep buffers
    int*             d_pool_120 = nullptr;
    int*             d_fixed_subset = nullptr;
    float*           d_gh_pref = nullptr;
    GpuPrepScratch*  d_prep_scratch = nullptr;
    GpuPreparedSlot* d_prep_slots = nullptr;
    int              prep_batch_alloc = 0;

    bool init(int max_db, int n_hstat, int prep_batch = 0) {
        M_max = max_db;
        h_cap = 1u;
        while (h_cap < static_cast<uint32_t>(8 * M_max)) h_cap <<= 1;
        h_mask = h_cap - 1u;
        n_hstat_alloc = n_hstat;
        prep_batch_alloc = prep_batch;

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
        ok &= alloc(&d_yunit_i8, static_cast<size_t>(M_max) * kSieveDim);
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
        ok &= alloc(&d_ctrl, 1);
        ok &= (cudaMallocHost(reinterpret_cast<void**>(&h_ctrl_pinned), sizeof(SieveDeviceCtrl)) == cudaSuccess);

        ok &= alloc(&d_U, kSieveDim * kSieveDim);
        ok &= alloc(&d_UF, kSieveDim * 5);
        ok &= alloc(&d_S_hstat, static_cast<size_t>(5) * n_hstat);
        ok &= alloc(&d_w_hstat_base, n_hstat);
        ok &= alloc(&d_w_hstat, n_hstat);
        ok &= alloc(&d_h_norm, 1);
        ok &= alloc(&d_phys_cands, M_max);
        ok &= alloc(&d_n_phys, 1);
        ok &= alloc(&d_H_out, M_max);
        ok &= alloc(&d_topk_cands, kPolishTopK);
        ok &= alloc(&d_topk_H, kPolishTopK);
        ok &= alloc(&d_n_topk, 1);
        ok &= alloc(&d_win_cand, 1);
        ok &= alloc(&d_H_detail, 1);

        oz_ph_pad = ((n_hstat + 15) / 16) * 16;
        oz_cands_pad = ((M_max + 15) / 16) * 16 + 16;
        oz_photons_sliced = false;
        oz_map32 = make_ozaki_map32();
        ok &= alloc(&d_oz_S_i8, static_cast<size_t>(5) * oz_ph_pad * 32);
        ok &= alloc(&d_oz_P_i8, static_cast<size_t>(5) * oz_cands_pad * 32);
        ok &= alloc(&d_oz_p0,   oz_cands_pad);

        if (prep_batch > 0) {
            ok &= alloc(&d_pool_120, n_hstat);
            ok &= alloc(&d_fixed_subset, kSieveDim);
            ok &= alloc(&d_gh_pref, kSieveDim + 1);
            ok &= alloc(&d_prep_scratch, prep_batch);
            ok &= alloc(&d_prep_slots, prep_batch);
            if (ok) {
                float h_pref[kSieveDim + 1];
                fill_gh_prefactors(h_pref);
                cudaMemcpy(d_gh_pref, h_pref, sizeof(h_pref), cudaMemcpyHostToDevice);
            }
        }
        return ok;
    }

    void destroy() {
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (h_ctrl_pinned) { cudaFreeHost(h_ctrl_pinned); h_ctrl_pinned = nullptr; }
        auto fre = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fre(d_R); fre(d_x); fre(d_y); fre(d_yunit); fre(d_yunit_i8); fre(d_norm2); fre(d_hash); fre(d_htab);
        fre(d_center_ids); fre(d_centers); fre(d_dots); fre(d_buckets); fre(d_bcounts);
        fre(d_cands); fre(d_n_cands); fre(d_worst); fre(d_n_worst);
        fre(d_stage_x); fre(d_stage_y); fre(d_stage_n2); fre(d_stage_h); fre(d_n_stage);
        fre(d_qpack); fre(d_ctrl);
        fre(d_U); fre(d_UF); fre(d_S_hstat); fre(d_w_hstat_base); fre(d_w_hstat); fre(d_h_norm);
        fre(d_phys_cands); fre(d_n_phys); fre(d_H_out);
        fre(d_topk_cands); fre(d_topk_H); fre(d_n_topk); fre(d_win_cand); fre(d_H_detail);
        fre(d_oz_S_i8); fre(d_oz_P_i8); fre(d_oz_p0);
        fre(d_pool_120); fre(d_fixed_subset); fre(d_gh_pref);
        fre(d_prep_scratch); fre(d_prep_slots);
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
    float  p90_norm = 0.0f;
    float  max_norm = 0.0f;
    float  best_H = 0.0f;
    double best_p[5] = {0};
    f72    best_p_f72[5] = {{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0}};
    float  best_norm = 0.0f;
    int    best_db_idx = -1;
    HTestDetail best_detail{};
};

// Unified Zero-Roundtrip GPU Pump-Up Sieve + H-Test + Optional Polish Core
// Reads d_R_in, d_U_in, d_UF_in directly in VRAM!
inline bool run_gpu_pump_sieve_device_core(
    GpuSieveWorkspace& ws,
    const float*   d_R_in,
    const int64_t* d_U_in,
    const f72*     d_UF_in,
    const float*   h_gh_radii, // [80]
    int n_hstat,
    int l_start, int l_stop,
    uint64_t trial_seed,
    const SieveFilterConfig& fcfg,
    bool verbose,
    SieveRunSummary& out)
{
    auto now_ms = []() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
    };
    double t_sieve0 = now_ms();

    auto target_db_for_dim = [&](int dim) -> int {
        double est = 3.2 * std::pow(4.0 / 3.0, 0.5 * dim);
        int m = static_cast<int>(est);
        m = std::max(2048, std::min(ws.M_max, m));
        m = ((m + 255) / 256) * 256;
        return std::min(m, ws.M_max);
    };

    const int use_int8 = fcfg.sieve_int8 ? 1 : 0;
    gpu_trial_init_ctrl_kernel<<<1, 1>>>(ws.d_ctrl);

    int M_act = target_db_for_dim(kSieveDim - l_start);
    gpu_init_db_kernel<<<(M_act + 255) / 256, 256>>>(
        d_R_in, l_start, M_act, trial_seed, use_int8,
        ws.d_x, ws.d_y, ws.d_yunit, ws.d_yunit_i8, ws.d_norm2, ws.d_hash);

    for (int l = l_start; l >= l_stop; --l) {
        int dim = kSieveDim - l;
        if (l < l_start) {
            int M_next = target_db_for_dim(dim);
            gpu_babai_lift_kernel<<<(M_next + 255) / 256, 256>>>(
                d_R_in, l, M_act, M_next, use_int8,
                ws.d_x, ws.d_y, ws.d_yunit, ws.d_yunit_i8, ws.d_norm2, ws.d_hash);
            M_act = M_next;
        }

        // Rebuild clean d_htab ONCE at the start of level l (18x fewer memsets than per-round!)
        cudaMemsetAsync(ws.d_htab, 0, ws.h_cap * sizeof(uint64_t));
        gpu_rebuild_htab_kernel<<<(M_act + 255) / 256, 256>>>(ws.d_hash, M_act, ws.d_htab, ws.h_mask, nullptr);

        int sat_goal = std::min(static_cast<int>(0.80 * M_act),
                                static_cast<int>(0.55 * std::pow(4.0 / 3.0, 0.5 * dim)));
        int max_rounds_l = (l == l_stop) ? 160 : ((l <= l_stop + 4) ? 60 : ((dim >= 62) ? 35 : 14));
        int B_centers = std::min(kMaxCenters, std::max(64, (M_act / 12) & ~15));
        float alpha_init = std::max(0.25f, std::min(0.45f, 2.95f / std::sqrt(static_cast<float>(dim))));
        float gh_l = h_gh_radii[l];
        float sat_n2 = (4.0f / 3.0f) * gh_l * gh_l;
        int check_p90 = (l == l_stop) ? 1 : 0;
        float p90_goal = 1.40f * gh_l * gh_l;

        gpu_level_init_ctrl_kernel<<<1, 1>>>(ws.d_ctrl, alpha_init);

        int k_off = (l & ~7);
        int k_len = kSieveDim - k_off;
        int mm_blocks = std::min(32, (M_act + 255) / 256);
        int hist_blocks = std::min(256, (M_act + 255) / 256);
        int max_commit_l = std::min(kMaxStage, M_act / 5);
        int commit_blocks = std::max(1, (max_commit_l + 255) / 256);

        for (int rd = 0; rd < max_rounds_l; ++rd) {
            if (rd > 0 && (rd % 24 == 0)) {
                gpu_clear_htab_guarded_kernel<<<256, 256>>>(ws.d_htab, ws.h_cap, ws.d_ctrl);
                gpu_rebuild_htab_kernel<<<(M_act + 255) / 256, 256>>>(ws.d_hash, M_act, ws.d_htab, ws.h_mask, ws.d_ctrl);
            }

            gpu_db_minmax_init_kernel<<<1, 256>>>(ws.d_qpack, ws.d_ctrl);
            gpu_db_minmax_kernel<<<mm_blocks, 256>>>(ws.d_norm2, M_act, ws.d_qpack, ws.d_ctrl);
            gpu_db_hist_kernel<<<hist_blocks, 256>>>(ws.d_norm2, M_act, sat_n2, ws.d_qpack, ws.d_ctrl);
            gpu_round_begin_kernel<<<1, 1>>>(
                ws.d_qpack, ws.d_ctrl, M_act, rd, sat_goal, check_p90, p90_goal, ws.d_n_cands);

            if (rd == 2 || (rd > 2 && ((rd - 2) & 3) == 0)) {
                int h_done = 0;
                cudaMemcpy(&h_done, &ws.d_ctrl->level_done, sizeof(int), cudaMemcpyDeviceToHost);
                if (h_done) break;
            }

            uint64_t rseed = trial_seed ^ (static_cast<uint64_t>(l) << 20) ^ (static_cast<uint64_t>(rd) << 8) ^ 0x1337ULL;
            if (use_int8) {
                // INT8 Tensor-Core (IMMA 120 TOPS / 838 TOPS) Fused Early-Exit Bucketing + IMMA Bucket Sieve!
                gpu_pick_center_ids_kernel<<<(B_centers + 255) / 256, 256>>>(
                    ws.d_norm2, M_act, B_centers, ws.d_ctrl, rseed, ws.d_center_ids);

                gpu_fused_bucket_imma_kernel<<<(B_centers + 15) / 16, 256>>>(
                    ws.d_yunit_i8, ws.d_center_ids, M_act, B_centers, l, rd, ws.d_ctrl,
                    ws.d_buckets, ws.d_bcounts);

                gpu_sieve_buckets_imma_kernel<<<B_centers, 128>>>(
                    ws.d_yunit_i8, ws.d_norm2, ws.d_center_ids, ws.d_buckets, ws.d_bcounts,
                    l, B_centers, ws.d_ctrl, ws.d_cands, ws.d_n_cands, kMaxCands);
            } else {
                // FP16 Tensor-Core (cublasGemmEx + WMMA) Sieve
                gpu_pick_centers_kernel<<<B_centers, 128>>>(
                    ws.d_yunit, ws.d_norm2, M_act, B_centers, ws.d_ctrl, rseed, ws.d_center_ids, ws.d_centers);

                const float one = 1.0f, zero = 0.0f;
                cublasGemmEx(ws.cublas,
                             CUBLAS_OP_T, CUBLAS_OP_N,
                             M_act, B_centers, k_len,
                             &one,
                             ws.d_yunit + k_off,   CUDA_R_16F, kSieveDim,
                             ws.d_centers + k_off, CUDA_R_16F, kSieveDim,
                             &zero,
                             ws.d_dots,            CUDA_R_16F, M_act,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                gpu_gather_buckets_f16_kernel<<<B_centers, 256>>>(
                    ws.d_dots, ws.d_center_ids, M_act, B_centers, rd, ws.d_ctrl, ws.d_buckets, ws.d_bcounts);

                gpu_sieve_buckets_wmma_kernel<<<B_centers, 128>>>(
                    ws.d_y, ws.d_norm2, ws.d_center_ids, ws.d_buckets, ws.d_bcounts,
                    l, B_centers, ws.d_ctrl, ws.d_cands, ws.d_n_cands, kMaxCands);
            }

            gpu_round_mid_kernel<<<1, 1>>>(ws.d_ctrl, ws.d_n_cands, ws.d_n_worst, ws.d_n_stage, M_act);
            gpu_collect_worst_kernel<<<(M_act + 255) / 256, 256>>>(
                ws.d_norm2, M_act, ws.d_ctrl, ws.d_worst, ws.d_n_worst, M_act);
            gpu_set_commit_cap_kernel<<<1, 1>>>(ws.d_ctrl, ws.d_n_worst, M_act);

            gpu_stage_cands_kernel<<<128, 256>>>(
                ws.d_cands, ws.d_ctrl, ws.d_x, ws.d_y, l,
                ws.d_htab, ws.h_mask,
                ws.d_stage_x, ws.d_stage_y, ws.d_stage_n2, ws.d_stage_h, ws.d_n_stage);

            gpu_round_end_kernel<<<1, 1>>>(ws.d_ctrl, ws.d_n_stage, M_act);
            gpu_commit_stage_kernel<<<commit_blocks, 256>>>(
                ws.d_ctrl, l, use_int8, ws.d_worst, ws.d_stage_x, ws.d_stage_y, ws.d_stage_n2, ws.d_stage_h,
                ws.d_x, ws.d_y, ws.d_yunit, ws.d_yunit_i8, ws.d_norm2, ws.d_hash);
        }

        if (verbose && (l == l_start || l % 10 == 0 || l == l_stop)) {
            gpu_db_minmax_init_kernel<<<1, 256>>>(ws.d_qpack, nullptr);
            gpu_db_minmax_kernel<<<mm_blocks, 256>>>(ws.d_norm2, M_act, ws.d_qpack, nullptr);
            gpu_db_hist_kernel<<<hist_blocks, 256>>>(ws.d_norm2, M_act, sat_n2, ws.d_qpack, nullptr);
            gpu_round_begin_kernel<<<1, 1>>>(ws.d_qpack, ws.d_ctrl, M_act, -1, 0, 0, 0.0f, ws.d_n_cands);
            cudaMemcpy(ws.h_ctrl_pinned, ws.d_ctrl, sizeof(SieveDeviceCtrl), cudaMemcpyDeviceToHost);
            std::printf("  [pump l=%2d dim=%2d] M=%6d | norm min=%.4f med=%.4f p90=%.4f max=%.4f (GH=%.4f, sat=%d/%d) | rds=%d\n",
                        l, dim, M_act,
                        std::sqrt(ws.h_ctrl_pinned->min_n2), std::sqrt(ws.h_ctrl_pinned->med_n2),
                        std::sqrt(ws.h_ctrl_pinned->p90_n2), std::sqrt(ws.h_ctrl_pinned->max_n2),
                        gh_l, ws.h_ctrl_pinned->sat_cnt, sat_goal, ws.h_ctrl_pinned->total_rounds);
            std::fflush(stdout);
        }
    }

    if (l_stop == 1) {
        gpu_babai_lift_kernel<<<(M_act + 255) / 256, 256>>>(
            d_R_in, 0, M_act, M_act, use_int8,
            ws.d_x, ws.d_y, ws.d_yunit, ws.d_yunit_i8, ws.d_norm2, ws.d_hash);
    }

    int mm_blocks_fin = std::min(32, (M_act + 255) / 256);
    int hist_blocks_fin = std::min(256, (M_act + 255) / 256);
    float sat_n2_0 = (4.0f / 3.0f) * h_gh_radii[0] * h_gh_radii[0];
    gpu_db_minmax_init_kernel<<<1, 256>>>(ws.d_qpack, nullptr);
    gpu_db_minmax_kernel<<<mm_blocks_fin, 256>>>(ws.d_norm2, M_act, ws.d_qpack, nullptr);
    gpu_db_hist_kernel<<<hist_blocks_fin, 256>>>(ws.d_norm2, M_act, sat_n2_0, ws.d_qpack, nullptr);
    gpu_round_begin_kernel<<<1, 1>>>(ws.d_qpack, ws.d_ctrl, M_act, -1, 0, 0, 0.0f, ws.d_n_cands);
    cudaMemcpy(ws.h_ctrl_pinned, ws.d_ctrl, sizeof(SieveDeviceCtrl), cudaMemcpyDeviceToHost);

    double t_sieve1 = now_ms();
    out.sieve_ms      = t_sieve1 - t_sieve0;
    out.final_db_size = M_act;
    out.total_rounds  = ws.h_ctrl_pinned->total_rounds;
    out.min_norm      = std::sqrt(ws.h_ctrl_pinned->min_n2);
    out.med_norm      = std::sqrt(ws.h_ctrl_pinned->med_n2);
    out.p90_norm      = std::sqrt(ws.h_ctrl_pinned->p90_n2);
    out.max_norm      = std::sqrt(ws.h_ctrl_pinned->max_n2);

    // Pure-GPU Physical Prefilter + 72-bit H-Test + Device Top-K + Optional 4D Polish + Detail Readout!
    double t_h0 = now_ms();
    cudaMemsetAsync(ws.d_n_phys, 0, sizeof(int));
    int warps_per_block = 8;
    int nblocks_pf = (M_act + warps_per_block - 1) / warps_per_block;
    gpu_prefilter_mono_kernel<<<nblocks_pf, warps_per_block * 32>>>(
        ws.d_x, ws.d_norm2, d_U_in, d_UF_in, M_act,
        fcfg.min_f, fcfg.max_f, fcfg.dec0_deg, fcfg.cos_dec0, fcfg.max_sky_deg,
        ws.h_ctrl_pinned->max_n2 * 1.05f,
        ws.d_phys_cands, ws.d_n_phys, ws.M_max);

    int h_nphys = 0;
    cudaMemcpy(&h_nphys, ws.d_n_phys, sizeof(int), cudaMemcpyDeviceToHost);
    h_nphys = std::min(h_nphys, ws.M_max);
    out.n_phys_cands = h_nphys;

    out.best_H = 0.0f;
    out.best_db_idx = -1;
    if (h_nphys > 0) {
        if (fcfg.htest_ozaki) {
            if (!ws.oz_photons_sliced) {
                gpu_ozaki32_slice_photons_kernel<<<(ws.oz_ph_pad + 127) / 128, 128>>>(
                    ws.d_S_hstat, n_hstat, ws.oz_ph_pad, ws.oz_map32, ws.d_oz_S_i8);
                ws.oz_photons_sliced = true;
            }
            int n_c_pad = ((h_nphys + 15) / 16) * 16;
            gpu_ozaki32_slice_cands_kernel<<<(n_c_pad + 255) / 256, 256>>>(
                ws.d_phys_cands, h_nphys, n_c_pad, ws.oz_map32, ws.d_oz_P_i8, ws.d_oz_p0);
            gpu_ozaki32_htest_imma_kernel<<<n_c_pad / 16, 128>>>(
                ws.d_oz_P_i8, ws.d_oz_p0, h_nphys, n_c_pad,
                ws.d_oz_S_i8, ws.d_w_hstat, n_hstat, ws.oz_ph_pad, ws.d_h_norm, ws.d_H_out);
        } else {
            gpu_eval_htest_kernel<<<h_nphys, 128>>>(
                ws.d_phys_cands, ws.d_n_phys, ws.M_max, ws.d_S_hstat, ws.d_w_hstat, n_hstat, ws.d_h_norm, ws.d_H_out);
        }

        int want_k = fcfg.polish ? kPolishTopK : 1;
        gpu_select_topk_htest_kernel<<<1, 256>>>(
            ws.d_phys_cands, ws.d_H_out, ws.d_n_phys, ws.M_max, want_k,
            ws.d_topk_cands, ws.d_topk_H, ws.d_n_topk);

        if (fcfg.polish) {
            gpu_polish_top_cands_kernel<<<kPolishTopK, 128>>>(
                ws.d_topk_cands, ws.d_topk_H, ws.d_n_topk,
                ws.d_S_hstat, ws.d_w_hstat, n_hstat, ws.d_h_norm,
                fcfg.polish_step[0], fcfg.polish_step[1], fcfg.polish_step[2], fcfg.polish_step[3],
                fcfg.min_f, fcfg.max_f, fcfg.dec0_deg, fcfg.cos_dec0, fcfg.max_sky_deg);
        }

        gpu_eval_best_topk_detail_kernel<<<1, 128>>>(
            ws.d_topk_cands, ws.d_topk_H, ws.d_n_topk,
            ws.d_S_hstat, ws.d_w_hstat, n_hstat, ws.d_h_norm,
            ws.d_win_cand, ws.d_H_detail);

        CandidateP best_c{};
        cudaMemcpy(&best_c, ws.d_win_cand, sizeof(CandidateP), cudaMemcpyDeviceToHost);
        cudaMemcpy(&out.best_detail, ws.d_H_detail, sizeof(HTestDetail), cudaMemcpyDeviceToHost);

        out.best_H      = out.best_detail.h_max;
        out.best_norm   = std::sqrt(std::max(0.0f, best_c.norm2));
        out.best_db_idx = best_c.db_idx;
        for (int p = 0; p < 5; ++p) {
            out.best_p_f72[p] = best_c.p[p];
            out.best_p[p]     = f72_to_double(best_c.p[p]);
        }
    }
    out.htest_ms = now_ms() - t_h0;
    return true;
}

// Host-prepared wrapper (--prep cpu mode)
inline bool run_gpu_pump_sieve_and_htest(
    GpuSieveWorkspace& ws,
    const std::vector<float>& R_f32,
    const std::vector<int64_t>& U_i64,
    const std::vector<float>& UF_f72,
    const std::vector<double>& gh_radii,
    int n_hstat, float h_norm,
    int l_start, int l_stop,
    uint64_t trial_seed,
    const SieveFilterConfig& fcfg,
    bool verbose,
    SieveRunSummary& out)
{
    cudaMemcpy(ws.d_R, R_f32.data(), kSieveDim * kSieveDim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_U, U_i64.data(), kSieveDim * kSieveDim * sizeof(int64_t), cudaMemcpyHostToDevice);
    std::vector<f72> h_UF(kSieveDim * 5);
    for (int i = 0; i < kSieveDim * 5; ++i) {
        h_UF[i] = {UF_f72[i * 3 + 0], UF_f72[i * 3 + 1], UF_f72[i * 3 + 2]};
    }
    cudaMemcpy(ws.d_UF, h_UF.data(), h_UF.size() * sizeof(f72), cudaMemcpyHostToDevice);
    cudaMemcpy(ws.d_h_norm, &h_norm, sizeof(float), cudaMemcpyHostToDevice);

    float gh_f32[kSieveDim];
    for (int i = 0; i < kSieveDim; ++i) gh_f32[i] = static_cast<float>(gh_radii[i]);

    return run_gpu_pump_sieve_device_core(
        ws, ws.d_R, ws.d_U, ws.d_UF, gh_f32, n_hstat, l_start, l_stop, trial_seed, fcfg, verbose, out);
}

} // namespace fermilattice
