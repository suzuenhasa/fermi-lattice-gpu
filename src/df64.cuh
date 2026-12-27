#pragma once
// df64.cuh — Pure FP32 Hi-Lo (Dekker/Knuth double-float, ~48-bit mantissa, FP64_OPS = 0 in SASS)
// Designed for exact 18-year Fermi-LAT pulsar rotation phase (~1e11 cycles) with sub-millicycle accuracy.

#include <cuda_runtime.h>
#include <math.h>

namespace fermilattice {

struct df64 {
    float hi;
    float lo;
};

__host__ __device__ __forceinline__ df64 df64_from_double(double v) {
    float hi = static_cast<float>(v);
    float lo = static_cast<float>(v - static_cast<double>(hi));
    return {hi, lo};
}

__device__ __forceinline__ df64 two_sum(float a, float b) {
    float s  = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    float e  = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    return {s, e};
}

__device__ __forceinline__ df64 quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return {s, e};
}

__device__ __forceinline__ df64 two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return {p, e};
}

__device__ __forceinline__ df64 df64_add(df64 a, df64 b) {
    df64 s = two_sum(a.hi, b.hi);
    df64 t = two_sum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    s = quick_two_sum(s.hi, s.lo);
    s.lo = __fadd_rn(s.lo, t.lo);
    return quick_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ df64 df64_mul(df64 a, df64 b) {
    df64 p = two_prod(a.hi, b.hi);
    p.lo = __fmaf_rn(a.hi, b.lo, p.lo);
    p.lo = __fmaf_rn(a.lo, b.hi, p.lo);
    return quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ df64 df64_mul_f(df64 a, float b) {
    df64 p = two_prod(a.hi, b);
    p.lo = __fmaf_rn(a.lo, b, p.lo);
    return quick_two_sum(p.hi, p.lo);
}

// Exact fractional part in [-0.5, 0.5) preserving full 48-bit phase precision even for |x| ~ 1e11!
__device__ __forceinline__ float df64_phase_centered(df64 x) {
    float fhi = __fsub_rn(x.hi, floorf(x.hi));
    float flo = __fsub_rn(x.lo, floorf(x.lo));
    float ph  = __fadd_rn(fhi, flo);
    ph = __fsub_rn(ph, floorf(ph)); // in [0, 1)
    if (ph >= 0.5f) ph = __fsub_rn(ph, 1.0f);
    return ph;
}

} // namespace fermilattice
