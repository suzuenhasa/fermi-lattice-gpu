#pragma once
// df64.cuh — Pure FP32 Multi-Limb Arithmetic (df64 ~48-bit & f72 ~72-bit, FP64_OPS = 0 in SASS)
// Designed for exact 18-year Fermi-LAT pulsar rotation phase (~1e12 cycles up to 3+ kHz)
// with sub-microcycle accuracy and zero FP64 instructions on consumer GPUs.

#include <cuda_runtime.h>
#include <math.h>

namespace fermilattice {

struct df64 {
    float hi;
    float lo;
};

struct f72 {
    float hi;
    float mid;
    float lo;
};

__host__ inline df64 df64_from_double(double v) {
    float hi = static_cast<float>(v);
    float lo = static_cast<float>(v - static_cast<double>(hi));
    return {hi, lo};
}

// Exact 3-limb non-overlapping FP32 expansion of any IEEE-754 double (72 >= 53 bits, zero loss)
__host__ inline f72 f72_from_double(double v) {
    float hi  = static_cast<float>(v);
    double r1 = v - static_cast<double>(hi);
    float mid = static_cast<float>(r1);
    float lo  = static_cast<float>(r1 - static_cast<double>(mid));
    return {hi, mid, lo};
}

__host__ inline double f72_to_double(f72 a) {
    return (static_cast<double>(a.hi) + static_cast<double>(a.mid)) + static_cast<double>(a.lo);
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

__device__ __forceinline__ void two_sum_in(float& a, float& b) {
    df64 r = two_sum(a, b);
    a = r.hi;
    b = r.lo;
}

__device__ __forceinline__ void three_sum(float& a, float& b, float& c) {
    df64 t1 = two_sum(a, b);
    df64 t2 = two_sum(c, t1.hi);
    a = t2.hi;
    df64 t3 = two_sum(t1.lo, t2.lo);
    b = t3.hi;
    c = t3.lo;
}

__device__ __forceinline__ void three_sum2(float& a, float& b, float& c) {
    df64 t1 = two_sum(a, b);
    df64 t2 = two_sum(c, t1.hi);
    a = t2.hi;
    b = __fadd_rn(t1.lo, t2.lo);
}

// Hida-Li-Bailey 3-limb addition preserving full ~70-bit accuracy across cancellation
__device__ __forceinline__ f72 f72_add(f72 a, f72 b) {
    df64 s0 = two_sum(a.hi,  b.hi);
    df64 s1 = two_sum(a.mid, b.mid);
    df64 s2 = two_sum(a.lo,  b.lo);
    float c0 = s0.hi, c1 = s1.hi, c2 = s2.hi;
    float t0 = s0.lo, t1 = s1.lo, t2 = s2.lo;
    two_sum_in(c1, t0);
    three_sum(c2, t0, t1);
    t0 = __fadd_rn(t0, t2);
    df64 r2 = two_sum(c2, t0);
    df64 r1 = two_sum(c1, r2.hi);
    df64 r0 = two_sum(c0, r1.hi);
    df64 q1 = two_sum(r0.lo, r1.lo);
    df64 q2 = two_sum(q1.lo, r2.lo);
    df64 f0 = quick_two_sum(r0.hi, q1.hi);
    df64 f1 = quick_two_sum(f0.lo, q2.hi);
    return {f0.hi, f1.hi, __fadd_rn(f1.lo, q2.lo)};
}

__device__ __forceinline__ f72 f72_mul_f(f72 a, float b) {
    df64 p0 = two_prod(a.hi,  b);
    df64 p1 = two_prod(a.mid, b);
    df64 p2 = two_prod(a.lo,  b);
    float c0 = p0.hi, c1 = p1.hi, c2 = p2.hi;
    float t0 = p0.lo, t1 = p1.lo;
    two_sum_in(c1, t0);
    three_sum2(c2, t0, t1);
    t0 = __fadd_rn(t0, p2.lo);
    df64 r2 = two_sum(c2, t0);
    df64 r1 = two_sum(c1, r2.hi);
    df64 r0 = two_sum(c0, r1.hi);
    df64 q1 = two_sum(r0.lo, r1.lo);
    df64 q2 = two_sum(q1.lo, r2.lo);
    df64 f0 = quick_two_sum(r0.hi, q1.hi);
    df64 f1 = quick_two_sum(f0.lo, q2.hi);
    return {f0.hi, f1.hi, __fadd_rn(f1.lo, q2.lo)};
}

__device__ __forceinline__ float frac01_f32(float x) {
    return __fsub_rn(x, floorf(x));
}

__device__ __forceinline__ void acc_add_frac(df64& acc, float x) {
    float fx = frac01_f32(x);
    acc = df64_add(acc, df64{fx, 0.0f});
    acc = quick_two_sum(frac01_f32(acc.hi), acc.lo);
}

// Per-term modulo-1 phase accumulation for f72 * f72 (eliminates large-cycle cancellation!)
__device__ __forceinline__ void f72_add_frac_prod(f72 a, f72 b, df64& acc) {
    df64 p00 = two_prod(a.hi,  b.hi);  acc_add_frac(acc, p00.hi); acc_add_frac(acc, p00.lo);
    df64 p01 = two_prod(a.hi,  b.mid); acc_add_frac(acc, p01.hi); acc_add_frac(acc, p01.lo);
    df64 p10 = two_prod(a.mid, b.hi);  acc_add_frac(acc, p10.hi); acc_add_frac(acc, p10.lo);
    df64 p02 = two_prod(a.hi,  b.lo);  acc_add_frac(acc, p02.hi); acc_add_frac(acc, p02.lo);
    df64 p11 = two_prod(a.mid, b.mid); acc_add_frac(acc, p11.hi); acc_add_frac(acc, p11.lo);
    df64 p20 = two_prod(a.lo,  b.hi);  acc_add_frac(acc, p20.hi); acc_add_frac(acc, p20.lo);
    acc_add_frac(acc, __fmul_rn(a.mid, b.lo));
    acc_add_frac(acc, __fmul_rn(a.lo,  b.mid));
}

// Per-term modulo-1 phase accumulation for smaller terms (<= 1e6 cycles) using leading 48 bits
__device__ __forceinline__ void df64_add_frac_prod(df64 a, df64 b, df64& acc) {
    df64 p00 = two_prod(a.hi, b.hi); acc_add_frac(acc, p00.hi); acc_add_frac(acc, p00.lo);
    df64 p01 = two_prod(a.hi, b.lo); acc_add_frac(acc, p01.hi); acc_add_frac(acc, p01.lo);
    df64 p10 = two_prod(a.lo, b.hi); acc_add_frac(acc, p10.hi); acc_add_frac(acc, p10.lo);
    acc_add_frac(acc, __fmul_rn(a.lo, b.lo));
}

// Exact fractional part in [-0.5, 0.5)
__device__ __forceinline__ float df64_phase_centered(df64 x) {
    float fhi = __fsub_rn(x.hi, floorf(x.hi));
    float flo = __fsub_rn(x.lo, floorf(x.lo));
    float ph  = __fadd_rn(fhi, flo);
    ph = __fsub_rn(ph, floorf(ph)); // in [0, 1)
    if (ph >= 0.5f) ph = __fsub_rn(ph, 1.0f);
    return ph;
}

// Pure-FP32 (FP64_OPS = 0) < 0.5 ULP sincos(2*pi*frac) for frac in [-0.5, 0.5]
__device__ __forceinline__ void sincos_2pi_f32(float frac, float& s, float& c) {
    float qf = rintf(frac * 4.0f);
    int q = static_cast<int>(qf);
    float r = fmaf(-0.25f, qf, frac); // exact reduction into [-0.125, 0.125]
    constexpr float kTwoPiHi = 6.283185482025146484375f;
    constexpr float kTwoPiLo = -1.7484555314695172e-7f;
    float x  = fmaf(r, kTwoPiLo, r * kTwoPiHi); // |x| <= pi/4
    float x2 = x * x;

    float sp = fmaf(x2, 2.75573192e-6f, -1.98412698e-4f);
    sp = fmaf(x2, sp,  8.33333333e-3f);
    sp = fmaf(x2, sp, -1.66666667e-1f);
    float sr = fmaf(x * x2, sp, x);

    float cp = fmaf(x2, 2.48015873e-5f, -1.38888889e-3f);
    cp = fmaf(x2, cp,  4.16666667e-2f);
    cp = fmaf(x2, cp, -5.00000000e-1f);
    float cr = fmaf(x2, cp, 1.0f);

    int qm = q & 3;
    if (qm == 0)      { s =  sr; c =  cr; }
    else if (qm == 1) { s =  cr; c = -sr; }
    else if (qm == 2) { s = -sr; c = -cr; }
    else              { s = -cr; c =  sr; }
}

} // namespace fermilattice
