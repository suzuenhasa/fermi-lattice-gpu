#pragma once
// df64.cuh — Pure FP32 Multi-Limb Arithmetic (df64 ~48-bit, f72 ~72-bit, f96 ~96-bit, i128 128-bit int)
// Strict FP64_OPS = 0 in SASS across all device kernels.
// Supports exact 18-year Fermi-LAT pulsar rotation phase (~1e12 cycles up to 10 kHz) and
// 100% pure-GPU 96-bit Householder QR + LLL + BKZ-24 lattice basis preparation.

#include <cuda_runtime.h>
#include <cstdint>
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

struct f96 {
    float c0;
    float c1;
    float c2;
    float c3;
};

struct i128 {
    uint64_t lo;
    int64_t  hi;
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

// Exact 4-limb non-overlapping FP32 expansion of any IEEE-754 double
__host__ inline f96 f96_from_double_host(double v) {
    f72 t = f72_from_double(v);
    return {t.hi, t.mid, t.lo, 0.0f};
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

__device__ __forceinline__ f72 f72_sub(f72 a, f72 b) {
    return f72_add(a, {-b.hi, -b.mid, -b.lo});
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

__device__ __forceinline__ f72 f72_mul(f72 a, f72 b) {
    df64 p00 = two_prod(a.hi,  b.hi);
    df64 p01 = two_prod(a.hi,  b.mid);
    df64 p10 = two_prod(a.mid, b.hi);
    float c0 = p00.hi;
    float c1 = p00.lo;
    float c2 = 0.0f;
    float t1 = p01.hi, t2 = p10.hi;
    three_sum(c1, t1, t2);
    c2 = __fadd_rn(__fadd_rn(t1, p01.lo), p10.lo);
    c2 = __fmaf_rn(a.hi,  b.lo,  c2);
    c2 = __fmaf_rn(a.mid, b.mid, c2);
    c2 = __fmaf_rn(a.lo,  b.hi,  c2);
    c2 = __fadd_rn(c2, t2);
    df64 r1 = two_sum(c1, c2);
    df64 r0 = two_sum(c0, r1.hi);
    df64 q1 = two_sum(r0.lo, r1.lo);
    df64 f0 = quick_two_sum(r0.hi, q1.hi);
    return {f0.hi, f0.lo, q1.lo};
}

__device__ __forceinline__ f72 f72_div(f72 a, f72 b) {
    float q0 = __fdiv_rn(a.hi, b.hi);
    f72 r = f72_sub(a, f72_mul_f(b, q0));
    float q1 = __fdiv_rn(r.hi, b.hi);
    r = f72_sub(r, f72_mul_f(b, q1));
    float q2 = __fdiv_rn(r.hi, b.hi);
    df64 s0 = two_sum(q0, q1);
    df64 s1 = two_sum(s0.lo, q2);
    df64 f0 = quick_two_sum(s0.hi, s1.hi);
    return {f0.hi, f0.lo, s1.lo};
}

// ============================================================================
// 4-Limb Pure-FP32 Quad-Float (f96, ~96-bit mantissa, Hida-Li-Bailey qd algorithms, FP64_OPS = 0)
// ============================================================================

__device__ __forceinline__ f96 f96_zero() { return {0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ f96 f96_from_f(float v) { return {v, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ f96 f96_from_f72(f72 a) { return {a.hi, a.mid, a.lo, 0.0f}; }
__device__ __forceinline__ f72 f96_to_f72(f96 a) { return {a.c0, a.c1, a.c2}; }
__device__ __forceinline__ f96 f96_neg(f96 a) { return {-a.c0, -a.c1, -a.c2, -a.c3}; }

__device__ __forceinline__ f96 f96_ldexp(f96 a, int exp2) {
    return {ldexpf(a.c0, exp2), ldexpf(a.c1, exp2), ldexpf(a.c2, exp2), ldexpf(a.c3, exp2)};
}

__device__ __forceinline__ f96 f96_renorm(float c0, float c1, float c2, float c3, float c4 = 0.0f) {
    df64 t = two_sum(c3, c4); c4 = t.lo;
    t = two_sum(c2, t.hi);    c3 = t.lo;
    t = two_sum(c1, t.hi);    c2 = t.lo;
    t = two_sum(c0, t.hi);    c0 = t.hi; c1 = t.lo;

    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s = c0;
    int k = 0;
    float in[4] = {c1, c2, c3, c4};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        df64 q = two_sum(s, in[i]);
        s = q.hi;
        if (q.lo != 0.0f) {
            if (k < 4) b[k++] = s;
            s = q.lo;
        }
    }
    if (k < 4) b[k] = s;
    return {b[0], b[1], b[2], b[3]};
}

__device__ __forceinline__ f96 f96_add(f96 a, f96 b) {
    df64 s0 = two_sum(a.c0, b.c0);
    df64 s1 = two_sum(a.c1, b.c1);
    df64 s2 = two_sum(a.c2, b.c2);
    df64 s3 = two_sum(a.c3, b.c3);

    float c0 = s0.hi, c1 = s1.hi, c2 = s2.hi, c3 = s3.hi;
    float t0 = s0.lo, t1 = s1.lo, t2 = s2.lo, t3 = s3.lo;

    two_sum_in(c1, t0);
    three_sum(c2, t0, t1);
    three_sum2(c3, t0, t2);
    float c4 = __fadd_rn(__fadd_rn(t0, t1), t3);
    return f96_renorm(c0, c1, c2, c3, c4);
}

__device__ __forceinline__ f96 f96_sub(f96 a, f96 b) {
    return f96_add(a, f96_neg(b));
}

__device__ __forceinline__ f96 f96_mul_f(f96 a, float b) {
    df64 p0 = two_prod(a.c0, b);
    df64 p1 = two_prod(a.c1, b);
    df64 p2 = two_prod(a.c2, b);
    float p3 = __fmul_rn(a.c3, b);

    float c0 = p0.hi;
    df64 q1 = two_sum(p0.lo, p1.hi);
    float c1 = q1.hi;
    float c2 = p2.hi, t1 = p1.lo, t2 = q1.lo;
    three_sum(c2, t1, t2);
    float c3 = p3, u1 = p2.lo;
    three_sum2(c3, u1, t1);
    float c4 = __fadd_rn(u1, t2);
    return f96_renorm(c0, c1, c2, c3, c4);
}

__device__ __forceinline__ f96 f96_mul(f96 a, f96 b) {
    df64 p00 = two_prod(a.c0, b.c0);
    df64 p01 = two_prod(a.c0, b.c1);
    df64 p10 = two_prod(a.c1, b.c0);
    df64 p02 = two_prod(a.c0, b.c2);
    df64 p11 = two_prod(a.c1, b.c1);
    df64 p20 = two_prod(a.c2, b.c0);

    float c0 = p00.hi;
    float c1 = p00.lo, r1 = p01.hi, r2 = p10.hi;
    three_sum(c1, r1, r2);

    // Order-2 terms: r1, p01.lo, p10.lo, p02.hi, p11.hi, p20.hi
    float c2 = r1, e1 = p01.lo, e2 = p10.lo;
    three_sum(c2, e1, e2);
    float d0 = p02.hi, d1 = p11.hi, d2 = p20.hi;
    three_sum(d0, d1, d2);
    two_sum_in(c2, d0);

    // Order-3 terms
    float c3 = __fadd_rn(__fadd_rn(e1, d0), d1);
    c3 = __fadd_rn(c3, __fadd_rn(r2, e2));
    c3 = __fadd_rn(c3, __fadd_rn(d2, __fadd_rn(p02.lo, __fadd_rn(p11.lo, p20.lo))));
    c3 = __fmaf_rn(a.c0, b.c3, c3);
    c3 = __fmaf_rn(a.c1, b.c2, c3);
    c3 = __fmaf_rn(a.c2, b.c1, c3);
    c3 = __fmaf_rn(a.c3, b.c0, c3);

    return f96_renorm(c0, c1, c2, c3, 0.0f);
}

__device__ __forceinline__ f96 f96_div(f96 a, f96 b) {
    float q0 = __fdiv_rn(a.c0, b.c0);
    f96 r = f96_sub(a, f96_mul_f(b, q0));
    float q1 = __fdiv_rn(r.c0, b.c0);
    r = f96_sub(r, f96_mul_f(b, q1));
    float q2 = __fdiv_rn(r.c0, b.c0);
    r = f96_sub(r, f96_mul_f(b, q2));
    float q3 = __fdiv_rn(r.c0, b.c0);
    return f96_renorm(q0, q1, q2, q3, 0.0f);
}

// Subnormal-safe 96-bit square root via exact even-exponent scaling
__device__ __forceinline__ f96 f96_sqrt(f96 a) {
    if (a.c0 <= 0.0f) return f96_zero();
    int e = ilogbf(a.c0) & ~1;
    f96 s = f96_ldexp(a, -e); // s in [0.5, 4.0) -> zero subnormal underflow!
    float x0 = __fmul_rn(s.c0, rsqrtf(s.c0));
    f96 x = f96_from_f(x0);
    // 3 Newton steps: 24 -> 48 -> 96+ bits!
    x = f96_ldexp(f96_add(x, f96_div(s, x)), -1);
    x = f96_ldexp(f96_add(x, f96_div(s, x)), -1);
    x = f96_ldexp(f96_add(x, f96_div(s, x)), -1);
    return f96_ldexp(x, e >> 1);
}

// ============================================================================
// 128-bit Signed Integer Arithmetic on Device (for exact unimodular U tracking)
// ============================================================================

__device__ __forceinline__ i128 i128_zero() { return {0ULL, 0LL}; }
__device__ __forceinline__ i128 i128_from_i64(int64_t v) { return {static_cast<uint64_t>(v), (v < 0) ? -1LL : 0LL}; }

__device__ __forceinline__ i128 i128_neg(i128 a) {
    uint64_t nlo = ~a.lo + 1ULL;
    int64_t  nhi = ~a.hi + (nlo == 0ULL ? 1LL : 0LL);
    return {nlo, nhi};
}

__device__ __forceinline__ i128 i128_add(i128 a, i128 b) {
    uint64_t lo = a.lo + b.lo;
    int64_t carry = (lo < a.lo) ? 1LL : 0LL;
    return {lo, a.hi + b.hi + carry};
}

__device__ __forceinline__ i128 i128_sub(i128 a, i128 b) {
    uint64_t lo = a.lo - b.lo;
    int64_t borrow = (a.lo < b.lo) ? 1LL : 0LL;
    return {lo, a.hi - b.hi - borrow};
}

__device__ __forceinline__ i128 i128_mul_i64(i128 a, int64_t b) {
    if (b == 0) return i128_zero();
    bool neg = false;
    if (a.hi < 0) { a = i128_neg(a); neg = !neg; }
    uint64_t ub = (b < 0) ? (0ULL - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
    if (b < 0) neg = !neg;

    uint64_t lo = a.lo * ub;
    uint64_t hi_u = __umul64hi(a.lo, ub) + static_cast<uint64_t>(a.hi) * ub;
    i128 res{lo, static_cast<int64_t>(hi_u)};
    return neg ? i128_neg(res) : res;
}

// Convert exact i128 to f96 with FP64_OPS = 0 (splits into six 22-bit exact FP32 chunks!)
__device__ __forceinline__ f96 i128_to_f96(i128 a) {
    bool neg = (a.hi < 0);
    if (neg) a = i128_neg(a);
    if (a.hi == 0 && a.lo == 0ULL) return f96_zero();

    uint32_t w0 = static_cast<uint32_t>(a.lo & 0x3fffffu);
    uint32_t w1 = static_cast<uint32_t>((a.lo >> 22) & 0x3fffffu);
    uint32_t w2 = static_cast<uint32_t>(((a.lo >> 44) | (static_cast<uint64_t>(a.hi) << 20)) & 0x3fffffu);
    uint32_t w3 = static_cast<uint32_t>((static_cast<uint64_t>(a.hi) >> 2) & 0x3fffffu);
    uint32_t w4 = static_cast<uint32_t>((static_cast<uint64_t>(a.hi) >> 24) & 0x3fffffu);
    uint32_t w5 = static_cast<uint32_t>(static_cast<uint64_t>(a.hi) >> 46);

    f96 s = f96_zero();
    if (w5) s = f96_add(s, f96_from_f(ldexpf(static_cast<float>(w5), 110)));
    if (w4) s = f96_add(s, f96_from_f(ldexpf(static_cast<float>(w4), 88)));
    if (w3) s = f96_add(s, f96_from_f(ldexpf(static_cast<float>(w3), 66)));
    if (w2) s = f96_add(s, f96_from_f(ldexpf(static_cast<float>(w2), 44)));
    if (w1) s = f96_add(s, f96_from_f(ldexpf(static_cast<float>(w1), 22)));
    if (w0) s = f96_add(s, f96_from_f(static_cast<float>(w0)));
    return neg ? f96_neg(s) : s;
}

// Round f96 to nearest int64 (and exact f96 integer representation) for LLL size reduction
__device__ __forceinline__ int64_t f96_rint_i64(f96 a, f96& q_f96) {
    int64_t acc = 0;
    f96 rem = a;
    for (int step = 0; step < 4; ++step) {
        float a0 = fabsf(rem.c0);
        if (a0 < 0.5f) break;
        if (a0 >= ldexpf(1.0f, 62)) {
            acc = (rem.c0 > 0.0f) ? ((1LL << 62) - 1LL) : -((1LL << 62) - 1LL);
            rem = f96_zero();
            break;
        }
        int e = ilogbf(a0);
        int sh = (e > 22) ? (e - 22) : 0;
        float top = (sh > 0) ? truncf(ldexpf(rem.c0, -sh)) : rintf(rem.c0);
        if (top == 0.0f) break;
        int64_t chunk = (static_cast<int64_t>(top)) << sh;
        acc += chunk;
        rem = f96_sub(rem, f96_from_f(ldexpf(top, sh)));
    }
    // Final fractional rounding check on remainder rem with |rem.c0| <= 0.5
    if (rem.c0 > 0.5f || (rem.c0 == 0.5f && (rem.c1 > 0.0f || (rem.c1 == 0.0f && (acc & 1LL))))) {
        acc += 1;
    } else if (rem.c0 < -0.5f || (rem.c0 == -0.5f && (rem.c1 < 0.0f || (rem.c1 == 0.0f && (acc & 1LL))))) {
        acc -= 1;
    }
    q_f96 = i128_to_f96(i128_from_i64(acc));
    return acc;
}

// ============================================================================
// Phase Reduction & Minimax SinCos Helpers
// ============================================================================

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
    ph = __fsub_rn(ph, floorf(ph));
    if (ph >= 0.5f) ph = __fsub_rn(ph, 1.0f);
    return ph;
}

// Pure-FP32 (FP64_OPS = 0) < 0.5 ULP sincos(2*pi*frac) for frac in [-0.5, 0.5]
__device__ __forceinline__ void sincos_2pi_f32(float frac, float& s, float& c) {
    float qf = rintf(frac * 4.0f);
    int q = static_cast<int>(qf);
    float r = fmaf(-0.25f, qf, frac);
    constexpr float kTwoPiHi = 6.283185482025146484375f;
    constexpr float kTwoPiLo = -1.7484555314695172e-7f;
    float x  = fmaf(r, kTwoPiLo, r * kTwoPiHi);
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
