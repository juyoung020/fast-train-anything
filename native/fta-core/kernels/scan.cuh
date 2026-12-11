// scan part (A2): backward discounted linear recurrence y[t] = x[t] + a[t] * y[t+1]
// (returns, GAE, eligibility traces) and the forward form h[t] = a[t]*h[t-1] + b[t].
// Layout: time-major [T][B], so at every t a warp reads 32 consecutive envs (coalesced).
#pragma once
#include "common.cuh"

// Sequential per-env backward scan, inner loop unrolled UNROLL (scan-unroll). Uses explicit
// round-to-nearest mul/add so the result is bit-identical to the Rust CPU reference.
template <int UNROLL>
FTA_D void scan_discounted_row(const float* x, const float* a, float* y, int T, int B, int e, float init) {
    float c = init;
    int t = T - 1;
    for (; t + 1 >= UNROLL; t -= UNROLL) {
        float xs[UNROLL], as[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) { xs[u] = x[(size_t)(t - u) * B + e]; as[u] = a[(size_t)(t - u) * B + e]; }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) { c = __fadd_rn(xs[u], __fmul_rn(as[u], c)); y[(size_t)(t - u) * B + e] = c; }
    }
    for (; t >= 0; --t) { c = __fadd_rn(x[(size_t)t * B + e], __fmul_rn(a[(size_t)t * B + e], c)); y[(size_t)t * B + e] = c; }
}

// Affine map y_in = A*y_out + Bv composed along time; (A2,B2) after (A1,B1) means first apply 1
// (later in time) then 2.
struct FtaAff { float a, b; };
FTA_D FtaAff aff_then(FtaAff later, FtaAff earlier) {
    // y = earlier.a * (later.a * c + later.b) + earlier.b
    return {__fmul_rn(earlier.a, later.a), __fadd_rn(__fmul_rn(earlier.a, later.b), earlier.b)};
}
