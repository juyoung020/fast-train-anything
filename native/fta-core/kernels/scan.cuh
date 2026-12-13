#pragma once
#include "common.cuh"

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

struct FtaAff { float a, b; };
FTA_D FtaAff aff_then(FtaAff later, FtaAff earlier) {

    return {__fmul_rn(earlier.a, later.a), __fadd_rn(__fmul_rn(earlier.a, later.b), earlier.b)};
}
