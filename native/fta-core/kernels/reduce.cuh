// reduce part (A2): warp-shuffle and block reductions with a deterministic mode whose combine
// order is a fixed function of n only (never of grid size, block count or batch size).
#pragma once
#include "common.cuh"

#define FTA_RED_BLOCK 256
#define FTA_RED_ITEMS 8
#define FTA_RED_CHUNK (FTA_RED_BLOCK * FTA_RED_ITEMS)

enum FtaRedOp { FTA_SUM = 0, FTA_SUMSQ = 1, FTA_ABSMAX = 2, FTA_DOT = 3 };

FTA_D float fta_combine(int op, float a, float b) { return op == FTA_ABSMAX ? fmaxf(a, b) : __fadd_rn(a, b); }
FTA_D float fta_term(int op, float x, float y) {
    switch (op) {
        case FTA_SUMSQ: return __fmul_rn(x, x);
        case FTA_ABSMAX: return fabsf(x);
        case FTA_DOT: return __fmul_rn(x, y);
        default: return x;
    }
}

// Butterfly (xor) warp reduce: every lane ends with the same value; order fixed.
FTA_D float warp_reduce(float v, int op = FTA_SUM) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fta_combine(op, v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Block reduce: warp butterfly, one smem slot per warp, warp 0 butterflies the slots. Fixed
// tree order (deterministic); result valid in every thread. smem >= 32 floats.
template <int BLOCK>
FTA_D float block_reduce(float v, float* smem, int op = FTA_SUM) {
    constexpr int NW = BLOCK / 32;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_reduce(v, op);
    __syncthreads();
    if (lane == 0) smem[w] = v;
    __syncthreads();
    float r = 0.f;
    if (w == 0) {
        r = lane < NW ? smem[lane] : 0.f;
        r = warp_reduce(r, op);
        if (lane == 0) smem[0] = r;
    }
    __syncthreads();
    r = smem[0];
    return r;
}

// Thread-local accumulation over a CHUNK with 4 independent accumulators (multi-accumulator-unroll),
// element b*CHUNK + t + k*BLOCK (coalesced, thread-coarsened); combine ((a0+a1)+(a2+a3)).
FTA_D float fta_thread_chunk(int op, const float* x, const float* y, size_t n, size_t base) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < FTA_RED_ITEMS; ++k) {
        size_t i = base + threadIdx.x + (size_t)k * FTA_RED_BLOCK;
        float t = i < n ? fta_term(op, x[i], y ? y[i] : 0.f) : 0.f;
        a[k & 3] = fta_combine(op, a[k & 3], t);
    }
    return fta_combine(op, fta_combine(op, a[0], a[1]), fta_combine(op, a[2], a[3]));
}
