// philox part (A2): counter-based Philox4x32-10 (Salmon et al., Random123). Stateless: a value is
// a pure function of (seed, counter), so replay, backward and verification regenerate it.
// fta counter convention: ctr = {env, draw_block, step, site}, key = {seed_lo, seed_hi}.
#pragma once
#include "common.cuh"

#define FTA_PHILOX_M0 0xD2511F53u
#define FTA_PHILOX_M1 0xCD9E8D57u
#define FTA_PHILOX_W0 0x9E3779B9u
#define FTA_PHILOX_W1 0xBB67AE85u

FTA_HD uint4 philox4x32(uint4 c, uint2 k) {
#pragma unroll
    for (int r = 0; r < 10; ++r) {
#ifdef __CUDA_ARCH__
        uint32_t hi0 = __umulhi(FTA_PHILOX_M0, c.x), lo0 = FTA_PHILOX_M0 * c.x;
        uint32_t hi1 = __umulhi(FTA_PHILOX_M1, c.z), lo1 = FTA_PHILOX_M1 * c.z;
#else
        uint64_t p0 = (uint64_t)FTA_PHILOX_M0 * c.x, p1 = (uint64_t)FTA_PHILOX_M1 * c.z;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0, hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
#endif
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += FTA_PHILOX_W0;
        k.y += FTA_PHILOX_W1;
    }
    return c;
}
// [0,1) with 24 bits; exactly representable, identical on host and device
FTA_HD float fta_u01(uint32_t x) { return (float)(x >> 8) * 5.9604644775390625e-8f; }
// (0,1] for logs
FTA_HD float fta_u01_open0(uint32_t x) { return (float)((x >> 8) + 1) * 5.9604644775390625e-8f; }
