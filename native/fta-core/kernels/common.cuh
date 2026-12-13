#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define FTA_HD __host__ __device__ __forceinline__
#define FTA_D __device__ __forceinline__
#define FTA_EXPORT extern "C"

#define FTA_LAUNCH_RETURN() return (int)cudaGetLastError()

#ifdef FTA_DEBUG_BOUNDS
#define FTA_BOUNDS(i, n)                                                                           \
    do {                                                                                           \
        if ((size_t)(i) >= (size_t)(n)) {                                                          \
            printf("fta bounds: %s:%d index %lld >= %lld\n", __FILE__, __LINE__, (long long)(i), \
                   (long long)(n));                                                                \
            __trap();                                                                              \
        }                                                                                          \
    } while (0)
#else
#define FTA_BOUNDS(i, n) ((void)0)
#endif

#define FTA_SENTINEL_BYTE 0xA5u
#define FTA_SENTINEL_F32_BITS 0x7FC0A5A5u

FTA_HD float fta_bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
FTA_HD __nv_bfloat16 fta_f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

FTA_HD int fta_cdiv(long long a, long long b) { return (int)((a + b - 1) / b); }

struct FtaStepCtl {
    unsigned long long step;
    unsigned int nonfinite;
    unsigned int skipped;
};
