// fta-core common device header (A1). Included by every fta-core kernel and by generated slot
// kernels (`#include "common.cuh"` via DEP_FTA_CORE_INCLUDE).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define FTA_HD __host__ __device__ __forceinline__
#define FTA_D __device__ __forceinline__
#define FTA_EXPORT extern "C"

// Launch-wrapper error convention: every extern "C" launcher returns a cudaError_t as int
// (0 = ok), checked once on the Rust side. No exceptions, no host sync.
#define FTA_LAUNCH_RETURN() return (int)cudaGetLastError()

// Bounds checks on arena views (check-out-of-bound-debug): compiled only when the module is
// built with -DFTA_DEBUG_BOUNDS (debug / verify builds); release kernels carry no check branch
// (unchecked-fast-path-ops). On failure the kernel traps, which surfaces as a sticky launch error.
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

// Sentinel conventions shared with verify_harness (R5-2): float outputs NaN with this payload,
// integer/byte outputs 0xA5 in every byte.
#define FTA_SENTINEL_BYTE 0xA5u
#define FTA_SENTINEL_F32_BITS 0x7FC0A5A5u

FTA_HD float fta_bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
FTA_HD __nv_bfloat16 fta_f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

// Ceil-div and grid helper used by every launcher (reduction-launch-heuristics live in reduce.cuh).
FTA_HD int fta_cdiv(long long a, long long b) { return (int)((a + b - 1) / b); }

// Device step counter: graph replays read the current step from device memory (never a host
// scalar baked into the graph). Layout of the runner's device control block.
struct FtaStepCtl {
    unsigned long long step;  // advanced by the runner's last node each replay
    unsigned int nonfinite;   // sticky flag set by loss/optimizer when a non-finite value appears
    unsigned int skipped;     // optimizer updates skipped (non-finite)
};
