// tile part (A2): 128-bit coalesced loads/stores with cache policies, masked boundaries, XOR
// swizzled shared-memory staging and blocked<->striped exchange.
#pragma once
#include "common.cuh"

// Cache policies for tile_load/tile_store (cache-hint-loads):
//   FTA_CP_DEFAULT  ld/st.global           (reused data)
//   FTA_CP_CG       .cg  L2 only           (state shared across blocks)
//   FTA_CP_CS       .cs  streaming         (read-once / write-once rollout rows)
//   FTA_CP_NA       L1::no_allocate        (bulk gathers that must not pollute L1)
//   FTA_CP_EF       L2 evict_first policy  (large one-shot streams)
//   FTA_CP_EL       L2 evict_last policy   (weights reused every step)
enum FtaCachePolicy { FTA_CP_DEFAULT = 0, FTA_CP_CG = 1, FTA_CP_CS = 2, FTA_CP_NA = 3, FTA_CP_EF = 4, FTA_CP_EL = 5 };

template <int P>
FTA_D uint4 fta_ld128(const void* p) {
    uint4 r;
    if constexpr (P == FTA_CP_CG) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    } else if constexpr (P == FTA_CP_CS) {
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    } else if constexpr (P == FTA_CP_NA) {
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    } else if constexpr (P == FTA_CP_EF || P == FTA_CP_EL) {
        uint64_t pol;
        if constexpr (P == FTA_CP_EF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    } else {
        r = *reinterpret_cast<const uint4*>(p);
    }
    return r;
}

template <int P>
FTA_D void fta_st128(void* p, uint4 v) {
    if constexpr (P == FTA_CP_CS) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    } else if constexpr (P == FTA_CP_NA) {
        asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    } else if constexpr (P == FTA_CP_CG) {
        asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    } else {
        *reinterpret_cast<uint4*>(p) = v;
    }
}

// Load N contiguous T starting at element i0 of a buffer of n elements into registers.
// Interior + 16-byte aligned: all 128-bit loads are issued first, values are only touched
// afterwards (deferred-register-shuffle). Boundary/misaligned tiles: predicated scalar loads
// (mask-only-boundary-tiles), out-of-range elements get `fill`.
template <typename T, int N, int P = FTA_CP_DEFAULT>
FTA_D void tile_load(const T* base, size_t i0, size_t n, T (&r)[N], T fill = T(0)) {
    static_assert((N * sizeof(T)) % 16 == 0, "tile_load: N*sizeof(T) must be a multiple of 16 bytes");
    constexpr int V = N * sizeof(T) / 16;
    const T* p = base + i0;
    if (i0 + N <= n && ((uintptr_t)p & 15) == 0) {
        uint4 v[V];
#pragma unroll
        for (int k = 0; k < V; ++k) v[k] = fta_ld128<P>(reinterpret_cast<const uint4*>(p) + k);
#pragma unroll
        for (int k = 0; k < V; ++k) reinterpret_cast<uint4*>(r)[k] = v[k];
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) r[k] = (i0 + k < n) ? p[k] : fill;
    }
}

template <typename T, int N, int P = FTA_CP_DEFAULT>
FTA_D void tile_store(T* base, size_t i0, size_t n, const T (&r)[N]) {
    static_assert((N * sizeof(T)) % 16 == 0, "tile_store: N*sizeof(T) must be a multiple of 16 bytes");
    constexpr int V = N * sizeof(T) / 16;
    T* p = base + i0;
    if (i0 + N <= n && ((uintptr_t)p & 15) == 0) {
#pragma unroll
        for (int k = 0; k < V; ++k) fta_st128<P>(reinterpret_cast<uint4*>(p) + k, reinterpret_cast<const uint4*>(r)[k]);
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k)
            if (i0 + k < n) p[k] = r[k];
    }
}

// XOR swizzle for a shared-memory tile with rows of ROW_BYTES (multiple of 128): the 16-byte
// chunk c of row r lives at chunk c ^ (r & 7), so a warp reading one column (same c, rows r..r+7)
// touches 8 different bank groups (smem-swizzle-bank-conflict).
template <int ROW_BYTES>
FTA_HD int swz_offset(int row, int byte_in_row) {
    static_assert(ROW_BYTES % 128 == 0, "swizzled rows must be multiples of 128 bytes");
    int chunk = byte_in_row >> 4;
    return row * ROW_BYTES + (((chunk ^ (row & 7)) << 4) | (byte_in_row & 15));
}
// Padded alternative for small odd tiles where swizzle does not apply (smem-row-padding):
// row stride n+1 words.
FTA_HD int pad_offset(int row, int col, int n) { return row * (n + 1) + col; }

// blocked <-> striped exchange through smem (blocked-to-striped-exchange): in "blocked" each
// thread owns ITEMS consecutive elements (ILP, vector IO); in "striped" element k of thread t is
// at k*THREADS + t (coalesced scalar IO). smem must hold THREADS*ITEMS T.
template <typename T, int ITEMS, int THREADS>
FTA_D void tile_blocked_to_striped(T (&r)[ITEMS], T* smem) {
    int t = threadIdx.x;
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) smem[t * ITEMS + k] = r[k];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) r[k] = smem[k * THREADS + t];
    __syncthreads();
}
template <typename T, int ITEMS, int THREADS>
FTA_D void tile_striped_to_blocked(T (&r)[ITEMS], T* smem) {
    int t = threadIdx.x;
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) smem[k * THREADS + t] = r[k];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) r[k] = smem[t * ITEMS + k];
    __syncthreads();
}
