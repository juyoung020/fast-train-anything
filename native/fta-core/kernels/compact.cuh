#pragma once
#include "common.cuh"

template <typename T>
FTA_D int warp_append(bool pred, T v, T* out, unsigned int* count, unsigned int cap) {
    unsigned int mask = __ballot_sync(0xffffffffu, pred);
    if (!mask) return -1;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    unsigned int base = 0;
    if (lane == leader) base = atomicAdd(count, (unsigned int)__popc(mask));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (!pred) return -1;
    unsigned int slot = base + __popc(mask & ((1u << lane) - 1u));
    if (slot < cap) out[slot] = v;
    return slot < cap ? (int)slot : -1;
}
