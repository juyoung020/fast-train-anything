// compact part (A2): stream compaction for contact pairs / alive lists.
//  - deterministic: count -> exclusive scan of block counts -> write (stable order, independent
//    of scheduling); launchers in device_parts.cu (fta_compact).
//  - fast append: warp-aggregated atomic reservation (one atomicAdd per warp via ballot/popc,
//    lane offsets from the ballot mask); order is not deterministic.
#pragma once
#include "common.cuh"

// Append `v` when `pred`; returns the slot (or -1). All lanes of the warp must call it.
// Capacity-checked: slots >= cap are dropped and counted in *count (caller compares count to cap
// outside the step, the overflow-counter rule of the graph checklist).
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
