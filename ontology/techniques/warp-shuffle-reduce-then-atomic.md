# If the warp is full, 5-step shfl_down reduction then atomics only from lane 0; otherwise plain atomics (`warp-shuffle-reduce-then-atomic`)

- Category: `kernel-structure`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: If the warp is full, do a 5-step shfl_down reduction and then an atomic only on lane 0, otherwise just an atomic

## Cases

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/runtime/llvm/runtime_module/runtime.cpp · DEFINE_REDUCTION (reduce_add_f32)](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/runtime.cpp)
- Use in training: Cut atomic operations converging on the same address 32x to 1 per warp
- Pitfalls: If only some lanes are active due to a branch the reduction is skipped (32 atomics) - the active-mask check is the key to correctness

```
uint32_t mask = cuda_active_mask();
if (mask != 0xFFFFFFFF) { atomic_add(result, val); }
else { warp_result = warp_reduce_add(0xFFFFFFFF, val);   // offset 16,8,4,2,1
       if ((thread_idx() & 31) == 0) atomic_add(result, warp_result); }
```

