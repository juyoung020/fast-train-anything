# taichi-dev/taichi — a parallel DSL compiler for simulation

## Overview
`@ti.kernel` lowers Python code to IR and compiles it to LLVM (CUDA/CPU) and SPIR-V. Compiler passes automatically fix patterns common in simulation code (global atomic sums, neighboring grid reads, loop-invariant global loads). When porting a simulation, the "hand tricks" are organized as pass names, which makes a good checklist.

## Speed claims
No numbers read from the repository code.

## Techniques (compiler passes = a hand-optimization checklist)
| Pass | What it does | By hand |
|---|---|---|
| `make_thread_local.cpp` | global atomic reduction → TLS accumulation + one atomic per thread | accumulate in registers and do one atomic at the end |
| `runtime.cpp: reduce_add_f32` | if the active mask is full, `shfl_down` 16→1 and only lane 0 does the atomic | warp reduction |
| `demote_atomics.cpp` | atomic on an address unique to the loop → load/add/store | remove the atomic if ownership is certain |
| `make_block_local.cpp` | struct-for neighbor reads → a shared-memory scratchpad (BLS) | stencil tile cache |
| `cache_loop_invariant_global_vars.cpp` | loop-invariant global → local variable, stored at the end | register promotion |
| `check_out_of_bound.cpp` | range checks in debug builds | assert |

### Warp reduction code
```cpp
uint32_t mask = cuda_active_mask();
if (mask != 0xFFFFFFFF) atomic_add(result, val);         // only some active: do it safely
else { w = warp_reduce_add(0xFFFFFFFF, val);              // offset 16,8,4,2,1
       if ((thread_idx() & 31) == 0) atomic_add(result, w); }
```

### Sparse SNode
Stack dense/bitmasked/pointer/dynamic nodes into a hierarchical sparse grid. Before a struct-for, build a list of active elements (listgen) and distribute it with a grid stride (`c_step = grid_dim()*block_dim()`).

## Use in training
For summing rewards and statistics, use three stages TLS→warp→atomic instead of atomics. Grid simulations use BLS. Since Genesis uses a DSL of the same lineage, those passes also apply to Genesis kernels.

## Anti-patterns
- BLS supports neither writes nor mixed read+accumulate, so kernels must be split into read-only/accumulate-only to benefit.

## Sources
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_thread_local.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/demote_atomics.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_block_local.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/cache_loop_invariant_global_vars.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/runtime.cpp
- https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/node_bitmasked.h
