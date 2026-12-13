# omlins/ParallelStencil.jl — a stencil-kernel generation DSL (relevance: core)

## Overview
Generates code for several backends (CUDA, AMDGPU, Metal, KernelAbstractions, Threads, Polyester) from kernels written with the `@parallel` and `@parallel_indices` macros. Multi-GPU is used together with ImplicitGlobalGrid.jl.

## Speed claims (docs/src/overview.md)
| Item | Value |
|---|---|
| 2D shallow-ice solver | About 20x over the GPU Array implementation, 70 % of the T_eff upper bound on P100 |
| 3D poro-hydro-mechanics | Near-ideal weak scaling up to 1024 GPUs on Piz Daint |

## Techniques
1. **Macro kernel generation** (`src/parallel.jl`, `init_parallel_stencil.jl`): the same source builds both GPU and CPU versions.
2. **memopt** (`src/memopt.jl`): the loopdim dimension is looped inside the thread (`loopoffset = (blockIdx().z-1)*loopsize`). Read-only stencil inputs are cyclically cached in shared memory and registers. If `optvars` is left empty, `MAX_AUTO_OPTVARS` arrays are chosen automatically starting from those with the most accesses, excluding arrays where only one point is read. Shared-memory options cannot be used in 2-index kernels.
3. **@hide_communication** (`src/ParallelKernel/hide_communication.jl`): the boundary-width region is computed first to start boundary conditions and halo communication, and the interior is computed meanwhile. There are two pitfalls. Array broadcasts inside the block run on the default stream and break the overlap. `computation_calls>1` gives wrong results if the boundary computation depends on interior points.
4. **T_eff metric** (`docs/src/miniapps.md`): A_eff is 2×(fields updated every iteration) + (fixed fields), and recomputable fields are left out of the count. T_eff = A_eff / t_it is compared with the memcopy upper bound.
5. **Enzyme GPU AD** (`src/AD.jl`): the kernel itself is reverse-differentiated with `autodiff_deferred!`.

## Anti-patterns
- GPU Array broadcast stencils create a kernel and a temporary array per operation. About 20x slower than a hand-written kernel.

## Use in training
- Grid-environment kernels: put the z loop inside the thread and use a register cache.
- Judge kernel quality by T_eff, not FLOP/s.
- Multi-GPU environment splitting: compute the boundary first and hide communication.
- Differentiable simulation: build backpropagation with kernel-level AD.

## Sources
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/memopt.jl
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/ParallelKernel/hide_communication.jl
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/AD.jl
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/overview.md
- https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/miniapps.md
