# Hoist loop-invariant global loads into locals outside the loop, store once at the end (`licm-global-loads`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Hoist loop-invariant global-variable loads into local variables outside the loop and store once at the end

## Cases

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/transforms/cache_loop_invariant_global_vars.cpp · CacheLoopInvariantGlobalVars](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/cache_loop_invariant_global_vars.cpp), [taichi/transforms/loop_invariant_code_motion.cpp · LoopInvariantCodeMotion](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/loop_invariant_code_motion.cpp)
- Use in training: Avoid repeatedly reading the same global value in a kernel's inner loops (substeps, iterative solvers)

