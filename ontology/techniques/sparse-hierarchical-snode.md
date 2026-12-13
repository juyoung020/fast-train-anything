# Hierarchical sparse data structure of stacked dense/bitmasked/pointer/dynamic nodes with active block list generation (listgen) (`sparse-hierarchical-snode`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Hierarchical sparse data structures stacking dense/bitmasked/pointer/dynamic nodes, with active-block list generation (listgen)

## Cases

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/runtime/llvm/runtime_module/node_bitmasked.h · Bitmasked](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/node_bitmasked.h), [taichi/runtime/llvm/runtime_module/runtime.cpp · element_listgen_root](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/runtime/llvm/runtime_module/runtime.cpp)
- Use in training: Memory and compute only for grid cells occupied by particles (MPM, fluids)
- Pitfalls: Sparse-structure listgen costs on every struct-for - a gain only when the active block count is small (inferred)

