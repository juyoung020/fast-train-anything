# Handle symmetric boundaries in-kernel via mirrored evaluation points (store only half the grid) (`symmetry-in-kernel`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 2

Also known as: Handle ground effect and symmetry by mirror-position evaluation (no symmetric panels created) / Handle the symmetry boundary inside the kernel with mirror-image evaluation points (store only half the lattice)

## Cases

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · kernel_symmetry](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh), [vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc · kernel_symmetry](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc)
- Use in training: For left-right symmetric problems halve the unknowns - influence-matrix and LU cost drop to 1/4-1/8.

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- Evidence: [flow5-lib/analysis3d/p3analysis.cpp · Comment - To avoid building a symmetric panel, calculate the influence of this panel at a symmetric point below the surface](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/p3analysis.cpp)
- Use in training: Handle mirror symmetry by inverting the evaluation point instead of duplicating data.

