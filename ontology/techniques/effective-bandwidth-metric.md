# T_eff = bytes read and written / time, against the memcopy bound (`effective-bandwidth-metric`)

- Category: `diagnose`
- Bottleneck: `measurement-error`, `memory-bandwidth`
- Repositories: 5

Also known as: Compare T_eff = A_eff / t_it (A_eff = 2 x updated fields + fixed fields, excluding recomputable fields) against the memcopy upper bound / Declare read/write bytes to compute GB/s and % of peak automatically / Evaluate memory-bound kernels by % of theoretical bandwidth instead of GFLOPS / Print effective bandwidth (bytes read+written / time) alongside theoretical peak bandwidth / Report model memory throughput (required bytes/time) as % of rated

## Cases

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- Evidence: [media/2025-07-10-membound-sol.md · Memory throughput](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- Use in training: Target 85-90% of rated HBM for reduction/normalization kernels

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- Evidence: [matvec/README.md · Achieves 78.114754 % of peak Memory Bandwidth (cuBLAS)](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/matvec/README.md)
- Use in training: Set targets for env-step and GEMV kernels
- Pitfalls: cuBLAS SGEMV is also at 78% of theoretical bandwidth - set the target to the measured memcpy ceiling, not 100%

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/state.cuh · add_global_memory_reads, add_global_memory_writes](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/state.cuh)
- Use in training: Immediately see what % of HBM peak a memory-bound env kernel reaches

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [include/profile_utils.cuh · compute_effective_bandwidth / print_device_info (Peak Bandwitdh)](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/include/profile_utils.cuh), [https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ · 9.2.2 Effective Bandwidth Calculation](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- Use in training: For each env step kernel, use the effective/theoretical bandwidth ratio to see the headroom left to the memory limit

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- Evidence: [docs/src/miniapps.md · Performance metric (T_eff)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/docs/src/miniapps.md)
- Use in training: Compare the 'bytes/time that are truly required' of an environment step kernel against the memcopy upper bound to judge the remaining headroom.
- Pitfalls: FLOP/s is misleading for bandwidth-bound code.

