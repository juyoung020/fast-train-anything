# Swap serial/OpenMP/pthreads/CUDA/HIP/SYCL/RAJA/MPI backends behind one NVector abstraction (`pluggable-vector-backend`)

- Category: `sim-porting`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Swap serial/OpenMP/pthreads/CUDA/HIP/SYCL/RAJA/MPI backends through a single NVector abstraction

## Cases

### [llnl/sundials](../../analyses/llnl__sundials.md)

- Evidence: [src/nvector/ · cuda, hip, sycl, openmp, raja, mpiplusx, manyvector](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/)
- Use in training: Keep the integrator algorithm as is and move only the vector-op layer to GPU to narrow porting scope.

