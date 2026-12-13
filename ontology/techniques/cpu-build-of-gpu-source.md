# Test a CPU build of the same kernel source (`cpu-build-of-gpu-source`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 3

Also known as: Build the same .cu.in as a host main reading stdin when not __CUDACC__ / Run the same kernel on a CPU (LLVM x64/arm64) backend / Run the same sim code on a CPU backend (mw_cpu)

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/kernels/tsit5_template.cu.in · #ifdef __CUDACC__ (host/device dual)](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- Use in training: Test kernel logic even in CI without GPUs.

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/cpu_exec.cpp · ThreadPoolExecutor](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cpu_exec.cpp)
- Use in training: Reproduce GPU bugs with CPU debuggers and visualization

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/transforms/make_cpu_multithreaded_range_for.cpp · make_cpu_multithreaded_range_for](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_cpu_multithreaded_range_for.cpp)
- Use in training: Compare GPU results against the CPU backend

