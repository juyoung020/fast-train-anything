# Block active AD types from GPU kernels via a compile-time type trait (su2_gpu_capable_v), keeping the host path (`gpu-capability-type-gate`)

- Category: `gpu-residency`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Block active AD types from going to GPU kernels with a compile-time type trait (su2_gpu_capable_v) and keep the host path

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/include/code_config.hpp · SU2_ENABLE_CUDA_KERNELS (HAVE_CUDA && !CODI_FORWARD_TYPE)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/code_config.hpp)
- Use in training: When producing differentiable and non-differentiable builds from the same source, restrict the types that may enter GPU kernels at compile time

