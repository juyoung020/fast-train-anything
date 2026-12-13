# Dense influence-matrix LU via cuSOLVER getrf/getrs (workspace allocated once) (`dense-lu-cusolver`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: LU of the dense influence matrix via cuSOLVER getrf/getrs (work buffer allocated once)

## Cases

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu · CUDA_LU::init (getrf_bufferSize) / factorize / solve](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda_solvers.cu)
- Use in training: For small-to-medium dense systems, allocate the work buffer once in init and reuse it across repeated factorizations.
- Pitfalls: info is copied to the host on every factorize and solve - device synchronization every call
- Pitfalls: cusolverDnSetStream(handle, 0) pins the default stream (comment "mmmmh")

