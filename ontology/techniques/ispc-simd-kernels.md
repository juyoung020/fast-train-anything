# Write CPU SIMD kernels in ISPC (uniform/varying overloads) (`ispc-simd-kernels`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: Write CPU SIMD kernels with ISPC (uniform/varying overloads)

## Cases

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc · kernel_biosavart / kernel_influence (uniform and varying float<3> overloads)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu_kernels.ispc)
- Use in training: Writing CPU batch-environment kernels in ISPC gives SSE/AVX/AVX-512 SIMD from the same source.
- Pitfalls: Branches (RCUT cutoff) are handled by masks in SIMD lanes - cost nearly unchanged

