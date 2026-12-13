# Fixed-width (8) chunked arrays (AoSoA) + padding to induce compiler autovectorization (`chunked-aosoa-autovec`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Fixed-width (8) chunk arrays (AoSoA) + padding to induce compiler auto-vectorization

## Cases

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- Evidence: [source/opencopter/config.d · enum size_t chunk_size = 8](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/config.d), [source/opencopter/memory.d · alias Chunk = double[chunk_size] / allocate_dense_chunk](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/memory.d), [source/opencopter/wake.d · actual_wake_history / actual_radial_elements (rounded up to a multiple of chunk_size), compute_filament_induced_velocities](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/wake.d), [source/opencopter/math/vectorarray.d · VecChunkT (static foreach + array-slice operations)](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/vectorarray.d)
- Use in training: Laying out CPU batched-environment state as (entities/8) x fields x 8 chunks vectorizes loops at the SIMD width as is.
- Pitfalls: README warning - a -native build can give a large performance gain but is not portable
- Pitfalls: Remaining-element handling is needed so padding elements do not leak into results

```
enum size_t chunk_size = 8;
alias Chunk = double[chunk_size];
immutable actual_radial_elements = radial_elements%chunk_size == 0 ? radial_elements
    : radial_elements + (chunk_size - radial_elements%chunk_size);
```

