# Per-backend kernels from a template DSL (`template-dsl-backends`)

- Category: `codegen`
- Bottleneck: `algorithmic-complexity`, `developer-time`, `register-pressure`
- Repositories: 4

Also known as: Generate elementwise, reduction and scan (incl. segmented) kernels from Mako templates / Generate per-backend kernels from one template-DSL source / Per-layer mustache C templates + per-target (AVX512VNNI) templates generate static C, with dimensions baked into the templates as constants / The @parallel / @parallel_indices macros generate per-backend kernels and launch settings

## Cases

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/cuda/generator.py · CUDAKernelGenerator](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/generator.py), [pyfr/backends/base/generator/lanes.py · make_lanemodel](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/generator/lanes.py)
- Use in training: Write reward, observation and dynamics in one DSL and produce the CPU verification version and the GPU version from the same source
- Pitfalls: SoA width and alignment (alignb=128, soasz=32) differ per backend, so storage-layout assumptions must not leak outside the kernel

```
class CUDAKernelGenerator(BaseGPUKernelGenerator):
    block1d = (64, 1, 1)
    block2d = (32, 8, 1)
    _ptr_arg = '{c}{t}* __restrict__ {n}'
```

### [inducer/pyopencl](../../analyses/inducer__pyopencl.md)

- Evidence: [pyopencl/elementwise.py · ElementwiseKernel](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/elementwise.py), [pyopencl/scan.py · GenericScanKernel (is_segmented)](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/scan.py), [pyopencl/reduction.py · ReductionKernel](https://github.com/inducer/pyopencl/blob/2a79474f598139298ddc29d08af71e86e8a62f34/pyopencl/reduction.py)
- Use in training: Backward segmented scans like return accumulation/GAE via a generic scan generator

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- Evidence: [src/parallel.jl · @parallel](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/parallel.jl), [src/init_parallel_stencil.jl · @init_parallel_stencil(CUDA|AMDGPU|Metal|Threads, Float64, ndims)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/init_parallel_stencil.jl)
- Use in training: Build both GPU and CPU builds from the same environment kernel source and test with the CPU build (same effect as cpu-build-of-gpu-source).

### [onera/acetone](../../analyses/onera__acetone.md)

- Evidence: [src/acetone_nnet/generator/neural_network.py · CodeGenerator (pystache.render, generate_makefile)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/generator/neural_network.py), [src/acetone_nnet/templates/AVX512VNNI/template_target_file.c.tpl · target HW templates](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/templates/AVX512VNNI/template_target_file.c.tpl)
- Use in training: Generating a trained small policy MLP as C code with dimension constants baked in for deployment and fast inference gives predictable inference with no dynamic allocation or branching

