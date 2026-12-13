# PyFR/PyFR analysis

## Overview
High-order Flux Reconstruction (FR) unsteady flow solver (Python). Physics kernels are written in a Mako template DSL, and CUDA/HIP/Metal/OpenCL/OpenMP source is generated and compiled at run time. Commit read: `6c98fd7`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| No quantitative numbers in the repository | - | In the papers (estimated) |

## Techniques
1. **Template DSL → per-backend kernels** (`pyfr/backends/cuda/generator.py::CUDAKernelGenerator`). The generator attaches `__restrict__`, launch bounds, block 1D (64)/2D (32×8) and shared-memory layout. Dimensions, number of variables and `fpdtype_t` are baked in as constants so loops unroll. Training: keep rewards and dynamics in one DSL source and generate the CPU/GPU versions from the same place.
2. **GiMMiK constant-matrix matmul autotuning + feedback** (`cuda/gimmik.py::_mul`). The generator is fed back, through `kgen.send(kdata)`, the run time, registers and local memory of the previous candidate to choose the next. If there is spilling, the L1 carveout is increased. 10 candidates × 5 measurements, and a replacement must be `ifac`x faster than the existing best. Non-constant matrices go to cuBLASLt.
   ```python
   src, meta = kgen.send(kdata)
   dt = self._benchmark(lambda s: kern.exec_async(s, params), nbench=self.nbench)
   if best_kern is None or dt < ifac*best_kern[-1]: best_kern = (...)
   ```
3. **NVRTC + disk cache** (`cuda/compiler.py::CUDACompiler.build`, `pyfr/cache.py::ObjectCache`). Key = hash of driver version, name, source and flags. Writes go uuid temp file → rename (atomic), and above 128MB it is cleaned in atime order. Default flags `--ftz=true --fmad=true`.
4. **CUDA Graph** (`cuda/types.py::CUDAGraph.run`). Only the changed kernel parameters are updated with `set_kernel_node_params`, without re-recording. MPI dependencies are graph event nodes.
5. **Compensated-sum state accumulation** (`integrators/kernels/add_with_comp.mako`, `makoutil.py::twosum/fasttwosum/compadd`). The RK stage update uses TwoSum in hi/lo registers, and `#pragma pyfr fp-precise` prevents the compiler from re-associating. Pitfall: fast-math/FMA defeats the compensation. Training: suppress long-term accumulation drift of an FP32 GPU simulation without FP64.
6. **PI step control + learned stable dt upper bound** (`explicit/controllers.py::ExplicitPIController`, `controllers.py::_update_dtlim`). If acceptance continues for confirm times the bound is multiplied by probe; if rejected, backoff×dt.
7. **Morton renumbering** (`partitioners/renumber.py::ElementRenumberer`), adopted only when the new order is at least 5% better than the existing one.
8. **Polynomial approximation function generation** (`makoutil.py::polyfit`).

## Verification and measurement
Tests are outside the repository (PyFR-Test-Cases). Tuning measurement saves/restores the output buffer + random inputs. NVTX annotation option.

## Anti-patterns
- The default `--fmad=true --ftz=true` conflicts with bit reproducibility; verification builds must turn it off with cflags.
- The adaptive-step error estimate synchronizes every step with `wait=True`+Allreduce.

## Sources
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/gimmik.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/compiler.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/cuda/types.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/kernels/add_with_comp.mako
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/explicit/controllers.py
- https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/partitioners/renumber.py
