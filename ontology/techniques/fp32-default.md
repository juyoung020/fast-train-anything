# FP32 default on consumer GPUs (`fp32-default`)

- Category: `precision`
- Bottleneck: `fp64-throughput`, `instruction-throughput`, `memory-bandwidth`, `memory-capacity`, `numerical-drift`
- Repositories: 6

Also known as: Data precision defaults to fp32 (16/64 selectable) / FP32 on the GPU path, with a singularity-cutoff constant RCUT / JAX default float32 / Recommend real_type=Float32 on the GPU, with the literal f0 suffix for type stability / VLM panel coordinates and induced velocities in float32 / float32 by default, x64 required if freq > 10000

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · precision: Literal[16, 32, 64] = 32](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- Use in training: Default to fp32 for bulk evaluations with low precision sensitivity, such as fitness evaluation.
- Pitfalls: turbo and bumper do not support 16-bit

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/VLM.py · VLM (docstring)](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/VLM.py), [RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py · settings.floating_point_precision](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py)
- Use in training: Halve memory of large influence-coefficient matrices with FP32 and check only final coefficients against validation data
- Pitfalls: Says float16 is also selectable, but there is no accuracy validation

```
# By default in Vortex_Lattice, VLM performs calculations based on panel coordinates with float32 precision.
# The user may also choose to use float16 or float64, but be warned that the latter can be memory intensive.
mach = np.array(mach,dtype=np.float32)
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/sim/sim.py · Sim.__init__ (freq > 10_000 and not jax_enable_x64)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py)
- Use in training: Tie precision policy to dt and check it explicitly.

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · RCUT/RCUT2 ("TODO verify that these thresholds are correct for single precision floats")](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- Use in training: Keep FP32 on consumer GPUs but validate singularity cutoff and smoothing (Vatistas sigma) constants for the precision.
- Pitfalls: Validation of the cutoff threshold in FP32 is left as a TODO

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [docs/src/heterogeneous.md · real_type ... GPU workflows typically benefit from setting this to Float32](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- Use in training: When switching to FP32, write all constants and initial conditions based on eltype to prevent hidden FP64 promotion
- Pitfalls: A Float64 literal such as dt=1.0 promotes time to Float64 - dt=1 (integer) recommended

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- Evidence: [envs/core/simulators/fighterplane/dynamics.py · update](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/dynamics.py)
- Use in training: Default precision on consumer GPUs.

