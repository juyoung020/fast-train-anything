# One thread = one entity (`thread-per-entity`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `low-occupancy`, `memory-roundtrip`
- Repositories: 4

Also known as: One CUDA thread computes an entire 6-DoF step for one aircraft / One aircraft = one thread / One thread = one (evaluation point i, influence panel j) pair, 2D templated block / One thread = one trajectory

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/kernels/tsit5_template.cu.in · tsit5_fwd_one](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- Use in training: Integrate continuous dynamics for tens of thousands of parallel envs in one kernel, one thread per env.
- Pitfalls: CUDA tsit5 template supports only one scalar parameter per trajectory

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/gen/fdm_kernel.cu · fdm_step_batch](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/fdm_kernel.cu)
- Use in training: Base structure for running hundreds of thousands of envs in one kernel.
- Pitfalls: FdmState is 808 B AoS so access is uncoalesced; not converted to SoA

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · stick_step](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Use in training: For RL sims with tens of thousands of independent entities, put all per-frame computation in one kernel with one thread per entity.

```
extern "C" __global__ void __launch_bounds__(128)
stick_step(int N, int n_sub, CORE_ARGS, ...)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    Core c; core_load(c, P, i, N);
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · kernel_influence<X,Y> (__launch_bounds__(X*Y*Z))](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- Use in training: Spread N x M interactions (influence matrices, pair distances) over a 2D grid and bake the block size in as a template constant.

