# juyoung020/jsbsim-f16-cuda

## Overview
The whole JSBSim 1.3.0 `f16.xml` (FLCS, aerodynamic tables, F100-PW-229, fuel tanks, AB2/AB3 integration) moved into a single CUDA C++ kernel. 1 aircraft = 1 thread, 120 Hz, flat Earth + rotation. Our own repository and the reference point.

## Speed claims
| Item | Value | Source |
|---|---|---|
| Kernel | 2.95 G aircraft-frames/s (262,144 aircraft, fp32, RTX 5070 Ti) = 24.6 M aircraft-seconds/s | README |
| vs JSBSim 32 processes | 1,240× | docs/benchmarks.md |
| vs torch+CUDA graph | 87–227× (by batch) | docs/benchmarks.md |
| torch graph effect | 18.9 M → 33.8 M (1.8×) | docs/benchmarks.md |
| end-to-end | SB3 28 processes ≈4,200 → 525,692 env-steps/s (125×) | docs/benchmarks.md |
| Effect of replacing the kernel | iteration 19.0 s → 15.6 s, physics share 0.2 % | docs/benchmarks.md |

## Techniques
### Kernel structure: `thread-per-entity`, `substeps-in-kernel`, `soa-layout`
```cpp
#pragma unroll 1
for (int k = 0; k < n_sub; ++k) { Pre s; core_pre(c, s, E); core_post(...); }
core_store(c, P, i, N);
```
- Effect: a graph removes only launches and cannot remove round trips of intermediate values → the fused kernel gives 87–227×. Saturates from 65,536 aircraft.

### Code generation: `codegen-from-model`, `single-source-dual-precision`, `nvrtc-runtime-cache`
- Coefficient tables and constants are read from the torch module to generate source (`lit` gives exact literals per dtype), fp32/fp64 via `REAL` macros.
- NVRTC CUBIN + SHA1 (source, options, CUDA, SM) cache, `tmp → os.replace` atomic saving.

### Precision and tables: `fma-control`, `table-interp-search`
- `--fmad=false` → relative 5.3e-14 against torch. Coefficients on the same axis share the bracket index.

### Measurement: `amdahl-split-timing`, `measure-warmup-batch-sync`
- End-to-end upper bound by the Amdahl formula. Warm-up, ≥3 s, retrim excluded, better of two runs.

## Verification
- `fdm_verify.py`: JSBSim state (AB history, 9 FLCS delay buffers, tanks, CG, etc. per row) is copied and compared for 1 frame. Control-surface error 0.
- `--negative`: fails with ẇ exceeding 100x when the vertical centrifugal term is removed.
- Lesson: a 300–2,000x improvement in 1-frame error reduced the 60 s trajectory error by only 20% → the trajectory is not a fidelity metric.

## Anti-patterns
- Speeding up only the simulation speeds up training only by the physics share.
- With CPU only, JSBSim multiprocess (2.38 M) is faster than torch CPU batch (0.86 M).

## Sources
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/nvrtc.py
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/benchmarks.md
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/verification.md
- https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/examples/bench.py
