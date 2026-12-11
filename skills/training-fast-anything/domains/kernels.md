# GPU kernels
- Measure correctly: CUDA is asynchronous. Time with events, enqueue N launches and synchronize once, warm up (JIT/autotune), report `TFA_MICRO kernel_ms=.. launch_ms=.. sync_ms=.. h2d_ms=..` lines; `tfa bench --micro` checks for missing sync.
- Do not benchmark while another process uses the GPU (`tfa doctor` shows it).
- Techniques: fusion, CUDA Graph, fewer launches, coalesced access, occupancy/registers, tensor cores, persistent/megakernels.
- Equivalence: reduction order changes floats — expect `small_float_drift` and fix the reduction tree, or ask for a tolerance.
