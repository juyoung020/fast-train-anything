# GPU kernels
- Measurement is the harness's: step and kernel times are in `.tfa/gap.json` and `## Measured`; one kernel is timed with `tfa kbench`.
- Techniques: fusion, CUDA Graph, fewer launches, coalesced access, occupancy/registers, tensor cores, persistent/megakernels.
- Equivalence: reduction order changes floats — expect `small_float_drift` and fix the reduction tree.
