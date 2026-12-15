# GPU kernels
- Measurement is the harness's: step and kernel times of the latest end measurement are in `.tfa/gap.json`; one kernel is timed with `tfa kbench`.
- Techniques: fusion, CUDA Graph, fewer launches, coalesced access, occupancy/registers, tensor cores, persistent/megakernels.
- Equivalence: a new reduction order changes float results; when verify fails by a few ulp after such a change, restore the reference's reduction order.
