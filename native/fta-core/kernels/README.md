CUDA sources of fta-core. `build.rs` compiles every `*.cu` here (none yet is fine) for
`FTA_CUDA_ARCHS` (default sm_80;sm_89;sm_90;sm_120). Headers (`*.cuh`) are exported to dependent
crates as `DEP_FTA_CORE_INCLUDE`, so generated module kernels `#include "common.cuh"` etc.
Owners: common.cuh (A1); philox.cuh, reduce.cu, fused_mlp.cu (A2); optim.cu, loss.cu (A3).
