# state-spaces/mamba analysis

## Overview
The official implementations of Mamba (selective SSM) and Mamba-2 (SSD). From a simulation and RL viewpoint, the most useful part is the **hardware-friendly kernel that turns a linear recurrence into a parallel scan**. Commit read `e9594ce`.

## Techniques
1. **Associative-operator scan** (`selective_scan_common.h::SSMScanOp`): `(a0,b0)∘(a1,b1) = (a1·a0, a1·b0 + b1)`. a = exp2(Δ·A·log2e), b = Δ·B·u. `cub::BlockScan<..., BLOCK_SCAN_WARP_SCANS>`.
2. **Chunk prefix carry-over**: chunk = number of threads × items, and the prefix at the chunk end is passed on with `smem_running_prefix`. The state h is not written to HBM.
3. **Backward recomputation**: `reverse_scan.cuh` reverse block scan.
4. **Load**: WARP_TRANSPOSE, direct vector IO for even lengths.
5. **BOOL_SWITCH**: turns runtime flags into templates.
6. **Mamba-2 SSD** (`ops/triton/ssd_*.py`): a 5-step decomposition of matrix multiplication within chunks + state passing between chunks.

## Verification
`tests/ops/test_selective_scan.py`: comparison with the sequential reference.

## Use in training
GAE (δ_t + γλ·A_{t+1}), discounted returns and linear-system rollouts map directly to the (a,b) scan. For long episodes, keep the state only in registers/smem with chunks + prefix carry-over.

## Sources
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_common.h
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/reverse_scan.cuh
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_combined.py
