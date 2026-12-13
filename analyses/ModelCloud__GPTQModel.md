# ModelCloud/GPTQModel

## Overview
Successor of AutoGPTQ (archived 2025-04). Runs dozens of PTQ methods (GPTQ, AWQ, QQQ, VPTQ, NVFP4, ...) layer by layer in a looper + processor structure, including Marlin, Machete, ExLlama and AllSpark kernels. This analysis concentrates on the low-level code that "makes the calibration pipeline itself fast".

## Speed claims
README-level numbers are not recorded. Code comment: addmm(out=) is 1.5x on MPS.

## Techniques
### 1. Fused GPTQ block kernel (`gptqmodel_ext/gptq_block/gptq_block.cu`)
One CTA = one row, lane = column. The pivot lane quantizes and computes the error, announces it through shared memory `pivot_error`, and after `__syncthreads` the remaining columns do `value -= err*h`. Built-in `_rn` + `--fmad=false` so that results are bit-identical to eager, NaN preserved.

### 2. Memory and synchronization
- `_propagate_block_error`: `torch.addmm(W, E, H, alpha=-1, beta=1, out=W)`: removes the temporary product buffer.
- `_static_group_of_column`: `.item()` per column (stream drain) → `tolist()` once per module.
- `_lease_workspace`: buffer pool per device and dtype; record an event on return and `wait_event` on reuse. `record_stream` is for lifetime, ordering by events.
- Hessian accumulation in byte-budget chunks, reuse of the FP32 staging buffer, recovery with damping candidates on Cholesky failure.

### 3. Multi-GPU calibration (`looper/forward_executor.py`, `utils/threadx.py`)
One serial worker per accelerator (`submit_serial`). The layer is replicated across several GPUs and the calibration batch is split for the forward pass. If one worker fails, all futures are drained before the exception propagates (preventing contamination of replicas).

### 4. Disk-based layer output cache (`looper/input_cache.py`)
Calibration intermediates go to disk with `DiskBackedLayerOutputSequence`.

## Use in training
- Turn the sequential update loop (columns, time steps) into row/entity parallelism + one serial-axis kernel: hundreds of launches → 1.
- Remove `.item()` inside the loop, `out=` accumulation, event-based buffer pool.
- Multi-GPU evaluation with one thread per GPU.

## Verification and measurement
Bit-identical design of the block kernel, `tests/test_threadx.py`, `scripts/benchmark_gptq_block.py`.

## Anti-patterns
Issue #5720: stream drain by `.item()` per column.

## Sources
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel_ext/gptq_block/gptq_block.cu
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/looper/forward_executor.py
- https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/utils/threadx.py
