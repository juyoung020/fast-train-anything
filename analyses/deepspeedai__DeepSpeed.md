# deepspeedai/DeepSpeed — ZeRO, offload, CPU SIMD Adam

## Overview
The originator of ZeRO memory sharding. The core from the training-speedup view is (1) ZeRO 1/2/3, (2) ZeRO-3 execution-trace prefetch, (3) SIMD Adam for CPU offload, (4) multi-tensor-apply fused optimizers. The README has only links to papers and blogs instead of benchmark numbers, so speed_claims is left empty.

## Techniques
### 1. ZeRO (`deepspeed/runtime/zero/stage_1_and_2.py`, `stage3.py`)
Stage 1 optimizer state, stage 2 + gradients, stage 3 + parameter sharding. Contiguous gradient buffer (`contiguous_gradients`), IPG bucket (`reduce_bucket_size=5e8`), `overlap_comm` (off by default).
### 2. Trace-based prefetch (`partitioned_param_coordinator.py`)
First step RECORD → store the submodule order → afterwards all-gather ahead by `prefetch_bucket_sz` in that order, defer release if within `max_reuse_distance_in_numel`. If the order differs, INVALID.
### 3. CPU SIMD Adam (`csrc/includes/simd.h`, `cpu_adam.h`)
ISA abstraction through macros (AVX512 `_mm512_fmadd_ps`, NEON, SVE, RVV). Tail handling by reducing the span unroll width with `Step_8 → Step_4 → Step_1`. OpenMP per 128M-element TILE. A BF16 copy is written in the same loop right after the update (`set_params_copy`). BF16 conversion uses integer operations for round-to-nearest-even + NaN handling.
```cpp
simd_fma<span>(momentum_4, grad_4, betta1_minus1_4, momentum_4);
simd_sqrt<span>(grad_4, variance_4);
simd_fma<span>(grad_4, grad_4, bias2_sqrt, eps_4);
simd_div<span>(grad_4, momentum_4, grad_4);
```
### 4. multi-tensor-apply (`csrc/adam/multi_tensor_apply.cuh`)
A list of tensor addresses is put into the kernel arguments for a single launch. Maximum tensors per depth {110,64,48,36,30}, block 320.

## Verification and measurement
Distributed unit tests in tests/unit. No public benchmark numbers.

## Anti-patterns
`overlap_comm=False` default: if not enabled, communication is serialized after backward.

## Use in training
When writing CPU-side optimizers and preprocessing, imitate the simd.h macros + span unroll + OpenMP tile structure as is. On ARM boards use the NEON/SVE path.

## Sources
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/simd.h
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/cpu_adam_impl.cpp
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/multi_tensor_apply.cuh
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/partitioned_param_coordinator.py
- https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py
