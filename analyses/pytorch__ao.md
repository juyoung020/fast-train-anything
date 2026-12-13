# pytorch/ao (torchao)

## Overview
PyTorch's official quantization and low-precision training library. With tensor subclasses + torch.compile, it adds FP8/MX/INT4 training and inference, QAT, low-bit optimizers, CPU-offload optimizers and 2:4 sparsity without modifying model code.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Llama-3.1-70B FP8 pretraining 1.5x | README.md | |
| Row-wise FP8 1.34~1.43x | README.md | 2k H100 |
| MXFP8 1.28x | README.md | B200 cluster |
| INT4 inference 1.89x, memory reduced 58% | README.md | Llama-3-8B |
| 2:4 sparse inference 1.1x, training 1.3x | README.md | SAM, ViT |
| 8-bit Adam: 12.23 → 8.33 GB | torchao/optim/README.md | ViT-H, 4070Ti SUPER |
| CPU offload: 9.82 → 5.24 GB, 1.27 → 1.52 s/step | torchao/optim/README.md | ViT giant 1.1B |

## Techniques
### 1. FP8 training recipes (`float8/config.py`)
TENSORWISE (cuBLAS) / ROWWISE (CUTLASS) / ROWWISE_WITH_GW_HP (only the weight gradient in high precision). Scales are rounded to powers of 2, with an option to pad the inner dimension.

### 2. FSDP2 FP8 all-gather (`float8/fsdp_utils.py`)
Weights are cast to FP8 and then all-gathered → half the communication volume. The amax goes through one all-reduce using `_foreach_norm(inf)` + `stack` + clamp (DTensor). 1/x is promoted to float64 so compile and eager numerics match.

### 3. Low-bit optimizers (`optim/`)
The first and second moments use block scales + a dynamic code table (qmap) in 8-bit/4-bit/FP8. `single_param_adam` is `torch.compile(fullgraph=True, dynamic=False)`: unpack to FP32, `lerp`, and requantize, fused into one kernel.

### 4. BF16 stochastic rounding (`optim/quant_utils.py::_fp32_to_bf16_sr`)
Compare the lower 16 bits with a uniform random number to round up or down: pure BF16 training without FP32 master weights.

### 5. CPU-offload optimizer (`optim/cpu_offload.py`)
At each backward hook, gradients are copied to pinned memory `non_blocking` on a side stream + an event is recorded → backward computation and D2H overlap. The step updates on the CPU in event order, then H2D. 2x faster than DeepSpeed ZeRO-Offload (untuned).

### 6. QAT (`quantization/qat`)
Per-group weight and per-token activation fake quantization + straight-through.

### 7. Kernels
- 2:4 sparse FP8 CUTLASS sm9x GEMM + sparse compression conversion.
- MoE: per-group row scales of variable length in one Triton kernel on a 2D grid (row block x group), autotuned, compile tracing with `register_fake`.

## Use in training
- Large policy and value networks on consumer GPUs: 8/4-bit optimizer state + CPU offload (overlapping backward with D2H).
- Pure BF16 + stochastic rounding removes the FP32 master.
- For deployed low-bit policies, QAT in the final phase.
- For variable-length group statistics, one kernel launch with the group axis as the grid.

## Verification and measurement
`test/float8` (SQNR comparison), a roofline model (`benchmarks/float8/float8_roofline.py`), and a fixed-seed fine-tuning benchmark report memory, throughput and accuracy together.

## Anti-patterns
The same 4-bit algorithm on a non-compiled path (lpmm *) has half the throughput.

## Sources
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/config.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/fsdp_utils.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/adam.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/quant_utils.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/cpu_offload.py
- https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/prototype/moe_training/kernels/jagged_float8_scales.py
