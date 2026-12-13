# pytorch/torchtitan — PyTorch-native large-scale training

## Overview
Meta's reference trainer combining FSDP2, TP/SP, AsyncTP, PP, CP, torch.compile and Float8. The most valuable thing is the table of TPS and memory increments when techniques are turned on one at a time.

## Speed claims (docs/benchmarks)
| Setting | TPS/GPU | Memory |
|---|---|---|
| 8B, 8xH100, FSDP | 5,762 | 82.4 |
| + torch.compile | 6,667 | 77.0 |
| + Float8 | 8,532 | 76.8 |
| 70B 256GPU 2D | 829 | 71.9 |
| + AsyncTP | 876 | 67.6 |
| 405B 512GPU 1F1B | 100 | 82.5 |
| Interleaved 1F1B | 128 | 72.7 |
AsyncTP alone: bf16 1.09~1.10x, float8 tensorwise 1.10~1.16x. MFU 33~39% without FP8.

## Techniques
1. **FSDP2** (`distributed/fsdp.py`): per-block `fully_shard`, MixedPrecisionPolicy, and the last block is not resharded after the forward pass since it will be prefetched again soon.
2. **Per-block compile** (`distributed/local_compile.py`): compile only the repeated block and reuse it.
3. **Float8 Linear** (torchao): +28% on top of compile.
4. **AsyncTP**: a compiler pass that overlaps TP communication with GEMM chunks.
5. **PP schedule**: interleaved 1F1B gives +28% TPS and −10 GiB memory.
6. **Declarative remat policy** (`distributed/activation_remat.py`): save/recompute/CPU-offload/quantized-save per region, with per-block overrides.
7. **Manual GC** (`tools/garbage_collector.py`): turn off automatic GC and collect at the same step on all ranks → removes stragglers.
8. **CP**: 8B up to seq 262K.

## Verification and measurement
TPS is read at the 90th iteration, and the commit hashes of dependent repositories are recorded in the benchmark document. Batch-invariant mode (`batch_invariant.py`).

## Anti-patterns
When FP8 and BF16 are mixed, the definition of MFU is ambiguous: the document itself points out to use TPS.

## Use in training
The approach itself of turning things on step by step and leaving TPS and memory in a table is exemplary. Manual GC and per-block compile can be applied to RL trainers right away.

## Sources
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/llama3_h100_202412_torchtitan.md
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/asyncTP_llama3_h100_2025-06_torchtitan.md
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/fsdp.py
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/activation_remat.py
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/local_compile.py
- https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/tools/garbage_collector.py
