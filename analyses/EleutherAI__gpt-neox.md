# EleutherAI/gpt-neox — Megatron+DeepSpeed trainer

## Overview
Pythia and NeoX-20B training code. Register-level tricks are in the fused softmax kernel; on the preprocessing side, C++ index building and mmap datasets. No public speed figures.

## Techniques
1. **Whole-row register softmax** (`megatron/fused_kernels/scaled_upper_triang_masked_softmax.h`): `log2_elements` template → `WARP_ITERATIONS = 2^n/32`; for 128 or fewer, 2 rows per warp; with 4 or more iterations, 4-element vector loads. Rows are held in `acc_t elements[WARP_BATCH][WARP_ITERATIONS]` and max/sum use warp_reduce (shfl_xor), with a single write back. Positions outside the causal range are not read and are set to -inf.
2. **C++ index generation** (`megatron/data/helpers.cpp`): build_sample_idx and blending indices via pybind.
3. **mmap dataset + page-cache warmup** (`indexed_dataset.py`).
4. DeepSpeed ZeRO + Megatron 3D parallelism.

## Use in training
For small fixed-length reduction ops, use a kernel with "row in registers, length as a template constant". Data indexing and blending computation use C++ + cache.

## Sources
- https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/fused_kernels/scaled_upper_triang_masked_softmax.h
- https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/helpers.cpp
- https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/indexed_dataset.py
