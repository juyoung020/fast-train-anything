# facebookresearch/lingua

- URL: https://github.com/facebookresearch/lingua
- commit: `437d680e521873bb5971067148a69587790da853`
- relevance: core

## Overview

Meta's minimal LLM training code for research. FSDP2 + compile + Float8 + per-operation selective recomputation, multi-process data prefetching, how to wrap custom CUDA scans in a torch.compile-friendly way, and automatic MFU/HFU profiling.

## Techniques

### selective-activation-recompute — per-operation SAC policy: save only mm, _scaled_mm, flash attention and reduce_scatter outputs (MUST_SAVE) and recompute the rest

- Category `memory-saving`, Bottleneck activation-memory
- Evidence: [lingua/distributed.py · default_no_recompute_ops / get_default_policy](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)

```
return (CheckpointPolicy.MUST_SAVE if func in no_recompute_ops
        else CheckpointPolicy.PREFER_RECOMPUTE)
```
- Use in training: keep only the expensive GEMM, attention and communication results and recompute elementwise operations to reduce memory.

### custom-op-fake-for-compile — wrap an external CUDA kernel with torch.library.custom_op + register_fake and use it with no torch.compile graph breaks

- Category `jit-compilation`, Bottleneck python-overhead, recompilation
- Evidence: [apps/fastRNN/component/compilable_scan.py · scan_fwd / _scan_fwd_fake](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/apps/fastRNN/component/compilable_scan.py)

```
@torch.library.custom_op("scan::scan_fwd", mutates_args=(), device_types="cuda")
@scan_fwd.register_fake
```
- Pitfalls: if the output shape or dtype of the fake function differs from the real one, the compiled result is wrong
- Use in training: when putting a hand-written kernel (scan, collision, etc.) into a compiled training step.

### zero-redundancy-optimizer — fully_shard per layer, with reshard_after_forward=False only on the last layer

- Category `parallelism-data`, Bottleneck memory-capacity, communication
- Evidence: [lingua/distributed.py · default_fsdp_grouping_plan](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/distributed.py)
- Use in training: the last layer is reused right away at the first step of backward, so it is not gathered again.

### async-prefetch-overlap — read → source sampling → tokenization → fixed-length packing → batch prefetching in a separate process (Queue), with resumable state saving

- Category `data-pipeline`, Bottleneck dataloader-stall, preprocessing-cost
- Evidence: [lingua/data.py · pack_tokens / prefetch_data_loader (multiprocessing Process, Queue)](https://github.com/facebookresearch/lingua/blob/437d680e521873bb5971067148a69587790da853/lingua/data.py)
- Use in training: take tokenization out of the training process so the GPU does not wait for data.

## Measurement method

- lingua/profiling.py computes MFU and HFU automatically with the xformers profiler

## Notes

- No updates since 2025-07 (a research snapshot).
