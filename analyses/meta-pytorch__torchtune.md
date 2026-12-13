# meta-pytorch/torchtune — PyTorch-native post-training (development ended)

## Overview
Development ended in 2025, but the memory-optimization implementations and documentation are textbook quality. docs/source/tutorials/memory_optimizations.rst is the table of techniques, and torchtune/training/_activation_offloading.py is the canonical implementation of stream-overlapped offloading.

## Techniques
- **Activation offloading (OffloadActivations)**: saved_tensors_hooks. Forward: s1 (the communication stream) waits for s0, then copies non_blocking to pinned CPU and records an event, keeping the most recent max_fwd_stash_size (5) on the GPU to secure overlap. Backward: start .to(gpu, non_blocking) on s1 → s0.wait_stream(s1), when the autograd node changes the previous node's tensors are released, if a view is alive the release is deferred with record_stream, and cleanup at the end with queue_callback. min_offload_size 1KB.
- **Chunked output-projection CE**: the LM head is applied inside the chunk, and only compute_cross_entropy is compiled (compiling through the chunk raises memory).
- **Per-layer compilation**: reusing the same block shortens compile time.
- **OptimizerInBackward**: step immediately when the gradient is ready (accumulation impossible).
- **CPUOffloadOptimizer / low-precision optimizers**: the CPU step is the bottleneck → amortize with bf16 and a large batch. PagedAdamW8bit (large savings) versus torchao AdamW8bit (fast).

## Anti-patterns
QLoRA is slower than LoRA (use LoRA if there is memory headroom). Compile the chunk + CE as a whole.

## Sources
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/docs/source/tutorials/memory_optimizations.rst
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_activation_offloading.py
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/modules/loss/cross_entropy_loss.py
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_compile.py
