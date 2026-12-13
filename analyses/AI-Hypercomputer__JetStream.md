# AI-Hypercomputer/JetStream
## Overview
XLA (TPU) LLM inference engine. The server is a set of "threads connected only by queues", which keeps it simple while never leaving the device idle.
## Techniques
- **prefill/generate separation**: the prefill thread builds KV and hands it to a transfer queue (capacity 4, or 1 when interleaved); the generate thread pairs with the free-slot queue, inserts, and then unconditionally runs a step. (https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- **Reducing GIL contention**: block on get when there is no work. Polling fragments the GIL and loses throughput (original comment).
- **Asynchronous token retrieval**: after `sampled_tokens.copy_to_host_async()`, the detokenization thread processes one step behind; a finished slot may generate one extra step, which is tolerated.
- **Bidirectional collective matmul**: overlaps AG with matmul over a ppermute ring, and rearranges rhs for non-contiguous chunks. (https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/experimental/jax/inference/kernel/linear/tpu/collective_matmul.py)
## Use in training
- A good model for RL/RLHF rollout servers and asynchronous logging thread design.
## Anti-patterns
- CM based on collective-permute is inefficient on GPU (file comment).
