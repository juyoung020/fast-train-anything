# horovod/horovod analysis

Commit 369fe98d228e40c374e21a65fb2028e2a78bd0dc · relevance partial · archived

## Overview
A classic of data-parallel training. A background thread negotiates, every cycle_time, the tensors the ranks are ready with → fusion → NCCL/MPI all-reduce. PyTorch DDP's gradient buckets follow the same principle.

## Techniques
- **Fusion buffer (bucketed-grad-reduce-overlap)**: `controller.cc::FuseResponses`: tensors of the same type, device, dtype, scale and reduction are merged up to `TensorFusionThresholdBytes`. 16B padding on batched memcpy.
- **Response cache (response-cache-bitvector)**: repeated tensors only exchange cache bits and agree by AND. Barriers must not be cached.
- **Bayesian autotuning (bayesian-autotune-comm-params)**: `parameter_manager.cc`: fusion 0~64MB, cycle 1~100ms, score = bytes/second, median of samples, warm-up discarded. Hierarchical all-reduce and cache use are also tuned as categorical variables.
- **Hierarchical all-reduce (hierarchical-allreduce)**.

## Use in training
For RL networks with many small parameters, all-reduce on one flat buffer. The bucket size is chosen automatically from early throughput measurement.

## Sources
- https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/controller.cc
- https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/parameter_manager.cc
- https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/response_cache.h
