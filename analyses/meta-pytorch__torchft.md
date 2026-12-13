# meta-pytorch/torchft

- URL: https://github.com/meta-pytorch/torchft
- commit: `a863f8b6b3d8347e71b9265e4ab07489136cda88`
- relevance: core

## Overview

Meta's step-level fault-tolerance library. A Rust lighthouse decides the replica-group quorum at every step, training continues without only the failed group, and a new group recovers by receiving a checkpoint from a live peer. Includes FT-DDP/HSDP, LocalSGD, (Streaming) DiLoCo, and FP8-quantized reduce-scatter.

## Techniques

### per-step-fault-tolerant-quorum — change the replica-group composition every step through a quorum (lighthouse heartbeat), and compute the quorum asynchronously, overlapped with the forward pass

- Category `multi-device`, Bottleneck straggler, gpu-idle, host-sync
- Evidence: [src/lighthouse.rs · Lighthouse quorum](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/src/lighthouse.rs)
- Evidence: [torchft/manager.py · Manager.start_quorum / _async_quorum (use_async_quorum=True, ThreadPoolExecutor max_workers=1)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)

```
use_async_quorum: whether to run the quorum asynchronously during the forward pass
self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_quorum")
```
- Pitfalls: fault tolerance only along the replication dimension (the replicate axis of DDP/HSDP); a failure inside a shard axis drops that whole group
- Pitfalls: optimizer.step is applied only if all should_commit votes succeed; a failed step is discarded
- Use in training: on hundreds of GPUs or more, when one node fails, drop only that group and continue to the next step instead of restarting everything (loading a checkpoint).

### in-memory-replica-recovery — a newly joining or recovering group receives state directly from a live peer over HTTP/ProcessGroup instead of a disk checkpoint (separate recovery stream)

- Category `data-pipeline`, Bottleneck gpu-idle, serialization
- Evidence: [torchft/checkpointing/pg_transport.py · PGTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/pg_transport.py)
- Evidence: [torchft/checkpointing/http_transport.py · HTTPTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/http_transport.py)
- Evidence: [torchft/manager.py · _recovery_stream / allow_heal](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)
- Pitfalls: the number of participants is recomputed so the gradients of a step being healed are not included in the average
- Use in training: in spot/preemptible-instance training, make rejoin time shorter than checkpoint load time.

### streaming-diloco-fragment-sync — split the model into fragments and do the outer synchronization at a different offset for each fragment; the synchronization runs on a separate stream and is applied sync_delay steps late, overlapping with compute

- Category `communication-overlap`, Bottleneck communication, network-bandwidth
- Evidence: [torchft/local_sgd.py · _StreamingDiLoCoFragment (fragment_sync_offset, fragment_sync_delay, fragment_update_alpha, should_quantize, _stream)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/local_sgd.py)

```
if fragment_sync_offset > sync_every:
    raise ValueError("Fragment must be synced once before `sync_every` steps")
self._stream = torch.cuda.Stream() ...  # Recorded on `_stream` to wait for allreduce to finish
```
- Pitfalls: stale pseudo-gradients are applied during sync_delay; mix them with fragment_update_alpha
- Use in training: on slow inter-node networks (between data centers), average per fragment every H steps instead of fully synchronous DDP.

### low-precision-communication — FP8 quantized reduce-scatter: quantize to FP8 (or int8) with row-wise scales → all-to-all → the receiver dequantizes to FP32 and sums → back to the original precision

- Category `communication-overlap`, Bottleneck communication, network-bandwidth
- Evidence: [torchft/collectives.py · reduce_scatter_quantized](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/collectives.py)
- Evidence: [torchft/quantization.py · _fused_kernel_quantize_into_fp8 / _fused_kernel_reduce_fp8 (Triton, BLOCK_SIZE_T=2048, FP8 max 448)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/quantization.py)

```
1. Quantize ... 2. Distribute chunks of quantized tensors to all ranks using all-to-all
3. Reduce chunks locally in higher precision after dequantization
```
- Pitfalls: below SM90, int8 (max 127) replaces FP8
- Pitfalls: only AVG and SUM are supported
- Use in training: cut the transfer volume of rare, large averages, such as the DiLoCo outer synchronization, to 1/4.

## Verification

- unit: torchft/local_sgd_integ_test.py: deliberately kills and revives replica groups and checks that DiLoCo/LocalSGD results are consistent

## Measurement method

- HTTP versus PG transfer bandwidth are measured separately with checkpointing/*_bench.py

## Anti-patterns

- Restarting the whole job on one failure: on large clusters failures occur several times a day (Llama 3: 419 in 54 days), so restart cost accumulates (README.md)

## Notes

- Fault tolerance is tested by killing random processes with examples/slurm/punisher.py.
