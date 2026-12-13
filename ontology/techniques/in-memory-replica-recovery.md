# Joining or recovering groups receive state directly from live peers via HTTP/ProcessGroup instead of disk checkpoints (separate recovery stream) (`in-memory-replica-recovery`)

- Category: `data-pipeline`
- Bottleneck: `gpu-idle`, `network-bandwidth`, `serialization`, `straggler`, `wallclock-eval-cost`
- Repositories: 3

Also known as: A newly joining/recovering group receives state directly from a live peer over HTTP/ProcessGroup instead of a disk checkpoint (separate recovery stream) / Nodes in a backup group replicate each other's shared memory checkpoints; replacement nodes gather from neighbor memory / Recover directly from the in-memory state of another data-parallel replica instead of a disk checkpoint

## Cases

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- Evidence: [dlrover/trainer/torch/flash_checkpoint/replica.py · CkptReplicaManger.backup / gather](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/replica.py)
- Use in training: Resume without remote storage even if a whole node is replaced.
- Pitfalls: Backup groups must be formed by rendezvous order position, not NODE_RANK (they differ after topology reordering — code comment)

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- Evidence: [torchft/checkpointing/pg_transport.py · PGTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/pg_transport.py), [torchft/checkpointing/http_transport.py · HTTPTransport](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/checkpointing/http_transport.py), [torchft/manager.py · _recovery_stream / allow_heal](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/manager.py)
- Use in training: In spot/preemptible-instance training, make rejoin time shorter than checkpoint load time.
- Pitfalls: Recompute the participating count so the gradients of a healing step are not included in the average

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2312.11805 · redundant in-memory copies of the model state](https://arxiv.org/abs/2312.11805)
- Effect: claim: goodput 85% → 97% (largest job); source: https://arxiv.org/abs/2312.11805; conditions: Gemini Ultra, many TPUv4 data centers
- Use in training: Shorten recovery time

