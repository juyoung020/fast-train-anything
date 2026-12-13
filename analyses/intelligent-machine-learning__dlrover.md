# intelligent-machine-learning/dlrover — Ant Group elastic training and Flash Checkpoint

## Overview
Elastic, fault-tolerant distributed training on K8s/Ray. What bears directly on LLM training speed is Flash Checkpoint (shrinking checkpoint stall time and failure loss) and early straggler detection.

## Speed claims (docs/blogs/flash_checkpoint.md)
| Item | Value |
|---|---|
| Stall time | 10x lower than SSD, about 100x lower than NAS |
| 65B, thousands of GPUs | Checkpoint waste about 5x lower, persistence about 70x lower, goodput 90%→95% |
| Failure types | About 75% recover with only a process restart |

## Techniques
- **Shared-memory byte copy + asynchronous persistence**: at the first save, contiguous shared memory of the state size is secured, tensor bytes are copied without pickling, and the agent process moves them to storage.
- **Breakpoint persistence and memory reload**: even if the training process dies, shared memory survives → the agent saves urgently, and the restarted process loads from memory.
- **Inter-node replication** (`replica.py`): backup groups keep each other's in-memory checkpoints.
- **Straggler 2-round pairwise check** (`docs/design/straggler-detection.md`).

## Use in training
Short memory-save period, long disk period. Remove slow nodes with a pre-check before training starts.

## Sources
- https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/blogs/flash_checkpoint.md
- https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/dlrover/trainer/torch/flash_checkpoint/replica.py
- https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/design/straggler-detection.md
