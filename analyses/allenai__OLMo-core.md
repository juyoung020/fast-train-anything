# allenai/OLMo-core — removing non-training costs (logging, checkpoints, synchronization)

## Overview
OLMo 2/3 trainer. The core is a design that reduces post-processing and synchronization costs of the training loop rather than kernels.

## Techniques
1. **Asynchronous bookkeeping** (`train/trainer.py`): metrics accumulate as device tensors and are moved to the CPU every `metrics_collect_interval` (5) steps, then reduced in a gloo process group + thread pool. Docstring: "logging metrics always requires a host-device sync".
2. **Asynchronous checkpoint** (`train/callbacks/checkpointer.py`): separate group, Future, waiting only right before the next save. The last one is synchronous.
3. **Synchronization-free step skipping** (`optim/skip_step_optimizer.py`): a 128-step rolling mean + 6σ decision is multiplied into the update as a 0/1 tensor, with no `if`.
4. **Manual GC callback**, **pretokenized numpy + packing source**, **GCP topology rank rearrangement**.

## Anti-patterns
Logging with `.item()` every step.

## Use in training
Move logging, evaluation and checkpointing of RL loops into separate threads or process groups, and do conditional updates with tensor masks.

## Sources
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/trainer.py
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/callbacks/checkpointer.py
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/optim/skip_step_optimizer.py
- https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/launch/reorder_ranks_in_gcp.py
