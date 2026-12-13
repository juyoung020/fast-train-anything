# google/orbax analysis

Commit 08d5f342b44e6d1f874a81ad51d34ee349633da4 · relevance partial

## Techniques (reducing post-processing)
- **Asynchronous checkpoint (async-checkpoint-writer)**: a background thread waits for the commit future, with atomic commit.
- **Replica-parallel save (replica-parallel-save)**: slice along the first axis divisible by the replica count so each replica saves 1/R. Small pieces fall back.
- **Multi-tier emergency checkpoint (multi-tier-emergency-checkpoint)**: local high-frequency + persistent low-frequency (experimental).

## Sources
- https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/serialization/replica_slices.py
- https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/v0/_src/checkpointers/async_checkpointer.py
- https://github.com/google/orbax/blob/08d5f342b44e6d1f874a81ad51d34ee349633da4/checkpoint/orbax/checkpoint/experimental/emergency/checkpoint_manager.py
