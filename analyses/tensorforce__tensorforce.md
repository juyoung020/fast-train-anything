# tensorforce/tensorforce

## Overview
A TF2-based RL library (maintenance ended). Graph compilation and the parallel environment execution approach are the reference points.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **Fixed-signature tf.function**: `core/module.py::tf_function`, autograph=False.
2. **Batched agent calls**: `execution/runner.py` `batch_agent_calls`.
3. **Non-blocking polling**: `receive_execute()` skipped if None, 1 ms sleep.
4. **Vectorizing the environment itself**: `is_vectorizable`.
5. **In-graph replay**: `core/memories/replay.py`.

## Verification and measurement
- Unit tests.

## Anti-patterns
- Sleep polling, maintenance ended.

## Sources
- https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py
- https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/module.py
