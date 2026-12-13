# hanruihua/ir-sim

## Overview
A 2D robot navigation simulation. The design document that converted sensors and collisions from Python loops to batches is very careful (bit-identical results maintained).

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| None | - | - |

## Techniques
1. **Batched raycast, the first requester casts for all**: `lib/algorithm/ray_cast2d_batch.py`.
2. **Circumscribed circle + 3-edge test**: same file, with a theorem proof included.
3. **Ambiguous verdict → exact path**: keeps bit-identical results (FMA and BLAS excluded).
4. **STRtree single-query collision**: `env/env_base.py::_colliding_objects`.
5. **numba optional kernel**: `cast_kernel` `njit(cache=True, nogil=True)`.
6. **headless mode**: no-op for the render path.

## Verification and measurement
- Bit-identical comparison with the single path.

## Anti-patterns
- Not applicable.

## Sources
- https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py
- https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/env/env_base.py
