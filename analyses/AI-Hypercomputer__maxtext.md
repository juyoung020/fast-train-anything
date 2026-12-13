# AI-Hypercomputer/maxtext — JAX/XLA large-scale training

## Overview
Google's pure-JAX trainer. The `docs/guides/optimization/` and `docs/guides/data_input_pipeline/` documents and `.agents/skills/` (performance skills for agents) are worth more than the code. README numeric claims are not in the range that was read.

## Techniques
1. **Cross-layer FSDP prefetch** (`fsdp_prefetch.md`, `layers/fsdp_prefetch.py`): turns the scan loop into a custom_vjp so the next layer's weight all-gather overlaps with the current layer's compute; the backward pass uses the previous layer's gather plus a deferred reduce-scatter.
2. **batch-split** (`batch_split.md`): splits the batch in two for an 8-stage ping-pong, so one half computes while the other does EP communication. The jaxpr is automatically partitioned into A/S/P regions at the RoutedMoE boundary.
3. **Automatic remat policy search** (`maxtext-remat-estimator/SKILL.md`): per-tensor remat → offload → device move, plus a binary search over batch size, with a compile-memory probe each time.
4. **Print only previous-step metrics** (`buffer_and_write_train_metrics`): removes the host sync.
5. **Data bottleneck test**: synthetic-data step time vs standalone data-loader time. If it is already fast, further optimization is pointless.
6. **goodput/badput**: breaks down loss from initialization, data, checkpointing and interruption.

## Anti-patterns
Put `print(loss)` and `block_until_ready()` inside the loop.

## Use in training
RL loop: delay logging by one step, measure environment and data separately with synthetic inputs, and overlap communication/environment calls with a half-batch ping-pong.

## Sources
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/fsdp_prefetch.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/batch_split.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/monitoring_and_debugging/monitor_goodput.md
- https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/.agents/skills/maxtext-remat-estimator/SKILL.md
