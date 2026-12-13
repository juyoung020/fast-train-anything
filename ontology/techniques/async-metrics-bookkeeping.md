# Accumulate metrics as GPU tensors, collect every metrics_collect_interval (`async-metrics-bookkeeping`)

- Category: `postprocessing-reduction`
- Bottleneck: `gpu-idle`, `host-sync`, `postprocessing-cost`
- Repositories: 2

Also known as: Accumulate metrics as GPU tensors, move to CPU in bulk every metrics_collect_interval (default 5), async all-reduce and logging in a separate CPU process group + thread pool / Record in-jit training metrics to host TensorBoard through io_callback

## Cases

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- Evidence: [src/olmo_core/train/trainer.py · Trainer.metrics_collect_interval / async_bookkeeping / _bookkeeping_pg / _single_thread_pool / run_bookkeeping_op](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/trainer.py)
- Use in training: Remove per-step .item() logging from RL/training loops and process N-step batches asynchronously to eliminate GPU idle.
- Pitfalls: Requires a CPU-capable backend (gloo); otherwise synchronous path.
- Pitfalls: bookkeeping_soft_timeout (30 s) warns about slow tasks.

```
metrics_collect_interval: int = 5
# Increasing this can improve throughput since logging metrics always requires a host-device sync.
...
log.info("Creating new process group for async bookkeeping")
```

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- Evidence: [train_heading.py · callback(metric) / jax.experimental.io_callback(callback, None, metric)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py)
- Use in training: Export only a small array once per update for metrics and finish aggregation on the device before passing.
- Pitfalls: io_callback is ordered so the device may wait for the host callback to finish - heavy logging creates GPU idle (inferred)
- Pitfalls: Boolean-mask means are computed with numpy inside the callback (host cost)

```
def callback(metric):
    for k, v in metric["loss"].items():
        writer.add_scalar('loss/{}'.format(k), v, env_steps)
jax.experimental.io_callback(callback, None, metric)
```

