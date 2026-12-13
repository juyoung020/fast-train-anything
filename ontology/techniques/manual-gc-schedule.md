# Disable Python auto GC (gc.disable), gc.collect(1) on all ranks at the same step every N steps, gc.freeze for permanent objects (`manual-gc-schedule`)

- Category: `thread-sync-reduction`
- Bottleneck: `gpu-idle`, `python-overhead`, `straggler`, `tail-latency`
- Repositories: 4

Also known as: GarbageCollector callback - disable automatic GC and collect at fixed steps / Turn off Python automatic GC (gc.disable) and have all ranks run gc.collect(1) at the same point every N steps, with gc.freeze for permanent objects / gc.disable during CUDA-graph training, gc.collect only between epochs / manual_gc_interval - all GPU processes run GC on the same step to align host stall points

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · Lowering Host Overhead and Jitters / TrainingConfig.manual_gc_interval](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: Removes GC jitter in synchronous multi-GPU training.

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- Evidence: [src/olmo_core/train/callbacks/garbage_collector.py · GarbageCollectorCallback](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/callbacks/garbage_collector.py)
- Use in training: Removes multi-rank stragglers caused by GC pauses.

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/training/base.py · DiffusionTrainer.fit (use_manual_gc)](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- Use in training: To remove the tail latency from Python GC intruding irregularly into the graph replay loop, run GC only at iteration boundaries.
- Pitfalls: Restoring gc.enable in finally is mandatory

```
use_manual_gc = self.config.cuda_graph.enabled
if use_manual_gc:
    gc.disable()
...
# Run GC in the gap between epochs (no CUDA graph in flight)
if use_manual_gc:
    gc.collect()
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [torchtitan/tools/garbage_collector.py · GarbageCollector (gc_freq, collect, freeze)](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/tools/garbage_collector.py)
- Use in training: Prevents GC pauses at different times per rank from slowing the whole in multi-GPU synchronous training.

```
# used to avoid stragglers in garbage collection
gc.disable()
self.collect("Initial GC collection")
```

