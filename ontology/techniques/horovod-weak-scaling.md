# Horovod data parallel with weak scaling (collocation points split per rank) (`horovod-weak-scaling`)

- Category: `multi-device`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Horovod data parallelism, weak scaling (collocation points split per rank)

## Cases

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/config.py · hvd.init(); parallel_scaling = 'weak'](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/config.py)
- Use in training: Weak scaling that grows collocation/sample count proportionally to GPU count.
- Pitfalls: Code comment says only single-node acceleration is supported

