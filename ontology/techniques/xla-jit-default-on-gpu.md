# Auto-enable XLA jit_compile on the TF backend with a GPU; JAX uses jax.jit for the training step (`xla-jit-default-on-gpu`)

- Category: `jit-compilation`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: TF backend auto-enables XLA jit_compile when a GPU is present; JAX jits the training step

## Cases

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/config.py · xla_jit = bkd.is_gpu_available()](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/config.py), [deepxde/model.py · @tf.function(jit_compile=config.xla_jit) / @jax.jit](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/model.py)
- Use in training: Small MLP training steps are dominated by kernel launch overhead, so default to whole-step jit.
- Pitfalls: xla_jit disabled when using Horovod (config.py condition)

