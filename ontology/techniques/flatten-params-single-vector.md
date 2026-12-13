# flatten: concatenate all parameters into one vector so transforms run on a single large array (fewer small-tensor kernel calls) (`flatten-params-single-vector`)

- Category: `memory-layout`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: flatten concatenates all parameters into one vector so inner transforms run on a single large array (fewer kernel calls for many small tensors)

## Cases

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/transforms/_layouts.py · flatten](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_layouts.py)
- Use in training: Adam update for small MLP policy nets as a single kernel.
- Pitfalls: concatenate/reshape copies every step; more memory round trips if XLA cannot fuse
- Pitfalls: unusable for optimizers needing matrix structure (Muon, Shampoo)

