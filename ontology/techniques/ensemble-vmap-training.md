# Compute losses and gradients of an N-model ensemble at once with one filter_vmap (`ensemble-vmap-training`)

- Category: `parallelism-data`
- Bottleneck: `gpu-idle`, `launch-overhead`
- Repositories: 1

Also known as: Compute loss and gradients for N ensemble models at once with a single filter_vmap

## Cases

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- Evidence: [pancax/optimizers.py · AbstractOptimizer._ensemble_step (eqx.filter_vmap(eqx.filter_value_and_grad(...), in_axes=(eqx.if_array(0), eqx.if_array(0), None)))](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/optimizers.py)
- Use in training: Do not run several small networks (policy and value networks with different seeds) separately - bundle them with vmap to fill the GPU.
- Pitfalls: The ensemble axis is attached to both parameters and optimizer state, so memory is Nx

```
loss_and_grads = eqx.filter_vmap(
    eqx.filter_value_and_grad(
...
    in_axes=(eqx.if_array(0), eqx.if_array(0), None)
```

