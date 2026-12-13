# sandialabs/pancax

- Commit `177ad09e`, Python/JAX+equinox, MIT. A PINN and deep energy method tool. relevance: partial.

## Speed claims table
| Claim | Source |
|---|---|
| None | — |

## Techniques
- `ensemble-vmap-training`: computes the loss and gradients of N ensemble members with a single `eqx.filter_vmap(eqx.filter_value_and_grad(...), in_axes=(if_array(0), if_array(0), None))` (optimizers.py `_ensemble_step`).
- `jit-whole-step`: `eqx.filter_jit(self._single_step)`.
- `vmap-batching`: handles element × quadrature point with a double vmap (physics_kernels/base.py).
- `substeps-in-kernel`: runs path-dependent load steps with lax.scan or fori_loop (base_loss_function.py `path_dependent_loop`).
- `throttled-host-logging`: logs at log_every=1000, and checkpoints and Exodus output are written only every 10000 steps (trainer.py, history_writer.py).

## Verification and measurement
- Only pytest unit tests. No benchmarks.

## Anti-patterns
- The epoch loop is a Python for, so there is one dispatch per step.
- Estimated: even with a fixed grid, shape-function gradients are recomputed on every loss call.

## Sources
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/optimizers.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/trainer.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/history_writer.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/physics_kernels/base.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/loss_functions/base_loss_function.py
