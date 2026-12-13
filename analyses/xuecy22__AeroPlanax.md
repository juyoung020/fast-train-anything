# xuecy22/AeroPlanax

- Commit `40fe2dd8`, Python/JAX, no license, 16 stars. Multi-agent RL of hifi F-16 and missiles + MAPPO.
- relevance: core: the structure of a GPU-resident training loop. However, with no verification there are physics bugs.

## Speed claims
None (only the qualitative "thousands of parallel roll-outs on a single GPU").

## Techniques
| id | Location | Key point |
|---|---|---|
| `vmap-batching` | `envs/aeroplanax.py::step_sim_fn`, `train_heading.py` | vmap over aircraft + vmap over environments |
| `substeps-in-kernel` | `envs/aeroplanax.py` | `lax.scan(step_sim_fn, length=agent_interaction_steps)` |
| `gpu-resident-rollout` | `train_heading.py` | `jax.jit(make_train(config))` the whole training |
| `async-metrics-bookkeeping` | `train_heading.py` | TensorBoard through `io_callback` |
| `table-interp-search` | `fighterplane/aero_data.py` | searchsorted trilinear |

```python
def callback(metric):
    for k, v in metric["loss"].items():
        writer.add_scalar('loss/{}'.format(k), v, env_steps)
jax.experimental.io_callback(callback, None, metric)
```
- Pitfalls: io_callback is ordered, so with heavy logging the device waits (estimated). searchsorted is repeated for every table.

## Verification
- None.

## Anti-patterns
- `delta_Cx_lef = _Cx_lef((alpha, beta)) - _Cx((alpha, beta, 0))`: the table axes are (DH, beta, alpha). Without a ground-truth comparison, fast code runs the wrong physics.
- F-16 model source duplicated (dynamics/F16_jax, envs/core/simulators).

## Sources
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/aeroplanax.py
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/aero_data.py
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/dynamics.py
