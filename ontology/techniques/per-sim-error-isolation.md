# An error in one batched sim keeps only that sim at its previous state with a status flag; others continue (error trap) (`per-sim-error-isolation`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`, `tail-latency`
- Repositories: 1

Also known as: On error in one sim of a batch, only that sim keeps its previous state with a status flag; others continue (error trap)

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [src/batch/batch.cc · trap errors (tls_jmp)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc), [doc/programming/simulation.rst · mjb_status / mjb_error](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- Use in training: Do not halt the whole batch for one diverged env; flag it and reset.

