# mjb_expand expands only needed model fields to per-sim arrays (rest shared), mjb_setConst updates derived constants (`expand-field-domain-randomization`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `preprocessing-cost`
- Repositories: 1

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [doc/programming/simulation.rst · Per-simulation models](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- Use in training: Domain randomization keeps only the varying fields as per-env arrays.
- Pitfalls: changing expanded fields does not auto-update derived values

