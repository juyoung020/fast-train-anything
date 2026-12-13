# Mark model constant changes with a dirty level and recompute only as much as needed (`lazy-set-const-dirty-level`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`
- Repositories: 1

Also known as: Track model field writes and run only needed set_const stages (no-op if unchanged)

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator.set_const (SetConstLevel / flush_set_const)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- Use in training: When domain randomization changes physics constants, recompute derived quantities only for changed stages and only when changed.
- Pitfalls: Warp backend uses restore=False; forward() required after the call

```
Flushes the `SetConstLevel` tracked by `model` ... and runs the matching `mj_setConst` stages
for all worlds. ... This is a no-op if no tracked model field was written since the last call.
```

