# In persistent batch, reuse mjSTAGE_VEL computed for observations as the first half of the next step (continue via mj_step2), only when results match a full step (`step-continuation-skip-stage`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`
- Repositories: 1

Also known as: In persistent batch, reuse the mjSTAGE_VEL computation for observations as the first half of the next step (continue via mj_step2), only when results equal a full step

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [doc/programming/simulation.rst · Continuation](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst), [src/batch/batch.cc · mj_step1 without the control callback, so that mj_step2 can continue from it](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc)
- Use in training: Share forward kinematics/sensor computation for RL observations with the next step to remove duplication.
- Pitfalls: cannot continue if inputs other than ctrl, qfrc_applied, xfrc_applied change

```
Observing the new state with mjSTAGE_VEL is therefore the same
work as the first half of the next step. In a persistent batch ... the next step skips them and continues with mj_step2
```

