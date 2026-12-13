# When evaluating nearby samples in parallel warm-start the rest from the center sample solution, reuse common computation via a skip mechanism (`warm-start-center-sample`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: When evaluating nearby samples in parallel, warm-start the rest from the center sample's solution and reuse shared compute via the skip mechanism

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [doc/programming/simulation.rst · Multi-threading (warm-start, skip)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- Use in training: Common warm starts in sampling MPC and finite differences to cut iteration counts.
- Pitfalls: when using differences between nearby samples (e.g. finite differences), keep warm-start differences out of results

