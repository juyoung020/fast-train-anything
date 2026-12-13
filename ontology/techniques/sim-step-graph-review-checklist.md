# Sim step loop review checklist: whole-frame graph including collision, warm up before capture (`sim-step-graph-review-checklist`)

- Category: `gpu-residency`
- Bottleneck: `gpu-idle`, `host-sync`, `launch-overhead`, `postprocessing-cost`
- Repositories: 1

Also known as: Sim step-loop review checklist - whole frame including collisions as a graph, warmup before capture, state swap on odd substeps, array replacement after capture, host reads inside the frame, unchecked default capacity/overflow, rendering/logging inside the substep loop

## Cases

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- Evidence: [skills/newton-performance/SKILL.md · ## 5. Review checks](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/newton-performance/SKILL.md)
- Use in training: Checking these 6 items before wrapping a GPU sim+RL loop in a CUDA graph prevents GPU idle, hidden synchronization and wrong replays.
- Pitfalls: A plain swap on odd substeps makes the captured graph point to the wrong buffer - use State.assign
- Pitfalls: If arrays are newly allocated after capture, the graph keeps using the old pointers

```
- the whole frame, including collision, is captured in one graph and warmed up
  before capture;
- an odd substep count with a plain state swap inside a captured frame;
- arrays replaced instead of written in place after capture, or Python values
  expected to change between replays;
- host reads (`.numpy()`, contact counts, printing) inside the frame;
- capacities sized from defaults rather than measured peaks, and overflow never
  checked;
- rendering or logging inside the substep loop, or included in simulation
  timings.
```

