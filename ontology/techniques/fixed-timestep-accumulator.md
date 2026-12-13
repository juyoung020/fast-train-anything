# Fixed-dt accumulator loop decoupled from render frames (`fixed-timestep-accumulator`)

- Category: `divergence`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: A fixed-dt accumulator loop separated from the render frame / FixedUpdate fixed-timestep accumulator

## Cases

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- Evidence: [crates/bevy_time/src/fixed.rs · Time<Fixed>](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_time/src/fixed.rs)
- Use in training: Deterministic physics steps independent of render frame rate ensure training reproducibility.

### [simmeon/aircraft-stability](../../analyses/simmeon__aircraft-stability.md)

- Evidence: [main.js · mainLoop](https://github.com/simmeon/aircraft-stability/blob/fcf1f56e2f4c9ed4c52811748483b2e15c51d6e1/main.js)
- Use in training: In visualization and real-time viewers, keep the physics step deterministic and separate from the frame rate.
- Pitfalls: Euler integration (dt=0.004) gives numerical damping/divergence error in low-damping modes

```
while (accumulatedTime >= dt) {
  x = SOLVER.eulerStep(x, de, A, B, dt);
  accumulatedTime -= dt;
}
requestAnimationFrame(mainLoop);
```

