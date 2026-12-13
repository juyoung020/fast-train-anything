# torch.compile only one integration step (dynamic=False); keep the horizon loop in Python so curricula do not recompile (`compile-step-not-loop`)

- Category: `jit-compilation`
- Bottleneck: `launch-overhead`, `python-overhead`, `recompilation`
- Repositories: 1

Also known as: torch.compile(dynamic=False) only one integration step; keep the horizon loop in Python so curricula cause no recompiles

## Cases

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [wingjepa/models/physics.py · PhysicsHead.compile_step](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/wingjepa/models/physics.py)
- Use in training: In curriculum training that grows horizon/rollout length, compiling only the differentiable sim step keeps shapes fixed and fuses hundreds of small ops without recompiles.
- Pitfalls: The first step includes compile time, so it is reported separately (bench_compile)
- Pitfalls: torch.compile may fail on GPU, so the bench tolerates failure and keeps plain GPU speed

```
def compile_step(self):
    """Compile one integration step (RK4 stages, prior, Newton-Euler) into fused kernels with
    torch.compile. The step is otherwise a few hundred tiny tensor operations, whose fixed cost
    dominates the training time. Only the step is compiled, not the loop over the horizon, so the
    curriculum (horizon growing during training) does not trigger recompilations."""
    self._step = torch.compile(self.step, dynamic=False)
```

