# One agent step = N physics mj_step then one mj_forward (for sensors), N binomially sampled (default deterministic 10) (`frameskip-substeps`)

- Category: `training-loop`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 1

Also known as: One agent step = N physics mj_step calls then 1 mj_forward (for sensors), N sampled from a binomial distribution (default deterministic 10)

## Cases

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- Evidence: [safety_gymnasium/bases/underlying.py · Underlying.simulation_forward / SimulationConf (frameskip_binom_n=10, frameskip_binom_p=1.0)](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/underlying.py)
- Use in training: Decouple the policy rate from the physics rate and update sensors only once at the end of the substeps
- Pitfalls: If p<1 the step length is random (time randomization) - use p=1 for determinism
- Pitfalls: The substep loop is a Python for (including mocap.move)

```
for _ in range(self.random_generator.binomial(self.sim_conf.frameskip_binom_n, self.sim_conf.frameskip_binom_p)):
    mujoco.mj_step(self.model, self.data)
mujoco.mj_forward(self.model, self.data)  # Needed to get sensor readings correct!
```

