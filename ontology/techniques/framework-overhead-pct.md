# At the same env count, measure pure physics-step SPS (decimation-normalized) and env.step SPS, each wrapped in sync; overhead% = 100(1 (`framework-overhead-pct`)

- Category: `diagnose`
- Bottleneck: `measurement-error`, `postprocessing-cost`, `python-overhead`
- Repositories: 1

Also known as: With the same env count, time pure physics step SPS (decimation-normalized) and env.step SPS each wrapped in sync; overhead% = 100(1 - env/physics)

## Cases

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [mujoco_playground/_src/benchmark.py · testspeed](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py)
- Use in training: Quantify what % of cost lies outside physics (obs, reward, wrappers) in training envs to prioritize optimization
- Pitfalls: reset plus 10-step rewarmup between physics and env measurement; measuring from the same state distribution keeps it fair

```
for _ in range(num_steps): sim.step(decimation)       # physics only
wp.synchronize(); t_physics = time.perf_counter() - t0
for _ in range(num_steps): env.step(action)           # incl. obs, reward, reset
overhead_pct = 100.0 * (1.0 - env_sps / physics_sps)
```

