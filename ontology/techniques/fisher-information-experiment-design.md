# Maximize Fisher information log det (D-optimal)/trace (A-optimal) via differential evolution to design the next test maneuver (`fisher-information-experiment-design`)

- Category: `gradient-free`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Design the next test maneuver by maximizing Fisher information log det (D-optimal) / trace (A-optimal) with differential evolution

## Cases

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [src/aeroid/experiments.py · design_experiment / _criterion_value (np.linalg.slogdet(fim_scaled))](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/experiments.py)
- Use in training: When collecting real-hardware or costly sim data, choose maneuvers by information content to identify parameters with fewer tests.
- Pitfalls: Each candidate design needs a sensitivity rollout, so evaluation is expensive. seed ensures reproducibility

