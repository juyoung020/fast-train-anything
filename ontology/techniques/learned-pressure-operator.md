# Replace the pressure Poisson solve with a neural operator (solver swappable at runtime) (`learned-pressure-operator`)

- Category: `model-reduction`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [neural_operators/training_utils.py · train_pressure_operator](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/neural_operators/training_utils.py), [solver/pure_functions/step.py · step_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py)
- Use in training: Replace the most expensive linear solve inside the env with a learned approximation, periodically validated against the exact solver.
- Pitfalls: Training data generated with the same solver (generate_training_data); errors on out-of-distribution geometries

