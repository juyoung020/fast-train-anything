# nasa/GlennOPT analysis

## Overview
NASA Glenn's Python evolutionary optimization tool. The evaluation function is an external command (`python evaluation.py`), and a folder is made per individual and run as a subprocess. DE (sode), NSGA-III, NSGA-III + surrogate neural network (nsga3_ml), nsopt. relevance: partial (black-box optimization based on expensive evaluations).

## Speed claims
| Claim | Source |
|---|---|
| None | - |

## Techniques
### Surrogate inner generations (surrogate-inner-generations)
- `nsga3_ml.py` `optimize_from_population`: train an MLP (default 64×4, AdamW, MSE, epochs=100) on all individuals → evolve `ml_evals` (default 5) generations with the surrogate only → 1 real evaluation → record the surrogate vs real MSE.
- Use in training: an inner loop with a surrogate for search based on expensive evaluations (simulation, RL runs).

### Failed-evaluation penalty (failed-eval-penalty-value)
- Objective value = failure if `value_if_failed`. Evolutionary operators cull it naturally.

### Process pool + timeout (subprocess-eval-pool-timeout)
- `evaluate_population`: poll when the number of concurrent runs is full, SIGTERM when `execution_timeout` (minutes) is exceeded, logs and folders preserved. `machinefile.txt` is cut into `cores_per_execution` pieces and a machine file is written per run.
- Pitfall: `time.sleep(0.1)` per process → the wait is proportional to the number of concurrent runs. PIPE is not consumed.

### Restart (restart-from-population-folder)
- `restart_file.csv`, `history.csv`, resume from the generation folder.

## Verification
- Only analytic-function examples and notebooks.

## Anti-patterns
- The position of the polling sleep, retraining the surrogate from scratch every generation.

## Sources
- https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/optimizers/nsga3_ml.py
- https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py
- https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/helpers/parallel_settings.py
