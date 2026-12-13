# Save algorithm state (alg_data CSV, legacy pkl) and force data each generation, resume from warm_start_generation (`phase-restart-checkpointing`)

- Category: `warm-start-continuation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 2

Also known as: Save algorithm state (alg_data CSV, old-version pkl) and force data every generation and resume from warm_start_generation / Split a case into phases with restart possible at each phase end, safe stop at phase boundaries via a stop file, and a check of re-runnable phases

## Cases

### [mlau154/pymead](../../analyses/mlau154__pymead.md)

- Evidence: [pymead/optimization/shape_optimization.py · write_alg_data / read_alg_data / shape_optimization (warm_start_active, warm_start_generation)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/shape_optimization.py)
- Use in training: Save the generation state of evolutionary/search training periodically and resume from the same generation after an interruption

### [nasa/cape](../../analyses/nasa__cape.md)

- Evidence: [cape/cfdx/casecntl.py · CaseRunner.run / get_phase_next (STOP_PHASE_FILE = "CAPE-STOP-PHASE")](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/casecntl.py)
- Use in training: Split long training into phases and handle checkpoints and stop signals at phase boundaries (handling queue time limits)

```
STOP_PHASE_FILE = "CAPE-STOP-PHASE"
j = self.get_phase_next()
```

