# Write Monte Carlo I/O as a row log and resume from the interruption point by reading completed indices (`resumable-append-log`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Write Monte Carlo inputs/outputs to row-wise logs and read the completed indices to resume from the interruption point

## Cases

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- Evidence: [rocketpy/simulation/monte_carlo.py · _checkpoint_rows, _append_simulation_record, _refuse_logs_missing_a_simulation](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py)
- Use in training: Checkpoint long evaluation and data-generation jobs with an index log so only the remainder runs after an interruption.
- Pitfalls: Cases where a dead worker took an index but failed to record it are detected by log comparison

