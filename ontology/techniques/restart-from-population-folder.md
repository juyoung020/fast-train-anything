# Record a folder and CSV per evaluation, resume from the best individual in the restart file (`restart-from-population-folder`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Record a folder and CSV per evaluation and resume from the best individuals in a restart file

## Cases

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- Evidence: [glennopt/base/optimizer.py · Optimizer.append_restart_file](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py), [glennopt/base/optimizer.py · Optimizer.read_population](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py)
- Use in training: Record long searches to disk per individual and generation to resume exactly after an interruption.
- Pitfalls: Changing the number of evaluation parameters makes the restart-file column count mismatch and raises an exception

