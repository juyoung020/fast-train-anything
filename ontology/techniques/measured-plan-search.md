# Planner evaluates candidate decompositions by actual run time (measure_execution_time) (`measured-plan-search`)

- Category: `autotuning`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Planner evaluates candidate decompositions by real run time (measure_execution_time); ESTIMATE mode uses an op-count heuristic; time limit (timelimit) and wisdom save/reuse

## Cases

### [FFTW/fftw3](../../analyses/FFTW__fftw3.md)

- Evidence: [kernel/planner.c · evaluate_plan](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/kernel/planner.c), [api/import-wisdom.c · wisdom import](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/api/import-wisdom.c)
- Use in training: At training start, actually time kernel candidates (block size, decomposition) and cache results per machine in a file
- Pitfalls: measured plans are slow to create → save wisdom to file and reuse on the next run
- Pitfalls: falls back to estimation without a cycle counter

```
if (ESTIMATEP(ego)) {
    pln->pcost = X(iestimate_cost)(ego, pln, p);
} else {
    double t = X(measure_execution_time)(ego, pln, p);
    if (t < 0) {  /* unavailable cycle counter */
        goto estimate;
```

