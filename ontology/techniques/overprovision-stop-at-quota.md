# Generate more offspring (n_offsprings) than the population needs and take results in completion order via Pool.imap_unordered (`overprovision-stop-at-quota`)

- Category: `scheduling-batching`
- Bottleneck: `straggler`, `tail-latency`
- Repositories: 1

Also known as: Create more offspring (n_offsprings) than the needed population, receive results in completion order with Pool.imap_unordered, and as soon as converged individuals reach population_size terminate the pool and the remaining XFOIL/MSES child processes

## Cases

### [mlau154/pymead](../../analyses/mlau154__pymead.md)

- Evidence: [pymead/optimization/pop_chrom.py · Population.eval_pop_fitness (pool.imap_unordered, n_converged_chromosomes >= population_size -> _end_pool)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py), [pymead/utils/pymead_mp.py · pool_terminate_multi_tiered / kill_xfoil_mses_processes / kill_child_processes (psutil)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/utils/pymead_mp.py)
- Use in training: Launch plenty of evaluation jobs and cut the rest (slow tail, diverging sims) once the needed count is done, removing straggler waiting
- Pitfalls: Selection is in completion order, so selection bias toward quickly converging shapes is possible (inferred)
- Pitfalls: If offspring run short, only a population-shortfall warning is raised

```
for chromosome in pool.imap_unordered(self.eval_chromosome_fitness, self.population):
    ...
    if n_converged_chromosomes >= self.param_dict["population_size"]:
        _end_pool(pool)
        break
```

