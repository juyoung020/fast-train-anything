# Differential evolution (population 40 over a config space derived from one kernel (block, loop order, L2 group, unroll, warp specialization, stages, multi-buffering, indexing, PID mapping) (`differential-evolution-autotune`)

- Category: `autotuning`
- Bottleneck: `compute-bound`, `developer-time`, `memory-bandwidth`
- Repositories: 1

Also known as: Search the configuration space automatically derived from one kernel (blocks, loop order, L2 grouping, unroll, warp specialization, stages, multi-buffer, indexing, PID mapping) with differential evolution (population 40, 20 generations, crossover rate 0.8)

## Cases

### [pytorch/helion](../../analyses/pytorch__helion.md)

- Evidence: [helion/autotuner/differential_evolution.py · DifferentialEvolutionSearch](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/differential_evolution.py), [helion/autotuner/config_spec.py · ConfigSpec](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/config_spec.py)
- Use in training: Write a training loop's hot kernel in Helion and pin and reuse the once-tuned configuration
- Pitfalls: First-run autotuning takes several minutes - pin the resulting config with config= for deployment

```
[0s] Starting DifferentialEvolutionSearch with population=40, generations=20, crossover_rate=0.8
```

