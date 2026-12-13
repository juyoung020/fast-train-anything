# Bayesian optimization of fusion threshold (0-64MB) and cycle (1-100ms) scored by median throughput (bytes/s) (`bayesian-autotune-comm-params`)

- Category: `hyperparameter-optimization`
- Bottleneck: `communication`, `developer-time`
- Repositories: 1

## Cases

### [horovod/horovod](../../analyses/horovod__horovod.md)

- Evidence: [horovod/common/parameter_manager.cc · ParameterManager::Update / Tune](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/parameter_manager.cc), [horovod/common/optim/bayesian_optimization.cc · BayesianOptimization](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/optim/bayesian_optimization.cc)
- Use in training: Auto-pick communication settings like bucket size by measuring throughput over the first few training steps
- Pitfalls: Warmup samples discarded (HOROVOD_AUTOTUNE_WARMUP_SAMPLES); several steps averaged per sample then median to suppress noise

```
{ BayesianVariable::fusion_buffer_threshold_mb, std::pair<double, double>(0, 64) },
{ BayesianVariable::cycle_time_ms, std::pair<double, double>(1, 100) }
scores_[sample_] = total_bytes_ / duration;
std::sort(scores_, scores_ + SAMPLES);
double med_score = scores_[SAMPLES / 2];
```

