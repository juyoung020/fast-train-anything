# Generate schedule candidates by evolutionary search (mutation), rank with an XGBoost cost model, measure only top + ε-greedy random, retrain the model on measurements (`learned-cost-model-evolutionary-tuning`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Generate schedule candidates by evolutionary search (mutation), rank with an XGBoost cost model, measure only top + epsilon-greedy random ones, retrain the model on measurements

## Cases

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [src/s_tir/meta_schedule/search_strategy/evolutionary_search.cc · EvolutionarySearch (population_size, genetic_num_iters, genetic_mutate_prob, eps_greedy, init_measured_ratio)](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/search_strategy/evolutionary_search.cc), [python/tvm/s_tir/meta_schedule/cost_model/xgb_model.py · XGBModel (num_warmup_samples=100, average_peak_score)](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/meta_schedule/cost_model/xgb_model.py)
- Use in training: Template for kernel/hyperparameter searches with costly measurements - filter candidates with a surrogate model to cut real measurements
- Pitfalls: Model predictions unused until measured samples reach num_warmup_samples (100); effectively random early on
- Pitfalls: Early stop via num_empty_iters_before_early_stop when no new candidates appear

```
inline std::vector<Schedule> SampleInitPopulation(int num);
inline std::vector<Schedule> PickWithEpsGreedy(const std::vector<Schedule>& inits, ...
masses.push_back(1.0 - genetic_mutate_prob);
```

