# Thread-parallel (parallelFor) dynamics, cost, and derivatives per horizon node, cost sum via omp simd reduction (`per-node-parallel-derivatives`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Thread-parallel (parallelFor) dynamics, cost, and derivative computation per horizon node; cost sum via omp simd reduction

## Cases

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- Evidence: [include/crocoddyl/core/optctrl/shooting.hxx · ShootingProblemTpl::calc / calcDiff](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/optctrl/shooting.hxx)
- Use in training: Estimate: moving to GPU gives a 2D grid of (nodes x envs). Derivatives over the whole horizon are independent, so they can be laid out on the same axis as RL env batching.
- Pitfalls: Each node needs its own data object (running_datas_[i]) to avoid races.
- Pitfalls: When built without MULTITHREADING, set_nthreads only warns and is ignored.

```
parallelFor(0, T_, nthreads_, [&](const std::size_t i) {
  running_models_[i]->calcDiff(running_datas_[i], xs[i], us[i]);
});
terminal_model_->calcDiff(terminal_data_, xs.back());
#pragma omp simd reduction(+ : cost_)
for (std::size_t i = 0; i < T_; ++i) cost_ += running_datas_[i]->cost;
```

