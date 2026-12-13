# Compute objective/constraint values + gradients (+ Hessian) together, only when decision variables change (`objective-memo-cache`)

- Category: `memory-layout`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 7

Also known as: Cache evaluated points by hash key to avoid re-evaluation / Cache function values and gradients for the same x / Cache objective values keyed by search position (tuple of integer indices) to skip re-evaluation / Compute objective/constraint values + gradients (+Hessian) together only when decision variables change / Remove same-point re-evaluation with an exact-key cache / Skip Nexus re-evaluation when inputs are unchanged / Skip recomputing objective, constraints and gradient for the same x

## Cases

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/controller/nonlinmpc.jl · get_nonlinops (update_objective!, update_con!)](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl), [src/general.jl · isdifferent](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/general.jl)
- Use in training: In trajectory optimization with expensive rollouts, get values, gradients and constraints from one rollout.
- Pitfalls: isdifferent uses !== comparison - no recompute for equal values. Force flag forces refresh after external changes like setmodel!
- Pitfalls: JuMP calls values and gradients in separate callbacks, so without this memo the prediction rollout repeats 2-3 times (inferred)

```
if isdifferent(Z̃_arg, Z̃_J) || mpc.force∇J[]
    mpc.force∇J[] = false
    Z̃_J .= Z̃_arg
    J[], _ = value_and_gradient!(J!, ∇J, ∇J_prep, grad, Z̃_J, J_cache...)
end
```

### [bayesian-optimization/BayesianOptimization](../../analyses/bayesian-optimization__BayesianOptimization.md)

- Evidence: [bayes_opt/target_space.py · _hashable / TargetSpace.probe (x in self → self._cache)](https://github.com/bayesian-optimization/BayesianOptimization/blob/ec451235ec4c4c8782d7d10a83a59311c1937aa9/bayes_opt/target_space.py)
- Use in training: Store expensive training-run results by config hash to prevent rerunning the same config.
- Pitfalls: Float-tuple keys mean slightly different points get different keys; duplicate registration raises by default

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.__call__](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py)
- Use in training: Use the cache to prevent retrying the same config in HPO, and discretize configs onto a grid to raise the hit rate.
- Pitfalls: Keys match exactly because the search space is discretized onto a grid — hit rate is 0 in continuous spaces
- Pitfalls: For noisy objectives (RL evaluation) the cache locks in the first sample

```
pos_t = tuple(pos)
if self._storage.contains(pos_t):
    return self._storage.get(pos_t), params
else:
    result, params = self._call_objective(pos)
    self._storage.put(pos_t, result)
```

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- Evidence: [RCAIDE/Framework/Optimization/Common/Nexus.py · Nexus.evaluate](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Optimization/Common/Nexus.py)
- Use in training: In optimizers that query objective, inequality and equality constraints separately, run mission analysis only once per design point
- Pitfalls: Deepcopies the entire input table on every evaluation

```
if np.all(self.optimization_problem.inputs==self.last_inputs) \
   and self.last_fidelity == self.fidelity_level \
   and self.force_evaluate == False:
    pass
else:
    self._really_evaluate()
```

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pyOpt_optimizer.py · Optimizer.cache / _masterFunc2 (np.isclose(x, cache["x"], atol=EPS, rtol=EPS))](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimizer.py)
- Use in training: For optimizers that request objective, constraints and gradients separately, run the sim for the same x only once.
- Pitfalls: The gradient cache must be cleared when x changes - the code explicitly sets it to None

```
if not np.isclose(x, self.cache["x"], atol=EPS, rtol=EPS).all() or "funcs" not in self.cache:
    ...  # user function call
    self.cache["gobj"] = None; self.cache["gcon"] = None
    self.cache["x"] = x.copy()
```

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- Evidence: [src/pysolver_view/optimization/evaluation.py · OptimizationEvaluation._evaluate_fitness](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/optimization/evaluation.py)
- Use in training: In optimizations (reward design, parameter estimation) where objective, constraint and gradient callbacks call an expensive simulation separately, cut calls with the same x to one.
- Pitfalls: Uses np.array_equal exact comparison, not a tolerance comparison. Deliberately so that very small FD steps and complex-step probes are treated as different points (comment)
- Pitfalls: Objective and constraints must be computed together as one fitness vector for this to pay off

```
if (use_cache and self.cache["x"] is not None
        and np.array_equal(point, self.cache["x"])):
    return self.cache["fitness"].copy()
```

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/pysolver_view/optimization.py · OptimizationSolver.fitness](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py), [turboflow/pysolver_view/optimization.py · OptimizationSolver.gradient](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py)
- Use in training: Handing one model-evaluation result to optimizers such as scipy that ask for objective, constraints and gradient separately cuts evaluations to about 1/3 (inferred)
- Pitfalls: Calls during finite differencing (called_from_grad) must be separated so they do not update the cache, or the cache breaks

```
if np.array_equal(x, self.cache["x"]):
    return self.cache["fitness"]
...
if np.array_equal(x, self.cache["x_jac"]):
    return self.cache["gradient"]
```

