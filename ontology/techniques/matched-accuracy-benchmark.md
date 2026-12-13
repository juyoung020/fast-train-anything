# Compare at the same achieved error (`matched-accuracy-benchmark`)

- Category: `measurement`
- Bottleneck: `correctness-risk`, `measurement-error`, `sample-efficiency`
- Repositories: 8

Also known as: A separate benchmark suite comparing against published numerical reference values (Schafer-Turek, etc.) / Compare by interpolating cost at matched achieved error / Measure time to target quality (e.g. eval loss 0.925) and stop immediately on reaching it / Report accuracy such as recall@k with approximate GPU algorithms; never compare as equal to exact CPU algorithms / Same tolerance, fresh process per model, rotated order, speed compared only on models all succeeded on, nearer of two reference surfaces / Speed comparison at the same accuracy (XFoil resolution vs NF model size) / Time and quality (IGD, f_gap, hv_gap) in the same table, mean +- standard deviation over several seeds / Work-precision diagram (tolerance sweep -> runtime vs error), with SciPy LSODA as the reference solution

## Cases

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- Evidence: [bench/README.md · Fairness rules / KPIs (First file vs Same file again, Peak memory)](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/README.md), [bench/run.ts · Runner](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/run.ts)
- Use in training: When comparing sim speed, measure at equal accuracy, the same success set, and separate cold and warm starts.
- Pitfalls: Including failed models in speed comparison makes libraries that fail on hard models look fast, so compare only on commonly successful models

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [benchmarks/README.md · achieved accuracy vs scipy DOP853 rtol 1e-11](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/README.md), [benchmarks/reverse_mode_vs_diffrax.py · benchmark script](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/reverse_mode_vs_diffrax.py)
- Use in training: Compare speedups that change precision/steps at the same achieved error.

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- Evidence: [skills/optimize-for-gpu/SKILL.md · 5. Validate semantics before speed](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md)
- Use in training: Report speed of approximate-physics or low-precision versions together with accuracy (trajectory error, win rate)

### [mlcommons/training](../../analyses/mlcommons__training.md)

- Evidence: [llama2_70b_lora/scripts/mlperf_logging_utils.py · MLPerfCallback.on_step_begin (RUN_STOP status success/fail)](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/scripts/mlperf_logging_utils.py), [llama2_70b_lora/README.md · --target_eval_loss 0.925](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/README.md)
- Use in training: RL too should be compared by 'wall clock to the target return' to judge sample efficiency and throughput changes together
- Pitfalls: If max_steps is not reached the run is recorded with status fail - failed runs are also kept in the results
- Pitfalls: Changes that raise only throughput while slowing convergence (large batch, low precision) show up in this metric

```
if eval_loss_list and eval_loss_list[-1] <= self.mllogger.target_eval_loss:
    control.should_training_stop = True
    self.mllogger.end(constants.RUN_STOP, value=eval_loss_list[-1],
        metadata={"samples_count": ...*self.gbs, "status": "success"})
```

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- Evidence: [studies/speed_vs_xfoil_at_constant_accuracy/plot.py · speed_vs_accuracy_tradeoff](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/studies/speed_vs_xfoil_at_constant_accuracy/plot.py), [studies/speed_vs_xfoil_at_constant_accuracy/make_data_xfoil_varying_resolution.py · XFoil resolution sweep](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/studies/speed_vs_xfoil_at_constant_accuracy/make_data_xfoil_varying_resolution.py)
- Use in training: Always compare surrogate-sim speed claims at the same error level.
- Pitfalls: README quote - if you do not care about accuracy, a speedup comes for free (coarse discretization)

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/util/benchmark_util.py · workprec / WorkPrec](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py), [benchmarks/A4_work-precision-linear-high-dimensional.py · solver_scipy(method="LSODA") reference, comparison with Diffrax Tsit5 and SciPy RK45](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/benchmarks/A4_work-precision-linear-high-dimensional.py)
- Use in training: When comparing sim speedups, compare the time at the same accuracy

```
precision = target_fun(arg)
precision = tree.tree_map(lambda x: x.block_until_ready(), precision)
work_first_run = np.asarray(timing.perf_counter() - t0)
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm/tests/benchmark.rs · schafer_turek_2d1](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/tests/benchmark.rs)
- Use in training: When comparing speed, also check that physical quantities of the reference problem such as drag are inside the reference range.

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [src/pysamoo/benchmark/core.py · run_benchmark / summarize](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/benchmark/core.py), [docs/BENCHMARKING.md · Recommended workflow](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/BENCHMARKING.md)
- Use in training: Compare training-speed improvements with quality metrics and time together at the same budget, over 5+ seeds.
- Pitfalls: Infeasible and empty runs are scored as inf and shown with feasible_rate

```
Baseline first ... Vary one thing at a time ... Use several seeds (n_seeds>=5) and compare
mean ± std ... Watch time/run alongside quality
```

