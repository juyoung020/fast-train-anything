# Expand the basis with the max-error training parameter chosen by a cheap error estimator (`weak-greedy-error-estimator`)

- Category: `surrogate-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Extend the basis by picking the training-set parameter with the max error from a cheap error estimator

## Cases

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/algorithms/greedy.py · weak_greedy](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py), [src/pymor/algorithms/greedy.py · rb_greedy](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py)
- Use in training: Cut the sample count by generating surrogate training data (high-fidelity solutions) only at the parameters with the largest error.
- Pitfalls: Without an error estimator (use_error_estimator=False) a full-model solution is needed every iteration

```
if atol is not None and max_err <= atol: ...
if rtol is not None and max_err / max_errs[0] <= rtol: ...
```

