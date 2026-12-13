# Do not re-evaluate already evaluated individuals (`skip-already-evaluated`)

- Category: `training-loop`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Do not re-evaluate individuals that are already evaluated

## Cases

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/core/evaluator.py · Evaluator.eval](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/core/evaluator.py)
- Use in training: In evolutionary policy search, save sim calls by not re-evaluating surviving parents (a separate re-evaluation policy if noise is large).
- Pitfalls: With noisy objectives (RL returns) re-evaluation may be needed - an option to turn it off exists

```
if skip_already_evaluated:
    I = [i for i, ind in enumerate(pop) if not all([e in ind.evaluated for e in evaluate_values_of])]
```

