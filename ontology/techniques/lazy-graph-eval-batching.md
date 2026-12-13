# Accumulate the graph lazily then eval: balance between too-frequent evals (fixed overhead) and too-large graphs (`lazy-graph-eval-batching`)

- Category: `launch-sync`
- Bottleneck: `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Collect the graph with lazy evaluation and then eval - balance between too-frequent eval (fixed overhead) and too-large graphs

## Cases

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [docs/src/usage/lazy_evaluation.rst · When to Evaluate](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/lazy_evaluation.rst)
- Use in training: Minimize synchronization points in a training loop with one eval per step (loss and parameters together)
- Pitfalls: Unused outputs are not computed but graph construction cost is still paid

```
The trade-off is between letting graphs get too large and not batching enough useful work.
for _ in range(100):
     a = a + b
     mx.eval(a)       # bad idea: fixed overhead with each graph evaluation
```

