# Pregenerate millions of tasks stored compressed; sample by device array indexing during training (`pregenerated-task-bank`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Pregenerate millions of tasks and store compressed; sample during training by indexing device arrays

## Cases

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- Evidence: [src/xminigrid/benchmarks.py · load_benchmark (load_bz2_pickle), Benchmark.sample_ruleset / get_ruleset](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/benchmarks.py)
- Use in training: Avoid expensive task/terrain generation at reset; sample by index from a prebuilt bank
- Pitfalls: Task generator (scripts/ruleset_generator.py) runs once, outside training

```
def load_bz2_pickle(path):
    with bz2.open(path, "rb") as f: ruleset = pickle.load(f)
```

