# Stack filters and column selection as a LazyFrame plan, collect once on demand (`lazy-columnar-query`)

- Category: `data-pipeline`
- Bottleneck: `memory-capacity`, `python-overhead`
- Repositories: 1

Also known as: Stack filters and column selection as a plan with LazyFrame and collect once on request

## Cases

### [ImperialCollegeLondon/PyProBE](../../analyses/ImperialCollegeLondon__PyProBE.md)

- Evidence: [pyprobe/filters.py · _filter_numerical / _step (lf.filter chain)](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/filters.py), [pyprobe/cyclers/basecycler.py · get_pyprobe_dataframe (.select(importers).with_columns(event_expr()).collect())](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py), [docs/source/examples/maximising-performance.ipynb · Using collect() to Optimize Multiple get() Calls](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/docs/source/examples/maximising-performance.ipynb)
- Use in training: Write offline RL/surrogate training data preprocessing as lazy queries that read only needed columns/rows and materialize once.
- Pitfalls: calling get() repeatedly on the same lazy result re-runs the plan each time — collect() first or get several columns in one get() (notebook)

```
return (self._imported_dataframe.select(importers)
        .with_columns(self.event_expr())
        .collect())
```

