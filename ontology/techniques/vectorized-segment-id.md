# Assign segment (event) ids with one diff->ne(0)->cum_sum expression (`vectorized-segment-id`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Number segments (events) with a single diff→ne(0)→cum_sum expression

## Cases

### [ImperialCollegeLondon/PyProBE](../../analyses/ImperialCollegeLondon__PyProBE.md)

- Evidence: [pyprobe/cyclers/basecycler.py · BaseCycler.event_expr](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py)
- Use in training: When splitting long trajectory logs at episode/stage boundaries, number them with a cumsum expression instead of a Python loop.

```
pl.col("Step").diff().fill_null(0).ne(0).cum_sum().cast(pl.UInt64).alias("Event")
```

