# Compare population on minibatches, rank the hall of fame (HoF) on full data (`minibatch-fitness-full-hof`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Compare populations on mini-batches, rank the Hall of Fame (HoF) on full data

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · batching / batch_size](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py), [examples/automatic_batching.py · module docstring](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/examples/automatic_batching.py)
- Use in training: In evolutionary/search-based learning, compare candidates cheaply on small random batches and use full evaluation only for final adoption and checkpoint comparison.
- Pitfalls: Mini-batch noise makes selection jittery; final selection (HoF) must use full data

```
batching="auto": evolves populations against a mini-batch while still ranking
the hall of fame on the full dataset. batch_size=None: full dataset at N <= 1000,
128 below 5000, 256 below 50,000, and 512 above.
```

