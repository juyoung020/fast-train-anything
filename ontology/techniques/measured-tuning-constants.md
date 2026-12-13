# Set work-partition constants by measurement and document the evidence (machine, model, % difference) (`measured-tuning-constants`)

- Category: `measurement`
- Bottleneck: `load-imbalance`, `memory-bandwidth`
- Repositories: 1

Also known as: Set work-splitting constants by measurement and record the basis (machine, model, difference %) in the docs

## Cases

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [docs/manual/structural/linear-solvers.md · BATCH_BYTES / PACKED_KEPT / PARALLEL_ENTRIES / SORTED](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md)
- Effect: claim: 8 MB batch 7-15% shorter, 32 MB another 3-9%; source: docs/manual/structural/linear-solvers.md; conditions: 8 models of 57k-918k unknowns, i7-13700KF 24 threads
- Use in training: Sweep constants like batch size and chunk size over several problem sizes and record the basis with the noise range.
- Pitfalls: Values within the difference between two runs (1%) are treated as equal and the median is chosen.
- Pitfalls: At 1 thread batching is actually slower (7.31 s vs 6.79 s) so batching is turned off.

```
BATCH_BYTES: ... Against one update at a time, batches of 8 MB take 7 to 15 % less time;
32 MB takes 3 to 9 % less than 8 MB; 128 MB takes from 1 % more to 7 % less than 32 MB.
```

