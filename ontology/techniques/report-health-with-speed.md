# Report zero divergence and overflow alongside speed (`report-health-with-speed`)

- Category: `measurement`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 3

Also known as: A run that blows up or drops contacts looks faster - also check NaN and inf 0, buffer overflow 0 and an accuracy tolerance / Check result finiteness per benchmark (jax_debug_nans does not see repeated jit calls, so check explicitly) / Record RTF and flight quality (APE, reach count, gradient cosine) in the same record

## Cases

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [docs/data/examples_bench.json · rtf[pid], ape_trans_rmse_m[pid], gradient_cosine[gain_tuning]](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/data/examples_bench.json)
- Use in training: Always keep an accuracy metric next to the speed number

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [docs/guide/performance.rst · Time the workload](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- Use in training: Attach divergence and overflow counters to training-throughput reports

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- Evidence: [probdiffeq/util/benchmark_util.py · assert_finite](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py)
- Use in training: If a fast setting produces NaN, invalidate the speed record

```
# This check is explicit because 'jax_debug_nans' does not
# inspect repeated calls of a jitted function.
```

