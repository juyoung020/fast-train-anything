# Checkpoint load, runtime init, compilation, and warmup are outside the measurement (`setup-warmup-outside-timer`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `preprocessing-cost`, `recompilation`
- Repositories: 3

Also known as: Checkpoint load, runtime init, compilation and warmup are outside the measurement but reported separately as setup_wall_time_seconds; declare precision, batch, warmup count and software versions / Run preparation/cleanup commands (cache clearing, state reset) before and after each run outside the measurement, with that time counted only in the run-count calculation / iter_batched excludes input setup from measurement and runs with a chosen batch size

## Cases

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- Evidence: [METHODOLOGY.md · setup_wall_time_seconds / warmup_cases](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- Use in training: Keep compile/init cost as a separate number, neither hidden nor mixed in.

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- Evidence: [src/bencher.rs · Bencher::iter_batched, BatchSize](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/bencher.rs)
- Use in training: Exclude env resets and buffer copies from measurement; time only the step function
- Pitfalls: PerIteration mixes in timer-call overhead; LargeInput limits memory for large inputs

```
b.iter_batched(|| data.clone(), |mut data| sort(&mut data), BatchSize::SmallInput)
```

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- Evidence: [src/benchmark/mod.rs · run_preparation_command, run_conclusion_command, runs_in_min_time](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/mod.rs)
- Use in training: When comparing data-loader cold and hot starts, control page-cache state with the preparation step
- Pitfalls: Cold-cache measurement uses --prepare 'sync; echo 3 > /proc/sys/vm/drop_caches'

