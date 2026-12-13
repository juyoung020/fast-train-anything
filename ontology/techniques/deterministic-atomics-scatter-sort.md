# Replace float atomic accumulation with scatter-sort-reduce and counter-allocation atomics with a record->sort->scan->execute two-pass for bitwise identity across runs (`deterministic-atomics-scatter-sort`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Float atomic accumulation via scatter-sort-reduce and counter-allocation atomics via a record -> sort -> scan -> execute 2-pass, giving bit-identical results run to run

## Cases

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [design/deterministic-execution.md · Pattern A / Pattern B](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/design/deterministic-execution.md), [warp/native/deterministic.cu · deterministic](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/deterministic.cu)
- Use in training: Guarantee the same result for the same seed for RL reproducibility and regression tests, and turn it off in performance builds
- Pitfalls: atomic_cas/exch and tile atomics are unsupported
- Pitfalls: Need to diagnose overflow of the record-buffer limit (deterministic_max_records)

```
wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN   # or GPU_TO_GPU
# Integer adds with unused results keep the original atomic path (already deterministic) -> zero overhead
```

