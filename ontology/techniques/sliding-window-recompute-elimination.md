# In a serial loop skip producer values computed by earlier iterations and compute only new parts (warm-up guard in consumer-first order) (`sliding-window-recompute-elimination`)

- Category: `cache-blocking`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`
- Repositories: 1

Also known as: In serial loops skip producer values already computed by previous iterations and compute only newly needed parts (warmup guard in consumer-first order)

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/SlidingWindow.cpp · SlidingWindowOnFunctionAndLoop / InjectWarmupGuards](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/SlidingWindow.cpp)
- Use in training: Compute overlapping windows (moving averages, frame-stacked observations, reverse GAE accumulation) incrementally instead of recomputing every step
- Pitfalls: Holds only for serial loops; making that loop parallel loses the reuse

```
//   1. Order the Funcs realized around it consumers-first, so that by the time
//      we slide a Func we know how far back its consumers start, and can warm
//      it up in time for them (SlidingWindow::consumers_first).
//   2. Slide each one, rewinding the loop min further as needed
```

