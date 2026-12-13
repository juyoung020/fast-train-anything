# Global (DIRECT-L) search then local (BOBYQA) refinement (`global-then-local-optimization`)

- Category: `gradient-free`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Global (DIRECT-L) search followed by local (BOBYQA) refinement

## Cases

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightApps/design/pidopt.jl · optimize_PID](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/design/pidopt.jl), [lib/FlightApps/src/c172/c172.jl · trim (Opt(:LN_BOBYQA))](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightApps/src/c172/c172.jl)
- Use in training: Derivative-free PID gain search on a weighted cost of frequency-domain metrics (sensitivity, bandwidth) — same two-stage structure works for reward-weight search
- Pitfalls: Trim uses BOBYQA alone, maxeval=100000, initial_step fixed at 0.05

```
opt_glb = Opt(:GN_DIRECT_L, length(x0))
(minf, minx, exit_flag) = optimize(opt_glb, x0)
#second pass with local optimizer
opt_loc = Opt(:LN_BOBYQA, length(x0))
```

