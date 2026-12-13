# Prebuild and reuse workspace objects for lsim!/bodemag! (one per thread) (`reusable-workspace-inplace`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- Evidence: [lib/ControlSystemsBase/src/timeresp.jl · LsimWorkspace](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/timeresp.jl), [lib/ControlSystemsBase/src/freqresp.jl · BodemagWorkspace](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/freqresp.jl)
- Use in training: Preallocate output buffers in repeated evaluations (sims inside optimization) to eliminate GC.
- Pitfalls: do not share across threads

```
Note: for threaded applications, create one workspace object per thread.
```

