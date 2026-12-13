# At max iterations accept partial convergence if most residual is in aero states and proceed (optional) (`partial-convergence-acceptance`)

- Category: `convergence-control`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: At max iterations, accept partial convergence and continue if most residual lies in aero states (optional)

## Cases

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- Evidence: [src/SystemSolver.jl · allowAdvanceThroughUnconvergedAeroStates (aeroResErrorRatio)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- Use in training: When a sim step rarely fails to converge, continue leaving only less important substates in error instead of failing outright, cutting tail latency
- Pitfalls: Trades accuracy, so results need validation

