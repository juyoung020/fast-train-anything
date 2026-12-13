# Cap solver max time at the sample period Ts (`limit-solve-time`)

- Category: `convergence-control`
- Bottleneck: `tail-latency`
- Repositories: 1

## Cases

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/general.jl · limit_solve_time](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/general.jl)
- Use in training: Bound tail latency within the period in realtime loops (or a teacher MPC during training).
- Pitfalls: timed-out solutions are suboptimal - check status with getinfo

