# Update output struct fields with in-place fused broadcast (.=), no per-step allocation (`inplace-broadcast-update`)

- Category: `memory-saving`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: Update output-struct fields with in-place fused broadcast (.=) so there is no allocation per step

## Cases

### [sandialabs/UnsteadyKineticRotorDynamics.jl](../../analyses/sandialabs__UnsteadyKineticRotorDynamics.jl.md)

- Evidence: [src/UnsteadyKineticRotorDynamics.jl · _filter_outputs! / unsteady_step!](https://github.com/sandialabs/UnsteadyKineticRotorDynamics.jl/blob/73faed7239206b012e98d62e2f5787abe978d0b8/src/UnsteadyKineticRotorDynamics.jl)
- Use in training: Write Julia sim-step state updates with .= to avoid GC.
- Pitfalls: The _ifw_ops path allocates every call with similar(Vx_base)

