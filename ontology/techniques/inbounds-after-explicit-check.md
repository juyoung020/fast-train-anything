# Check axes once outside the loop and propagate @inbounds (never disable bounds checks globally) (`inbounds-after-explicit-check`)

- Category: `divergence`
- Bottleneck: `instruction-throughput`
- Repositories: 1

Also known as: Check bounds once outside the loop then propagate @inbounds (do not turn off global bounds-check)

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem_p4est/dg_3d.jl · prolong2interfaces! (@boundscheck check_axes … @inbounds)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d.jl), [docs/src/performance.md · Do not disable bounds checking globally](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/performance.md)
- Use in training: Validate sizes once at kernel entry and run unchecked inside - both safety and speed
- Pitfalls: --check-bounds=no is actually much slower before Julia 1.13 (docs)

