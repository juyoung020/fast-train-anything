# Select among arithmetically identical kernel variants (HalfSweep/FullSweep/FullSweepGlobal) via config (`kernel-variant-tuning-knob`)

- Category: `autotuning`
- Bottleneck: `low-occupancy`, `memory-capacity`
- Repositories: 1

Also known as: Choose by setting among kernel variants identical in exact arithmetic (HalfSweep/FullSweep/FullSweepGlobal)

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem/dgsem.jl · struct HalfSweep / FullSweep / FullSweepGlobal](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/dgsem.jl), [docs/src/heterogeneous.md · tuning = Tuning(flux_differencing_kernel = FullSweep())](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- Use in training: Keep two kernels for the same physics - duplicated compute (2x flux) vs shared-memory exchange - and choose per machine
- Pitfalls: HalfSweep is generally faster on recent NVIDIA, FullSweep is competitive with few variables and high order or on older parts such as MI210 (docs)
- Pitfalls: Results differ between variants at rounding level

