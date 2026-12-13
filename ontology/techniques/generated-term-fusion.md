# Expand equation-term tuples (time + convection + diffusion...) at compile time via generated functions, assembling one kernel per cell (`generated-term-fusion`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Unroll the equation-term tuple (time + convection + diffusion ...) at compile time with generated functions and assemble with one kernel per cell

## Cases

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [src/Discretise/Discretise_2_generated_distretisation.jl · _discretise_vector_model! (@kernel), _scheme!, _kernel_model](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Discretise/Discretise_2_generated_distretisation.jl)
- Use in training: Take reward, observation and physics terms as a term list and compute them in one kernel unrolled at compile time instead of launching a kernel per term.
- Pitfalls: Kernel arguments are copied by value - a lightweight copy (_kernel_field) passes only the needed columns (face_gDiff) rather than the whole mesh

```
# Kernel arguments are copied by value into per-thread local memory, so terms, sources and fields
# reach the discretise kernels without their mesh
ac, an = _scheme!(terms, nzval0, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
```

