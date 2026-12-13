# Store parameters in per-type buffers (tunable, constant, discrete, caches) (`typed-parameter-buffers`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`, `python-overhead`
- Repositories: 1

Also known as: Store parameters split into per-type buffers (tunable, constant, discrete, caches)

## Cases

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [lib/ModelingToolkitBase/src/systems/index_cache.jl · IndexCache / BufferTemplate / ParameterIndex](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/index_cache.jl), [lib/ModelingToolkitBase/src/systems/parameter_buffer.jl · MTKParameters](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/parameter_buffer.jl)
- Use in training: In system identification and parameter optimization, keep only the parameters to differentiate as a contiguous vector to cut gradient computation and remake cost.
- Pitfalls: AD and optimization handle only the tunable part as a flat vector (SciMLStructures portion). Non-numeric parameters go into a separate Nonnumeric buffer

```
struct BufferTemplate
    type::TypeT
    length::Int
end
```

