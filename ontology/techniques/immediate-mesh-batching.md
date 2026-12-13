# Batch all glyphs of a string into one mesh, one draw call (`immediate-mesh-batching`)

- Category: `memory-layout`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Gather the glyphs of a whole string into one mesh and draw once

## Cases

### [nasa/Mirage.jl](../../analyses/nasa__Mirage.jl.md)

- Evidence: [src/drawing.jl · get_immediate_mesh / update_mesh_vertices!](https://github.com/nasa/Mirage.jl/blob/0b812c44eb382e1d0659ccf133d08c7ce3637ae1/src/drawing.jl)
- Use in training: When drawing thousands of entities in a viewer, gather them into one buffer instead of per-entity draws

