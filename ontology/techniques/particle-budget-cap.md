# Preallocate max particle count + remove static particles each step (`particle-budget-cap`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`
- Repositories: 1

## Cases

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- Evidence: [src/FLOWUnsteady_simulation.jl · max_particles = Int(1e5)](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl), [src/FLOWUnsteady_vehicle_vlm_unsteady.jl · generate_static_particle_fun (reverse-order remove_particle loop)](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_vehicle_vlm_unsteady.jl)
- Use in training: Use fixed-capacity buffers for dynamically growing entities (particles, projectiles)
- Pitfalls: Behavior on exceeding the cap is on the FLOWVPM side — user must configure

