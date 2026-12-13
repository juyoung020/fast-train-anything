# Lattice Boltzmann AA pattern: in-place collision and streaming in one buffer (`aa-inplace-streaming`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Lattice-Boltzmann AA pattern - collision and streaming in place with one buffer

## Cases

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm-gpu/src/lbm.wgsl · collide / population_index / aa_coords (AA_MODE override)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl), [docs/manual/fluid/gpu.md · Streaming layouts](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- Effect: claim: 152 bytes per cell update (304 for two buffers), RTX 4090 128^3 3897 vs 2578 MLUPS, one 152 MiB buffer saved at 128^3; source: docs/manual/fluid/gpu.md; conditions: D3Q19 TRT f32
- Use in training: When putting grid-type state (fluid, heat, diffusion) into an RL environment, cut traffic in half for memory-bandwidth-bound kernels with in-place updates that write only to addresses read.
- Pitfalls: A gather pass followed by a scatter pass must be separated so boundary rules do not overwrite a link's post-collision value.
- Pitfalls: At sizes that fit in cache such as 64^3, the difference between the two methods is small and varies between runs.

```
// Even steps read a cell and write its opposite directions; odd steps read opposite
// directions at the upstream neighbours and write each outgoing direction at the
// downstream neighbour. Each thread writes exactly the addresses it read, so distinct
// cells never race.
```

