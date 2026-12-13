# Save VTK every nsteps_save, restart files every nsteps_restart (`decimated-output-io`)

- Category: `postprocessing-reduction`
- Bottleneck: `memory-capacity`, `postprocessing-cost`
- Repositories: 2

Also known as: Record only at the save period (save_freq) and save points (save_pts), decoupled from the integration dt / VTK saves every nsteps_save, restart files every nsteps_restart

## Cases

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- Evidence: [src/FLOWUnsteady_simulation.jl · nsteps_save / nsteps_restart](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl)
- Use in training: Decouple visualization/checkpoint write intervals from steps

### [nasa/progpy](../../analyses/nasa__progpy.md)

- Evidence: [src/progpy/prognostics_model.py · simulate_to_threshold (next_save, save_pts, save_pt_index)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py)
- Use in training: Record trajectories only at the period training needs, not the sim dt - lowering memory and serialization cost.
- Pitfalls: Double saving is prevented when save_pt and save_freq overlap (code comment).

