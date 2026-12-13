# Compute preprocessing shared by all faces (edge sampling, size field, seeding) once and broadcast (`shared-prep-once-broadcast`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Preprocessing shared by all faces (edge sampling, size field, seeding - half the total work) is done once on the calling thread and sent to workers; for large files, workers are spawned early to overlap with parsing

## Cases

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- Evidence: [src/mesh/pool.ts · Module comment ("prep", TessPrep) / poolTuning.eagerChars=3_000_000 / run (this.spawn())](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- Use in training: Compute shared environment assets (terrain/map preprocessing) once and broadcast instead of recomputing per worker.
- Pitfalls: Each worker parses the STEP text itself. The parsed model is not copied, but memory scales with worker count

