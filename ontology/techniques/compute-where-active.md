# Place compute elements (Lagrangian particles) only where vorticity exists (`compute-where-active`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Place computational elements (Lagrangian particles) only where vorticity exists

## Cases

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- Evidence: [README.md · uses computational elements only where there is vorticity](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/README.md)
- Effect: claim: ~100x vs mesh LES; source: README.md; conditions: Similar accuracy (qualitative)
- Use in training: Particle representations that track phenomena of interest instead of a full-domain grid

