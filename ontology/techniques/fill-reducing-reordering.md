# Renumber via AMD/ND/RCM before factorization to reduce fill-in and bandwidth (`fill-reducing-reordering`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Reduce fill-in and bandwidth with AMD/ND/RCM renumbering before factorization

## Cases

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- Evidence: [src/TACSAssembler.cpp · computeReordering (ND_ORDER, AMD)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSAssembler.cpp), [src/bpmat/AMDInterface.cpp · (AMD interface)](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/AMDInterface.cpp)
- Use in training: Cut factorization cost in sims that use sparse direct solves (joint chains, FEM)
- Pitfalls: Connectivity cannot be changed after renumbering (blocked with an error message)

