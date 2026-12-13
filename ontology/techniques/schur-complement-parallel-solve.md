# Parallel direct solve/multigrid eliminating processor-interior DOFs and solving only the boundary Schur complement globally (`schur-complement-parallel-solve`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `communication`
- Repositories: 1

Also known as: Parallel direct solve and multigrid that eliminate processor-interior DOFs and solve only the boundary Schur complement globally

## Cases

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- Evidence: [src/bpmat/TACSSchurMat.cpp · TACSSchurMat](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/bpmat/TACSSchurMat.cpp), [src/TACSMg.cpp · TACSMg](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMg.cpp)
- Use in training: Limit communication in multi-GPU/process structural sims to boundary DOFs

