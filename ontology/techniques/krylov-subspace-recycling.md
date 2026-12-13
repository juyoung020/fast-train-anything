# Recycle harmonic Ritz vector subspaces between restarts with FGCRODR (deflation) (`krylov-subspace-recycling`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Recycle the harmonic Ritz vector subspace between restarts with FGCRODR (deflation)

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/src/linear_algebra/CSysSolve.cpp · FGCRODR_LinSolverImpl (GetLinear_Solver_Restart_Deflation)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysSolve.cpp)
- Use in training: When solving similar linear systems repeatedly in consecutive steps and Newton iterations, reuse the previous solve's subspace to reduce iterations
- Pitfalls: Shares the V and Z workspace with FGMRES, so deflation must be reset when FGMRES is called (code comment)
- Pitfalls: Error if subspace size > 200

