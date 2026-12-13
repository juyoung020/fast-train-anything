# Precompute factorizations (QR/LU) and evaluation matrices at init; each step only applies them (`offline-operator-precompute`)

- Category: `linear-algebra`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Precompute decompositions (QR/LU) and evaluation matrices at initialization, with every step only applying them

## Cases

### [precice/precice](../../analyses/precice__precice.md)

- Evidence: [src/mapping/BatchedRBFSolver.hpp · constructor comment 'allocates device memory and computes the LU decompositions', computeEvaluationOffline](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/BatchedRBFSolver.hpp)
- Use in training: For repeated mapping and interpolation on fixed geometry, minimize per-step cost by separating factor and apply
- Pitfalls: Pre-storing the evaluation matrix increases memory use

