# SciML/ModelingToolkitCourse analysis

- Commit caf41b7ca6ed2c5a3ee2c97be511d690709adc9e / 52 stars / MIT / relevance: partial

## Overview
Eight lectures (lecture1~8): acausal modeling, hydraulics (stiffness), nonstiff RK theory, stiff/DAE methods, debugging, sparse matrices and structural singularity, index reduction and tearing. The code is lecture examples.

## Techniques (principles)
1. **Order and step balance** (lecture3): work = number of f evaluations, maximize h so that LTE≈TOL, practical optimal order 3~9.
2. **In-place RHS + remake** (lecture1).
3. **Compliance regularization** (lecture6): turn a massless rigid rod into a stiff rod to secure uniqueness of the solution.
4. Structural nonsingularity, Pantelides, TearingState (lecture7, 8): see the MTK core analysis.

## Use in training
When choosing an integrator for training simulations, compare by "number of f evaluations at the same error" (matched-accuracy), and handle constraint singularities with compliance.

## Sources
- https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture3.md
- https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture6.md
- https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture1.md
