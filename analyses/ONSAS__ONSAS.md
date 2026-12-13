# ONSAS/ONSAS

## Overview
A nonlinear structural analyzer written in Octave/MATLAB. Supports truss, co-rotational frame, shell and tetrahedral elements, Newton-Raphson/arc-length static analysis, Newmark and α-HHT dynamics, and hydrodynamic (aeroelastic) elements. No GPU or parallelism; the material is the numerical techniques (sparse assembly, continuation, complex-step). relevance: partial.

## Speed claims
None.

## Techniques
### 1. Preallocated COO triplet assembly (triplet-then-sparse)
`src/core/assembler.m`: index and value arrays of size `nElems*24*24` are created in advance, (I,J) are filled per element with meshgrid, and `sparse(I,J,V)` is called once at the end. K, M and C share the same indices.
- Pitfall: the element loop is a sequential interpreter loop + strcmp branching.

### 2. Solving multiple right-hand sides at once (multi-rhs-single-factorization, new)
`computeDeltaU.m`: the factorization is shared with `[Δu*, Δū] = K \ [r, f]`.

### 3. Arc-length continuation (arc-length-continuation, new)
If the quadratic discriminant of the cylindrical constraint is negative, the arc length is halved (up to 10 times); the predictor sign is the inner product with the previous increment or the sign of det(K).

### 4. Complex-step material tangent (complex-step-derivative)
`src/math/complexStepConsMat.m`: 6 columns of dS/dE with an imaginary perturbation h=1e-10.

### 5. Triple convergence test (objective-based-convergence)
`convergenceTest.m`: relative force residual / relative displacement / iteration cap. Hitting the cap is also treated as convergence (anti-pattern).

## Verification
- Displacement comparison on the MOxUnit example problem, Octave docker and MATLAB CI.

## Anti-patterns
- String branching in the interpreter element loop, iteration cap = convergence.

## Sources
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/assembler.m
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/computeDeltaU.m
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/math/complexStepConsMat.m
- https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/convergenceTest.m
