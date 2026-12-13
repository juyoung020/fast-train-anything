# Preallocate COO triplet arrays at max size in the element loop, then sparse() once (`triplet-then-sparse`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`, `memory-roundtrip`, `python-overhead`
- Repositories: 2

Also known as: Assemble as (row, column, value) triplets then call sparse once / Preallocate COO triplet arrays at max size in the element loop and call sparse() once

## Cases

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- Evidence: [src/core/assembler.m · assembler](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/assembler.m)
- Use in training: When generating FEM-surrogate data inside a training loop, build sparse assembly as batch triplet generation, and if the pattern is fixed, cut further by updating only values.
- Pitfalls: Over-allocates memory by assuming up to 24x24 per element, then trims to counterInds at the end
- Pitfalls: K, M and C are all assembled with the same triplet indices, sharing index computation
- Pitfalls: The element loop itself is an interpreted sequential loop (including string-comparison branches), a bottleneck for large models

```
indsIK = zeros(nElems * 24 * 24, 1);
...
[JK, IK] = meshgrid(dofselemRed, dofselemRed);
indsIK(entriesSparseStorVecs) = IK(:);
valsK(entriesSparseStorVecs) = Ke(:);
...
K = sparse(indsIK, indsJK, valsK, size(KS, 1), size(KS, 1)) + KS;
```

### [precise-simulation/featool-multiphysics](../../analyses/precise-simulation__featool-multiphysics.md)

- Evidence: [core/assemblea.m · A = sparse( vRowInds, vColInds, vAvals, n_rows, n_cols )](https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/core/assemblea.m)
- Use in training: For sparse matrices, collect COO arrays and convert once instead of inserting element by element

