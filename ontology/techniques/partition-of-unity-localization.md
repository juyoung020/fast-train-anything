# Split global RBF interpolation into overlapping local clusters (partition of unity) and blend with weights (`partition-of-unity-localization`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Split the global RBF interpolation into overlapping local clusters (partition of unity) and combine with weights

## Cases

### [precice/precice](../../analyses/precice__precice.md)

- Evidence: [src/mapping/PartitionOfUnityMapping.hpp · PartitionOfUnityMapping](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/PartitionOfUnityMapping.hpp), [src/mapping/device/KokkosPUMKernels_Impl.hpp · compute_weights (normalizedWeights)](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- Use in training: Use local subproblems instead of a dense global kernel matrix (O(N^3)) - cutting the cost of building surrogate and interpolation fields
- Pitfalls: An error if an output vertex belongs to no cluster - sanity checks included

