# Compute static chunk size from work, thread count, and max chunk; parallel copy and set use static chunks of 2048 (`chunked-static-schedule`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `thread-oversubscription`
- Repositories: 1

Also known as: Compute the static chunk size from workload, thread count and max chunk, with parallel copy and setup using static chunk 2048

## Cases

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/include/parallelization/omp_structure.hpp · computeStaticChunkSize / parallelCopy / parallelSet](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/omp_structure.hpp)
- Use in training: In CPU vector-environment loops, matching chunks evenly per thread reduces scheduling overhead and tail imbalance

