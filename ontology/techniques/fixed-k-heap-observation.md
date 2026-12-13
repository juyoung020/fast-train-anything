# Pick only the K nearest road elements with a size-K max heap (no sort) for fixed-size observations, zero-padded if short (`fixed-k-heap-observation`)

- Category: `preprocessing-reduction`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`, `preprocessing-cost`
- Repositories: 1

Also known as: Pick only the K nearest road elements with a size-K max heap (no sort) for a fixed-size observation, zero-pad if fewer

## Cases

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- Evidence: [src/knn.hpp · selectKNearestRoadEntities](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/knn.hpp)
- Use in training: Variable count of nearby objects into a fixed-size observation tensor, O(N log K) with only per-thread local memory
- Pitfalls: only CPU debug builds verify against a full sort (isObservationsValid); GPU skips the check

```
make_heap(heap, heap + K, cmp);
for (roadIdx = K; roadIdx < roadCount; ++roadIdx) { /* replace if closer than heap top */ }
if (roadCount < K) { newBeyond = radiusFilter(...); fillZeros(heap + newBeyond, heap + K); }
```

