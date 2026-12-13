# Balanced partitioning by prefix sum of element weights (Exscan) (`weighted-prefix-partition`)

- Category: `multi-device`
- Bottleneck: `load-imbalance`
- Repositories: 1

Also known as: Even load partitioning via prefix sum (Exscan) of element weights

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_forest/t8_forest_partition.cxx · t8_forest_partition_compute_new_offset](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx)
- Use in training: When splitting envs of differing cost (episode length, collision count) across GPUs/processes, set boundaries via cost-weighted prefix sums
- Pitfalls: Empty partitions can occur, handled with while instead of if

```
sc_MPI_Exscan (&local_partition_weight, &local_offset, 1, sc_MPI_DOUBLE, sc_MPI_SUM, comm);
...
accumulated_weight += weight_fcn (forest_from, ltreeid, ielm);
while (accumulated_weight > forest_weight * iproc / mpisize) { ... }
```

