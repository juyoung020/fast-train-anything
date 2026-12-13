# Intra-node shared-memory offset array (`shared-memory-offset-array`)

- Category: `multi-device`
- Bottleneck: `communication`, `memory-capacity`
- Repositories: 1

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_forest/t8_forest_partition.cxx · t8_forest_partition_create_offsets (t8_shmem_array_allgather)](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx)
- Use in training: Multiple training processes on the same node share common tables (partition tables, replay metadata) without replication

