# Compute deltas of only additions, deletions, and moves by comparing path+hash lists (`hash-delta-sync`)

- Category: `data-pipeline`
- Bottleneck: `communication`, `serialization`
- Repositories: 1

Also known as: Compute a delta of only additions, deletions and moves by comparing path+hash lists

## Cases

### [DroneDB/DroneDB](../../analyses/DroneDB__DroneDB.md)

- Evidence: [src/library/delta.cpp · getDelta (sameHash, AddAction, RemoveAction)](https://github.com/DroneDB/DroneDB/blob/9bfa876a0c234cd95eb6dbffebabfb027f6e21d3/src/library/delta.cpp)
- Use in training: Skip transferring items with identical hashes when syncing checkpoints/replay data remotely

