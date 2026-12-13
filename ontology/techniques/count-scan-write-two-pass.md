# Count neighbors kernel, exclusive_scan for offsets, rerun search to write IDs (variable-length output without atomics) (`count-scan-write-two-pass`)

- Category: `memory-layout`
- Bottleneck: `correctness-risk`, `memory-capacity`
- Repositories: 1

Also known as: Count-neighbors kernel -> offsets via exclusive_scan -> redo the same search while writing IDs (variable-length output with no atomics)

## Cases

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- Evidence: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · neighborSearchNum / neighborSearchID (thrust::exclusive_scan)](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- Use in training: Compact per-entity variable-count results deterministically without atomics or a fixed upper bound
- Pitfalls: The search is done twice (2x compute) - in exchange for exact memory and determinism

