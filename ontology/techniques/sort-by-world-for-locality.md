# Reorder SoA position/velocity/density arrays in cell-sorted order (reorderDataD) so neighbor loops read contiguously (`sort-by-world-for-locality`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `uncoalesced-access`
- Repositories: 3

Also known as: Node in the reset graph that sorts archetypes by WorldID (queueSortByWorld) / Rearrange rows in world-id order with CUB onesweep radix sort inside the megakernel / Reorder SoA arrays of position, velocity, density and so on in cell-sorted order (reorderDataD) so neighbor-loop reads are contiguous

## Cases

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- Evidence: [src/sim.cpp · queueSortByWorld](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/sim.cpp)
- Use in training: Restore per-world locality after resets create/delete entities

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- Evidence: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · reorderDataD](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- Use in training: Keep spatially close entities adjacent in memory for cache hits in neighbor computation
- Pitfalls: Reordering costs every step - results must be mapped back via the original-order map (OriginalToSortedD)

```
sortedPosRadD[tid] = posRadVal; sortedVelMasD[tid] = velMasVal;   // __restrict__ inputs and outputs
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/device/sort_archetype.cpp · BlockRadixRankMatchEarlyCountsCustom](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/sort_archetype.cpp)
- Use in training: Gather entities of the same environment into adjacent rows to secure cache hit rate for world-level loops
- Pitfalls: The sort itself costs - only after steps with many creations and deletions

```
inline constexpr int RADIX_BITS = 8;   // 32-bit key in 4 passes
// Copied and modified from AgentRadixSortOnesweep in CUB to support megakernel
```

