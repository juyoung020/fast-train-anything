# Analytically predict hit/miss per cache level from stencil reuse distance and cache size (layer conditions) (`layer-condition-cache-prediction`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Analytically predict at which level hits/misses occur from the stencil's reuse distance and cache size (layer condition)

## Cases

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- Evidence: [kerncraft/cacheprediction.py · LayerConditionPredictor, CacheSimulationPredictor](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/cacheprediction.py)
- Use in training: In grid-based sims (fluid, terrain), choose block sizes so the layer condition fits in L2
- Pitfalls: Applies only when all loop strides are 1 and array references are linear, otherwise use the cache simulator

