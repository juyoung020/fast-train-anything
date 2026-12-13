# Cache invalidation via modification counter (`modid-cache-invalidation`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Invalidate caches with a modification counter

## Cases

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/aerodynamics/AbstractAerodynamicCalculator.java · checkCache / voidAerodynamicCache](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/aerodynamics/AbstractAerodynamicCalculator.java)
- Use in training: Recompute coefficients derived from slowly changing inputs such as geometry only when the modification ID changes - directly usable for caching domain-randomization parameters that change per episode.

