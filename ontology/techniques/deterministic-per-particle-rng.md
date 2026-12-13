# Deterministic per-particle RNG in parallel regions (derived from base seed) (`deterministic-per-particle-rng`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Deterministic per-particle RNG in parallel regions (derived from the base seed)

## Cases

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/particle_swarm.f90 · base_seed, next_random_seed](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90)
- Use in training: Derive RNG for parallel rollouts from the entity id, independent of worker order, for reproducibility.

