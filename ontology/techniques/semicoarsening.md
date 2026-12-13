# Multigrid coarsening halving each axis separately; thin plates keep in-plane levels and brick cells re-integrate KE (`semicoarsening`)

- Category: `algo-selection`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Multigrid coarsening that halves each axis independently. Thin plates keep in-plane hierarchy and brick-cell KE is re-integrated

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · Level::splittable / Level::coarsen](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [CHANGELOG.md · Semicoarsening ... 1 level / 2.74 s to 5 levels / 1.93 s](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/CHANGELOG.md)
- Effect: 1 M-cell plate 2.74 s -> 1.93 s, beam bundle 2.5-6x
- Use in training: Keeps multigrid levels from collapsing on anisotropic grids.
- Pitfalls: Brick-cell KE is not a multiple of cube KE and must be re-integrated

