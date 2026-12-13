# Skip dead 16-node blocks that stay zero across the whole solution in every node kernel (smoothing, transfer, CG vector ops) (`live-block-skip`)

- Category: `sparsity`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Skip dead 16-node blocks that stay zero throughout the solve in all node kernels (smoothing, transfer, CG vector ops)

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · Level::build_live / cheb_step_fused (if !live[nb / BLK] continue) / BLK=16](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [CHANGELOG.md · Live-set skipping ... Worth ~35 % on shell-like parts](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/CHANGELOG.md)
- Effect: About 35 % on shell geometries (CHANGELOG); 3DBenchy is only 18 % alive
- Use in training: Skip padded grids or inactive environment slots with per-block active flags.
- Pitfalls: Value preservation rests on "skipped writes would write 0 where it is already 0", so the masking invariant (constrained DOFs always 0) must not be broken

