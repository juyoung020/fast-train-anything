# Fuse one Chebyshev step (residual diff, Dinv multiply, direction, solution update) into one pass; first step does 4 ops in 1 pass (`fused-smoother-pass`)

- Category: `kernel-fusion`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Fuse one Chebyshev step (residual difference, Dinv multiply, direction, solution update) into a single pass; the first step does 4 ops in 1 pass

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · cheb_step_fused / cheb_first_fused ("replaces fill + diag_apply + axpby + axpy")](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [crates/filasim-core/src/mg.rs · Level::dinv (symmetric 3x3 blocks stored compressed as 6 - smoother's main memory traffic is 6/9)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- Use in training: Fuse chains of memory-bandwidth-bound vector ops into one loop and store symmetric blocks compressed.

