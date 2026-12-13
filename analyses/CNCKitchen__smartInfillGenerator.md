# CNCKitchen/smartInfillGenerator

- Commit `32e368c8`, Rust (native rayon + WASM simd128), AGPL-3.0. Voxel FEM engine for 3D-print infill optimization.
- relevance: core. CPU, SIMD and threading optimizations of matrix-free multigrid CG are recorded together with measurements. Negative results are also kept (all-f32 failed before moving to mixed precision).

## Speed claims table
| Claim | Value | Hardware | Source |
|---|---|---|---|
| 1.05 M cells / 3.26 M DOF static analysis | 0.88 s (8 MGCG iterations) | 9800X3D 16T | PHASE1_RESULTS.md |
| Same problem on WASM, 1 thread | 4.95 s | Node 24 simd128 | PHASE1_RESULTS.md |
| 4 solver improvements (bit-identical results, same iteration count) | regbench 16.3 → 6.7 s (2.42×), Benchy 1 M 68.6 → 27.1 s | 16T | CHANGELOG.md |
| Symmetric KE column accumulation | AVX2 1.53×, wasm 1.26× in row form | — | CHANGELOG.md, mg.rs |
| Half-axis coarsening | 1 M version 2.74 → 1.93 s, beam bundles 2.5–6× | — | CHANGELOG.md |

## Techniques
1. **Two-phase slab scatter** (`two-phase-slab-scatter`, thread-sync-reduction): even z-slabs are processed concurrently, then odd slabs concurrently. Slabs in the same phase are at least 2 cells apart and share no nodes, so no atomics or locks are needed. Replacing the previous 8-color pass with 2 phases cut joins from 8 to 2 and improved cache locality.
```rust
for phase in 0..2 {
    let slabs: Vec<&Vec<u32>> = self.slabs.iter().skip(phase).step_by(2).collect();
    par::for_each(&slabs, |slab| { for &ci in slab.iter() { unsafe { self.apply_cell_both::<COLUMN>(ci as usize, x, &ys) }; } });
}
```
2. **Skipping dead blocks** (`live-block-skip`): active flag per block of 16 nodes. About 35 % faster on shell geometry.
3. **Mixed precision** (`mixed-precision-refinement`): outer CG in f64, V-cycle in f32, dot products accumulated in f64. Convergence was recovered at +20 % time.
4. **Per-target kernel form** (`target-gated-kernel-form`): `KERNEL_COLUMN` is chosen with cfg(target_arch).
5. **Fused smoothing** (`fused-smoother-pass`): one Chebyshev step is done in one pass, and Dinv is stored compressed as only 6 symmetric values.
6. **Half-axis coarsening** (`semicoarsening`), **warm start** (`solver-warm-start`; the lmax-estimating power iteration also goes from 8 cold to 3 warm).
7. **Parallel abstraction layer** (`unified-par-layer`): rayon and sequential run through the same path, and reductions do not go through this layer.

## Verification and measurement
- Matrix-free apply checked against an assembled dense matrix, MGCG checked against the direct solution to 1e-6, patch test 1e-8, Timoshenko comparison, and an assertion of monotone convergence under refinement.
- regbench (`ci-perf-gate`): fails if quality Q exceeds ±0.5 %; time and iteration count I are only reported relative to the baseline. preflight.mjs is the pre-push gate.
- solvebench records live/dead DOF counts and kernel micro-timings. Profile distribution: smoothing 65 %, residual 12 %, f64 operator 9 %, finest level 88 %.

## Anti-patterns
- Writing everything in f32 at first made the system stiffer as refinement increased (cancellation noise, κ ∝ (L/h)²). A convergence-order test must be in place before lowering precision.

## Sources
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/par.rs
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/bin/regbench.rs
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/PHASE1_RESULTS.md
- https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/CHANGELOG.md
