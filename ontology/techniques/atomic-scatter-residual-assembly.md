# Accumulate per-element local residuals and Jacobians into global vectors/matrices with Kokkos::atomic_add (`atomic-scatter-residual-assembly`)

- Category: `thread-sync-reduction`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Accumulate per-element local residuals/Jacobians into global vectors/matrices with Kokkos::atomic_add

## Cases

### [idaholab/moose](../../analyses/idaholab__moose.md)

- Evidence: [framework/include/kokkos/base/KokkosResidualObject.h · ::Kokkos::atomic_add](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosResidualObject.h)
- Use in training: Baseline when first porting scatters like grid/contact accumulation; switch to coloring/reduction if contention is high.
- Pitfalls: Atomic contention when hitting the same dof — simple form choosing atomics over graph coloring

