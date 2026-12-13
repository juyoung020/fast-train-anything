# Strict pivoted-QR numerical rank at 1e-6×max pivot (`rank-revealing-pivot-threshold`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `ill-conditioning`
- Repositories: 1

Also known as: Strictly judge numerical rank in the pivoted QR as 1e-6 x the max pivot

## Cases

### [precice/precice](../../analyses/precice__precice.md)

- Evidence: [src/mapping/device/KokkosPUMKernels_Impl.hpp · do_batched_qr — We use 1e-6 as threshold](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- Use in training: In batched least squares, filter degenerate subproblems with your own rank criterion to prevent NaN propagation
- Pitfalls: The library's default criterion (10·max_diag·eps) is stated to be unstable

