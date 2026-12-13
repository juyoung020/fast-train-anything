# Pick a power-of-two team size from mean cluster size (min one warp, recommended cap) (`team-size-from-avg-work`)

- Category: `registers-occupancy`
- Bottleneck: `low-occupancy`
- Repositories: 1

Also known as: Decide a power-of-two team size from the mean cluster size (at least 1 warp, a recommended upper bound)

## Cases

### [precice/precice](../../analyses/precice__precice.md)

- Evidence: [src/mapping/device/KokkosPUMKernels_Impl.hpp · impl::findTeamSize](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- Use in training: When per-entity work size varies, a block size based on the mean size, with the CPU backend automatic at runtime

```
// If using OpenMP, Kokkos::AUTO works best
// Ensure minimum of one warp for the GPU to avoid partial-warp inefficiency
int maxRecommended = policy.team_size_recommended(functor, Kokkos::ParallelForTag());
```

