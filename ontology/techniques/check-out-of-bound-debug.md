# In debug mode the compiler inserts bounds checks on every global index (`check-out-of-bound-debug`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: In debug mode the compiler inserts range checks on all global indices

## Cases

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/transforms/check_out_of_bound.cpp · CheckOutOfBound](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/check_out_of_bound.cpp)
- Use in training: Catch silent out-of-range writes in GPU kernels at the development stage
- Pitfalls: Slow so debug only

