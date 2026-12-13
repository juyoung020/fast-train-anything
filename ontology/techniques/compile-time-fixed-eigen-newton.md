# Stack-resident fixed-size Eigen Newton loop with dimension N fixed by template (zero heap allocation) (`compile-time-fixed-eigen-newton`)

- Category: `memory-layout`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: A stack-resident Eigen fixed-size Newton loop with the compile-time dimension N fixed by template (zero heap allocation)

## Cases

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- Evidence: [Aetherion/ODE/RKMK/Core/Newton.h · NewtonSolve](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Core/StageResidualIRKProductSE3.h · StageResidualIRK_ProductSE3](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/StageResidualIRKProductSE3.h)
- Use in training: In small fixed-dimension physics, filter and trim solvers, remove dynamic allocation and pointer indirection to raise cache locality and SIMD vectorization.
- Pitfalls: RadauIIA_RKMK_ProductSE3::step creates sol as a dynamic Eigen::VectorXd, so some sections take the dynamic path instead of the fixed-size overload
- Pitfalls: The CppAD Forward/Jacobian API itself returns std::vector, so heap traffic at the AD call boundary remains

```
using VecN = Eigen::Matrix<double, N, 1>;
using MatN = Eigen::Matrix<double, N, N>;
return detail::newton_loop<VecN, MatN>(std::forward<Eval>(eval), x, opt, [](int) { return VecN{}; });
```

