# Bitwise comparison of two runs (`bit-determinism-test`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 6

Also known as: Bitwise-identical reproduction when restarting from any checkpoint / CPU single-thread backend as bitwise reference; GPU uses tolerance gate / Check that residuals before and after simplification are bit-identical on real models (DFN etc.) with random-input sweeps / Compute twice in the same process with the fast path on and off and compare dtype, shape, NaN positions, bytes and even NaN sign bits (assert_bits_equal) / PerformanceTest prints a hash of final positions/rotations, checks match with -validate_hash, records/compares per-step state with -rs/-vs (cross-platform) / Two runs on the same device are bit-identical

## Cases

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- Evidence: [docs/design/execution.md · ## Determinism](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- Use in training: For RL env regression tests, run a CPU single-thread build twice and compare bitwise; check GPU only against tolerance
- Pitfalls: Float atomic ordering in mujoco-warp contact solving is racy, so 1 ULP differences in GPU contact sims grow chaotically
- Pitfalls: PX4 multithreaded work-queue ordering makes real PX4 SITL not bitwise reproducible → replaced by open-loop replay of recorded actuator streams

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- Evidence: [Docs/PerformanceTest.md · -validate_hash / -rs / -vs](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Docs/PerformanceTest.md)
- Use in training: CI-verify multithreaded sim determinism via hashes

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [tests/utils.py · assert_bits_equal](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/tests/utils.py), [tests/test_trace_plan.py · two-kernel bit comparison, kernel-selection check](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/tests/test_trace_plan.py)
- Use in training: Make kernel-optimization regression tests bit-identical instead of tolerance-based
- Pitfalls: Compiled code can change NaN sign bits, so ignore_nan_sign=True is allowed only with a rationale
- Pitfalls: Because addition and multiplication are non-associative, the fast path must keep the same operation order as the generic code, and x**2 is x*x for arrays and pow (scalar rules) for scalars

```
A result that is only close is not equal.
Do not change a test to accept a difference.
```

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs · CompiledModel::new simplification bit-identity](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs), [packages/pybamm-rust/pybamm-core/tests/proptest_tangent_fd.rs · AD vs finite-difference property test](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/proptest_tangent_fd.rs)
- Use in training: Compare code-generation and rewrite optimizations against the original evaluation bit for bit, and AD against finite differences with property tests

```
//! CompiledModel::new simplifies the rhs before compiling it; on real models that must move
//! no bits against a direct evaluation of the unsimplified DAG.
```

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2204.02311 · Bitwise determinism](https://arxiv.org/abs/2204.02311)
- Use in training: A prerequisite for debugging and SDC identification

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [docs/manual/fluid/gpu.md · the_les_kernels_are_deterministic_on_their_device](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- Use in training: Compare two runs to check that GPU environment kernels do not depend on atomic-sum order.

