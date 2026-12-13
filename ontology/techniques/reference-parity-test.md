# Field-by-field comparison with a reference implementation (`reference-parity-test`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 17

Also known as: CI comparison against reference implementations with small fixtures per engine / Check SysML v2 optimization results against the pure-Python reference (SBArchOpt GNC) / Compare against a 60-second trajectory CSV generated with JSBSim and committed / Compare backends with test_data_set_* inputs and expected outputs (.pb/.npz) per model / Compare logits, loss, and 10-step losses against state saved by the PyTorch reference (train_gpt2.py) / Compare the GPU f32 backend with the CPU f64 reference across all collisions and both layouts / Copy the full JSBSim state (incl. AB integrator history, FLCS delay buffers, tanks) then compare all intermediates frame by frame / Each module's *_test.py runs field-wise assert_allclose against CPU mujoco.mj_step/mj_forward / Element-wise comparison of trajectories, control and next state between the batched and sequential versions / Full equivalence verification of 58 continuous and discrete signals between the reference backend (MATLAB) and the fast execution backend (Simulink) / Iteratively improve by comparing the reimplementation against the original into a mismatch list (Study -> Build -> Check -> Ready) / Pin AVL 3.52 reference output JSON (avl_reference.json) in the repo to cross-check VLM, trim and eigenmode consistency in every CI run without external binaries / Same-task benchmarks in several languages (Octave, NumPy, Torch, Julia) + regex metrics to enforce result identity / Save a reference baseband npz and review by the amount of numerical change / Save generated-C output and Keras/ONNX output as hex floats and compare relative error (128 eps) / Solve the same problem with the dense path and the OCP structure path and compare the whole iteration sequence (mu, primal and dual variables) / Use a test that bit-compares the fused dequantization GEMM against 'materialize weights as bf16 and then dense GEMM' as the ground-truth criterion

## Cases

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [c/deepseek_v4_tiny/ref.json · tiny fixture reference](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/deepseek_v4_tiny/ref.json)
- Use in training: For custom-kernel policy inference, keep CI comparing against a reference with small model fixtures.

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [tests/test_avl_verification.py · test_verification_aircraft_derivatives_match_avl](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/tests/test_avl_verification.py), [docs/avl-verification.md · Verification against AVL](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/docs/avl-verification.md)
- Use in training: Offline CI automatically ensures ported/optimized physics solvers match a reference solver (AVL, etc.) within tolerance at the trim, stability-derivative and dynamic-eigenmode level.
- Pitfalls: Default option changes in the reference program (AVL 3.51+, trailing-leg forces) or near-wake discretization differences inflate comparison error, so document comparison conditions and tolerance rationale

```
reference = avl_cases.load_reference()
for name, tol in (("CLa", 0.01), ("Cma", 0.03), ("CLq", 0.01), ("Cmq", 0.01), ("CDa", 0.02)):
    _rel(d[name], a[name], tol, name)
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/forward_test.py · ForwardTest](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward_test.py)
- Use in training: Ground truth for the GPU port

### [jbussemaker/GNC-SysML-v2-Demo](../../analyses/jbussemaker__GNC-SysML-v2-Demo.md)

- Evidence: [reference_optimization.py · optimize_reference](https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/reference_optimization.py), [results/optimization_50_20/gnc_optimized.csv · optimization results](https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/results/optimization_50_20/gnc_optimized.csv)
- Use in training: Validate envs/evaluators reimplemented in a modeling tool by whether they yield the same optimization results as the reference

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fdm_verify.py · fdm_verify](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fdm_verify.py), [docs/verification.md · 2. Method](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/docs/verification.md)
- Effect: claim: Zero control-surface error; kernel column matches torch column to displayed digits; source: docs/verification.md; conditions: 13 inputs x 4 flight conditions, float64
- Use in training: Validate sim ports not by trajectories but by copying reference state and comparing one-step intermediates.
- Pitfalls: Trajectory error is not a fidelity check: a bug fix cut 1-frame error 300-2,000x but 60 s trajectory error only 20%
- Pitfalls: Misaligning force and state rows by one makes an exact FCS look 1e-3 wrong

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [test_gpt2.cu · main (gpt2_124M_debug_state.bin)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/test_gpt2.cu)
- Use in training: For hand-written kernel training, run a few-step loss comparison against a framework reference in CI.

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- Evidence: [unittest/dense/dense_vs_ocp_regression_test.cpp · TEST(DenseVsOcpRegression, IterationSequenceMatches)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/unittest/dense/dense_vs_ocp_regression_test.cpp)
- Use in training: Compare the structure-specialized fast solve against the generic dense solve at every iteration to prevent regressions

```
ASSERT_EQ(dense_nlp->log.size(), ocp_nlp->log.size())
EXPECT_NEAR(d.mu, o.mu, kTol) << "iter " << k << ": mu";
```

### [modular/modular](../../analyses/modular__modular.md)

- Evidence: [max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md · Correctness anchor](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md)
- Use in training: If an optimized kernel aims for bit-identity with the existing verified path, there is no separate tolerance debate

### [onera/acetone](../../analyses/onera__acetone.md)

- Evidence: [src/acetone_nnet/cli/compare.py · compare_floats (epsilon=128*sys.float_info.epsilon, float.fromhex)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/cli/compare.py)
- Use in training: Comparing ported and generated inference/sim code against the original with hex floats allows ulp-level comparison without output-format error
- Pitfalls: Decimal output mixes in rounding error, so save with float.hex (the code does so)

### [onnx/models](../../analyses/onnx__models.md)

- Evidence: [README.md · Usage - Test data starter code](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md)
- Use in training: When exporting a trained policy to ONNX and similar, compare against the original framework output on a fixed input set to catch export errors.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/capture_reference.py · --out before.npz / --compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/capture_reference.py), [benchmarks/baseline/cpu_reference.npz · cpu_reference.npz / cpu_reference_after.npz](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/cpu_reference.npz)
- Use in training: Save fixed-scene outputs before and after sim changes -> review numerically where and how much changed
- Pitfalls: Intentional result changes (bug fixes) are designed to be reviewed in a change-amount table rather than a failing-assert dummy

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- Evidence: [benchmarks/README.md · run_suite.py (parity checks)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/benchmarks/README.md), [benchmarks/.harness/suite.json · (parity regex)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/benchmarks/.harness/suite.json)
- Use in training: Bundle result-identity checks with benchmarks of ported sims to exclude versions that are fast but wrong
- Pitfalls: Falls back to cargo run if the runmat binary is absent (risk of mixing in compile time, README warning)

### [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md)

- Evidence: [compareC172sNonlinearAutopilotBackends.m · compareC172sNonlinearAutopilotBackends](https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/compareC172sNonlinearAutopilotBackends.m)
- Effect: claim: 58-signal max absolute error 4.55e-13 to 5.00e-12 (tolerance 3.0e-7), Simulink 15.7x speedup verified together with 100% match of discrete signals; source: README.md; conditions: MATLAB vs Simulink fixed-step RK4 (dt=0.010 s)
- Use in training: When porting from a slow reference physics model to a fast C++/GPU/compiled backend, gate on both continuous-state tolerance and bit/exact match of discrete modes and events.
- Pitfalls: If the two backends' time grids, discrete-state transition order or delay-buffer initialization are off even slightly, the exact-match condition of discrete signals fails immediately

```
absoluteError = abs(reference-executable);
comparison.discreteSignalsExact = isequal(reference(:,44:50), ...
    executable(:,44:50)) && isequal(reference(:,55:56), ...
    executable(:,55:56));
comparison.pass = comparison.maximumAbsoluteError <= tolerance && ...
    comparison.discreteSignalsExact;
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- Evidence: [tests/test_batched_sims.py · test_batched_operators](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/tests/test_batched_sims.py)
- Use in training: Keep a test that compares one-step results from the same input between a batched/GPU-ported environment and the original single environment
- Pitfalls: Tolerance is loose at 5e-2 (rotor speed 1). The integrators themselves differ (solve_ivp RK45 vs torchdiffeq)

```
assert np.all(np.abs(batch_next_state[key][j].cpu().numpy() - seq_next_state[key]) < 5e-2)
```

### [storytold/craft-anything](../../analyses/storytold__craft-anything.md)

- Evidence: [README.md · How it works (3. Check: compare the build with the original)](https://github.com/storytold/craft-anything/blob/58695f1c9a997a02d49876fd9d678fa9d565cd59/README.md)
- Use in training: Inferred: a reference for a structure that, when porting a simulator to another language or GPU, auto-generates a mismatch list against the original and narrows it in an agent loop.

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm-gpu/tests/verification.rs · every case against the CPU](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/tests/verification.rs), [crates/lbm/src/backend.rs · The CPU result is the reference](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/backend.rs)
- Use in training: For GPU environment ports, a CI per-field tolerance comparison against the CPU reference from the same initial state.
- Pitfalls: The NVIDIA GB10 driver (580.159) miscompiled the c_q conditional loop -> neighbors are spelled out explicitly as +-x, +-y, +-z.

### [viccuad/avian_fdm](../../analyses/viccuad__avian_fdm.md)

- Evidence: [avian_fdm_j3cub_jsbsim/tests/jsbsim_comparison.rs · jsbsim_j3cub_comparison](https://github.com/viccuad/avian_fdm/blob/be5cd30eacc7de1976fc33e9c679df259b845c45/avian_fdm_j3cub_jsbsim/tests/jsbsim_comparison.rs)
- Use in training: Continuously compare a new fast FDM implementation against a reference-simulator trajectory fixture.
- Pitfalls: Only the angle-of-attack target is enforced now, altitude and TAS tolerances are deferred until calibration (test output)

```
const REFERENCE_CSV: &str = include_str!("fixtures/jsbsim_j3cub_60s.csv");
```

