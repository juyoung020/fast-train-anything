# Generate constants, tables, and kernels from model data (`codegen-from-model`)

- Category: `codegen`
- Bottleneck: `algorithmic-complexity`, `correctness-risk`, `developer-time`, `instruction-throughput`, `memory-capacity`, `python-overhead`, `register-pressure`, `wallclock-eval-cost`
- Repositories: 17

Also known as: Auto-generate type code from OpenAPI specs + sync check / CasADi symbolic model -> C (cost, gradient, constraints) -> Rust solver crate + Python/TCP interface generation / Convert the airframe XML config into a C / Generate ArduPilot custom controller code from Simulink models / Generate C code from symbolic equations of motion + compile a Cython wrapper (boundscheck/wraparound off) / Generate C headers (__constant__ double tables) from the JSBSim XML aircraft model and include them in the CUDA kernel / Generate C source for calc/calcDiff with CppADCodeGen, then compile into a GCC/Clang shared library / Generate C++ API and Python bindings from YAML specs (model, integrator, projectile) / Generate CUDA source from the torch module's coefficient tables and constants (numbers live in one place), exact literals per dtype / Generate LUT kernel headers with tile constants (BM, BK) baked in per model matrix shape, plus a config ini / Generate a Function as dependency-free C code (fixed work-array size, avoid_stack and casadi_real type selectable) / Generate a Simulink model as an Embedded Coder shared library (DLL) and call it from Python / Generate dynamics/cost derivative C code with CasADi + problem-specific solver and Makefile via tera templates / Generate layer-specialized C code from a TFLite model (functions with fixed kernel size, stride and channels) / JAX vector field -> scalar C + Jacobian; kernels generated from a single-source coefficient tableau / SymPy symbolic expressions -> CSE -> numpy function code generation / Symbolic derivation of equations of motion (quaternion kinematics) -> CSE-generated code

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/_codegen.py · @TABLEAU@, @FIELD@ substitution](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_codegen.py), [gradsolve/cuda/_scalar_ir.py · scalar IR](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_scalar_ir.py), [gradsolve/cuda/_scalar_ad.py · scalar AD](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/_scalar_ad.py), [gradsolve/warp/jax_field.py · register_jax_field](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/warp/jax_field.py)
- Use in training: Define rewards/dynamics once in JAX and generate CUDA kernels from them to avoid hand-porting errors.

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- Evidence: [tensoraerospace/aerospacemodel/simulinkModel/f16/f16_model_ert_shrlib_rtw/f16_model.c · f16_model_step](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/simulinkModel/f16/f16_model_ert_shrlib_rtw/f16_model.c), [tensoraerospace/aerospacemodel/utils/rtwtypes.py · rtwtypes](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/utils/rtwtypes.py)
- Use in training: Generate an existing Simulink vehicle model as C code and reuse it as the step function of a Python environment (saves reimplementation cost).
- Pitfalls: The win64 DLL is committed to the repo, so platform-dependent. Inferred: a ctypes call boundary at every step prevents batching

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- Evidence: [codegen/__main__.py · main](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/codegen/__main__.py), [codegen/specs/integrators/rk45.yml · rk45 spec](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/codegen/specs/integrators/rk45.yml)
- Use in training: When there are many model/integrator combinations, generate template instances and bindings from specs to remove hand-written code duplication.

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [interfaces/acados_template/acados_template/c_templates_tera · *.in.c templates](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/interfaces/acados_template/acados_template/c_templates_tera)
- Use in training: Generate fixed-size per-model C code and call MPC from training loops or embedded targets.
- Pitfalls: check_code_reuse_possible: json comparison can skip regeneration and rebuild (batch solver docstring)

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- Evidence: [python/opengen/templates/icasadi/icasadi_lib.rs · icasadi template](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/python/opengen/templates/icasadi/icasadi_lib.rs), [python/opengen/templates/python/python_bindings.rs · PyO3 bindings template](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/python/opengen/templates/python/python_bindings.rs)
- Use in training: Generate small optimizations called repeatedly inside the training loop (safety filter, MPC) as Rust modules called from Python.
- Pitfalls: Parameters are runtime inputs, so changing their values needs no recompilation (README).

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/code_generator.cpp · CodeGenerator (avoid_stack, casadi_real, with_mem, unroll_args)](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/code_generator.cpp), [casadi/core/sx_function.cpp · SXFunction::codegen_body (g.reserve_work(worksize_))](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- Use in training: Extract C/CUDA source from symbolic models and use it as generated kernels without hand porting (casadi_real as float).

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/gen/gen_c_fdm.py · f16_gen.cuh generation](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/gen/gen_c_fdm.py)
- Use in training: When the flight model changes, rerun the generator to update the GPU sim without hand porting.
- Pitfalls: generated output verified against host C with 0 ft difference

### [iff-gsc/LADAC](../../analyses/iff-gsc__LADAC.md)

- Evidence: [interfaces/ArduPilot_custom_controller · ArduPilot code generation interface](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/interfaces/ArduPilot_custom_controller)
- Use in training: Port controllers developed in sim to real firmware via codegen, cutting sim-to-real transfer time.

### [interuss/uas_standards](../../analyses/interuss__uas_standards.md)

- Evidence: [Makefile · apis / lint (./tools/verify_sync.sh)](https://github.com/interuss/uas_standards/blob/15c05ba878efe76b7d47225fc7d673a9effb70f7/Makefile), [src/uas_standards/astm/f3411/v22a/api.py · # This file is autogenerated; do not modify manually!](https://github.com/interuss/uas_standards/blob/15c05ba878efe76b7d47225fc7d673a9effb70f7/src/uas_standards/astm/f3411/v22a/api.py)
- Use in training: Generate observation/action schemas from a single spec and verify generated code sync in CI

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · lit / arr / _aero_code / core_source](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Use in training: Keep the reference implementation's (Python) tables and constants as the single source of truth and generate kernel source, eliminating porting errors and duplicate maintenance.
- Pitfalls: float32 constants must be written as the float32-rounded value with 9 digits to match torch's constant downcast

```
def lit(x: float, dbl: bool) -> str:
    """For float32, the float32-rounded value with 9 digits (string -> float gives the same value),
    for float64, repr."""
```

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- Evidence: [include/crocoddyl/core/codegen/action.hxx · ActionModelCodeGenTpl (ad_calc_, ad_calcDiff_, compileLib, GccCompiler/ClangCompiler)](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/codegen/action.hxx)
- Use in training: If reward/dynamics derivatives are hotspots, dump the AD tape to C and replace with a compiled function.
- Pitfalls: Compile cost at model creation (compileLib). Parameters are passed at runtime via np/updateParams to avoid recompiling.

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- Evidence: [utils/codegen_tl1.py · gen_tbl_impl](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/utils/codegen_tl1.py), [preset_kernels/bitnet_b1_58-3B/kernel_config_tl1.ini · config](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/preset_kernels/bitnet_b1_58-3B/kernel_config_tl1.ini)
- Use in training: For fixed-structure policy networks, generate kernels with constants baked in per layer shape

```
#define BM3200_8640 160
#define BBK3200_8640 64
inline void tbl_impl_3200_8640(int32_t* c, int8_t* lut, uint8_t* a) {
```

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- Evidence: [code_generator/CodeGenerator.py · CodeGenerator](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/CodeGenerator.py), [code_generator/OpGenerator.py · OpGenerator](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/OpGenerator.py)
- Use in training: For fixed policy structures, remove interpreter overhead by code generation with shape constants baked in
- Pitfalls: Flash (code) size grows with the number of specialized functions - profileResult reports flash too

### [nasa/simupy-flight](../../analyses/nasa__simupy-flight.md)

- Evidence: [simupy_flight/kinematics.py · kinematics_state_function](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/kinematics.py), [derivation/direct_eom.ipynb · derivation notebook](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/derivation/direct_eom.ipynb)
- Use in training: Do not transcribe flight equations of motion by hand - generate them from the symbolic derivation (switching to a CUDA printer generates kernels)
- Pitfalls: At zero speed the generated code divides by 0 (RuntimeWarning) - handled by the caller (README)

```
x5 = q_0**2; x6 = q_1**2; x7 = q_2**2; x8 = q_3**2
x9 = 1/(x5 + x6 + x7 + x8)
```

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- Evidence: [sw/tools/generators/gen_airframe.ml · define_integer / define_out](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/tools/generators/gen_airframe.ml), [sw/tools/generators/gen_modules.ml · module periodic call code generation](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/tools/generators/gen_modules.ml)
- Use in training: Bake environment parameters in as compile-time constants of a generated header instead of runtime reads to get constant folding and branch removal
- Pitfalls: The generator exits 1 on unit-conversion failure (build-time validation)

### [pydy/pydy](../../analyses/pydy__pydy.md)

- Evidence: [pydy/codegen/cython_code.py · CythonMatrixGenerator (pyx/setup.py template, @cython.boundscheck(False))](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/cython_code.py), [pydy/codegen/c_code.py · CMatrixGenerator](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/c_code.py), [pydy/codegen/ode_function_generators.py · CythonODEFunctionGenerator, LambdifyODEFunctionGenerator, SymjitODEFunctionGenerator](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py)
- Use in training: Derive robot and multibody environment dynamics symbolically and export to C code so the step function runs without Python (the same approach extends to CUDA generation).
- Pitfalls: The generated C function requires C-contiguous arrays - if solve_ivp passes a Fortran array, it is copied with force_c_contiguous (performance loss, comment)
- Pitfalls: As the link count grows, symbolic derivation and compile time explode (the benchmark times derivation and codegen separately)

```
@cython.boundscheck(False)
@cython.wraparound(False)
def eval({python_args}):
    evaluate({c_args})
```

### [simupy/simupy](../../analyses/simupy__simupy.md)

- Evidence: [simupy/codegen.py · process_funcs_to_print (sp.cse) / ModuleNumPyPrinter](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/codegen.py), [simupy/systems/symbolic.py · DEFAULT_CODE_GENERATOR = lambdify_with_vector_args](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py)
- Use in training: Define equations of motion and reward expressions symbolically and generate common-subexpression-eliminated code to remove hand-porting errors and duplicate computation
- Pitfalls: The generated code is also a scalar Python function - per-call Python overhead remains (not batched or jit)

```
cse_out = sp.cse(funcs_to_print_dict['sym_expr'], order='none')
cse_subs = {k:v for k,v in cse_out[0]}
funcs_to_print_dict['extra_assignments'].update(cse_subs)
```

