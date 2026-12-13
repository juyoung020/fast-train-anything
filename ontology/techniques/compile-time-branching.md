# Remove config branches via templates and static args (`compile-time-branching`)

- Category: `divergence`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`, `developer-time`, `instruction-throughput`, `python-overhead`, `recompilation`, `register-pressure`
- Repositories: 13

Also known as: @generated getproperty resolves submodel/parameter access at compile time / Bake RigidConfig fields into kernels via qd.static to remove branches on friction type, island structure and batching / Compile one loop nest into two kernels (default/full) with per_ray and newton constant flags - even unused code in the loop makes it 5-7% slower / Compile-time dispatch of joint types with boost::variant + a fusion visitor / Fix control mode and integrator choice at trace time via a snapshot tuple of pipeline functions / Fix registers and branching with __launch_bounds__ (block, min blocks/SM) and template kernels (separate PGS/TGS) / Fix serial/parallel paths by type with Val(true/false) / Remove branches by lifting even length, variable B/C, complex numbers and presence of z into template instances with BOOL_SWITCH / Select controller type at compile time via the SELECTED_CONTROLLER macro / Specialize shaders per feature branch with WGSL pipeline override constants / Statically specialize the IP algorithm with the problem type (OCP/dense/graph/resto) as a template argument / Take cone_type, ls_iterations, fuse_jv, block_dim as kernel factory args to remove branches and unroll loops / solve_contacts::<USE_BIAS> const generic removes the bias branch

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/data.py · RigidConfig](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py), [genesis/engine/solvers/rigid/constraint/solver.py · _func_add_contact_row (qd.static(rigid_config.enable_torsional_friction))](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- Use in training: Bake scene properties fixed during training (single island, friction model) as constants to remove loops and branches
- Pitfalls: compiles per config combo → mitigated by fastcache=True disk cache

```
if qd.static(rigid_config.is_single_island):
    n_dofs = constraint_state.nt_H.shape[1]   # constant known to the compiler → fixed loop count
```

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · markActiveSlabPGS __launch_bounds__(SOLVE_BLOCK_PARTITION, 8)](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu), [physx/source/gpucommon/src/CUDA/radixSortImpl.cu · __launch_bounds__(RADIX_SORT, 1)](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/src/CUDA/radixSortImpl.cu)
- Use in training: Tell the compiler the target occupancy per kernel with launch_bounds
- Pitfalls: __launch_bounds__ in solveBlockPartition is commented out - a trace that the register limit was actually slower (inferred)

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- Evidence: [src/solve.jl · get_fvm_parameters](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl)
- Use in training: Lift configuration branches into type/template arguments to remove branches inside hot loops.

```
function get_fvm_parameters(prob, parallel::Val{B}) where {B}
```

### [andrealaffly/ACSL-flightstack](../../analyses/andrealaffly__ACSL-flightstack.md)

- Evidence: [src/control/control_callback.cpp · #if (SELECTED_CONTROLLER == __HYBRID_TWO_LAYER_MRAC__)](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/control_callback.cpp), [include/flightstack/control/control.hpp · ControlType](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/include/flightstack/control/control.hpp)
- Use in training: Remove runtime branches and virtual calls in real-time loops by resolving config branches with templates/macros.
- Pitfalls: An if constexpr alternative is commented out; since it is a macro, changing controllers requires a rebuild

```
#if (SELECTED_CONTROLLER == __HYBRID_TWO_LAYER_MRAC__)
  control_->postIntegrationAlgorithm(this->time_current_.load());
#endif
```

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/dynamics/solver/plugin.rs · fn solve_contacts<const USE_BIAS: bool>](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- Use in training: Fix per-phase flags as template arguments to remove inner-loop branches

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightCore/src/modeling.jl · Base.getproperty (@generated)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl)
- Use in training: Move dynamic name lookup into type parameters for zero-cost hierarchical model access
- Pitfalls: All update methods must return nothing for type stability (noted in comments)

```
@generated function Base.getproperty(mdl::Model{D, Y, U, X, S, P, B}, ::Val{Property}) where {...}
    if Property ∈ fieldnames(Model)
        return :(getfield(mdl, $(QuoteNode(Property))))
    elseif Property ∈ fieldnames(B)
        return :(getfield(getfield(mdl, :submodels), $(QuoteNode(Property))))
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/solver.py · _solve_megakernel (@cache_kernel factory)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- Use in training: Bake fixed scene properties in as constants
- Pitfalls: Kernel compiled per combination

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/sim/sim.py · build_step_fn (pipeline snapshot comment) / step_pipeline (append_fn)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py), [crazyflow/sim/pipeline.py · append_fn](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/pipeline.py)
- Use in training: Assemble env config branches in Python as a function list so no branches remain inside the kernel.
- Pitfalls: Pipeline must be rebuilt when config changes (docstring)

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- Evidence: [include/fatrop/ip_algorithm/ip_algorithm.hxx · IpAlgorithm<ProblemType>](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/include/fatrop/ip_algorithm/ip_algorithm.hxx), [src/ocp/instantiate.cpp · explicit instantiation](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/instantiate.cpp)
- Use in training: Statically dispatch one algorithm codebase to a linear-algebra backend per problem structure

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/backend/numpy_backend/_trace_kernel.py · trace_basic_plan / trace_plan](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py), [docs/developers_guide/performance_internals.rst · Two kernels](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/docs/developers_guide/performance_internals.rst)
- Effect: claim: Before separating the default kernel the Cooke triplet trace was 5-7% slower (due to code that does not run); source: docs/developers_guide/performance_internals.rst; conditions: 30000/200000 rays, single wavelength
- Use in training: Take rare features (faults, collisions, special modes) out of the default kernel entirely with specialization flags
- Pitfalls: Changing the loop nest can change LLVM vectorization, so put new stages behind a flag or in a separate function and check with the performance gate

```
Numba removes the branches that the constants do not take before it compiles a kernel,
so trace_basic_plan has no code for per-ray values and for the Newton-Raphson iteration.
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/algorithm/aba.hxx · AbaWorldConventionForwardStep1::algo](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/aba.hxx), [include/pinocchio/src/multibody/visitor/joint-unary-visitor.hxx · JointUnaryVisitorBase](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/multibody/visitor/joint-unary-visitor.hxx)
- Use in training: Resolving per-entity (robot, joint) branches by template specialization instead of runtime if removes branch and virtual-call cost in the step loop
- Pitfalls: As joint kinds grow, variant instantiation increases compile time and binary size (inferred)

```
struct AbaWorldConventionForwardStep1
: public fusion::JointUnaryVisitorBase<AbaWorldConventionForwardStep1<...>>
template<typename JointModel>
static void algo(const JointModelBase<JointModel> & jmodel, ...)
{ jmodel.calc(jdata.derived(), q.derived(), v.derived()); ... }
```

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- Evidence: [csrc/selective_scan/static_switch.h · BOOL_SWITCH](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/static_switch.h)
- Use in training: Lift run-time flags to template bools to remove hot-loop branches
- Pitfalls: Combination explosion increases compile time and binary size (.cu split per dtype)

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm-gpu/src/lbm.wgsl · override AA_MODE / REGULARIZED / MRT / SMAGORINSKY / WG ...](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl)
- Use in training: Compile environment variants (turbulence model on/off, etc.) as specialization constants instead of runtime ifs to keep kernels light.
- Pitfalls: Metal compiles pipeline creation lazily so the cost moves to the first dispatch (the throughput test prints creation time separately).

