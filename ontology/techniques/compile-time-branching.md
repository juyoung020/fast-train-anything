# 한 루프 중첩을 per_ray·newton 상수 플래그로 두 커널(기본/전체)로 컴파일 — 안 쓰는 코드도 루프에 있으면 5~7% 느려짐 (`compile-time-branching`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`, `branch-divergence`, `developer-time`, `instruction-throughput`, `python-overhead`, `recompilation`, `register-pressure`
- 사용 저장소: 13개

다른 이름: @generated getproperty 로 하위 모델·파라미터 접근을 컴파일 시 해석 / BOOL_SWITCH 로 짝수 길이·가변 B/C·복소수·z 유무를 템플릿 인스턴스로 분기 제거 / RigidConfig 필드를 qd.static으로 커널에 박아 마찰 종류·섬 구조·배치 여부 분기를 제거 / Val(true/false) 로 직렬/병렬 경로를 타입으로 고정 / WGSL pipeline override 상수로 기능별 분기를 셰이더 특수화 / __launch_bounds__(블록, 최소 블록/SM)와 템플릿 커널(PGS/TGS 별도)로 레지스터·분기 고정 / cone_type·ls_iterations·fuse_jv·block_dim 을 커널 팩토리 인자로 받아 분기 제거·루프 언롤 / solve_contacts::<USE_BIAS> const 제네릭으로 바이어스 유무 분기 제거 / 관절 타입을 boost::variant + fusion visitor로 컴파일 시점 디스패치 / 문제 유형(OCP/dense/graph/resto)을 템플릿 인자로 IP 알고리즘을 정적 특수화 / 제어 모드·적분기 선택을 파이프라인 함수 튜플 스냅샷으로 trace 시점 고정 / 제어기 종류를 SELECTED_CONTROLLER 매크로로 컴파일 시간에 선택 / 한 루프 중첩을 per_ray·newton 상수 플래그로 두 커널(기본/전체)로 컴파일 — 안 쓰는 코드도 루프에 있으면 5~7% 느려짐

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/data.py · RigidConfig](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py), [genesis/engine/solvers/rigid/constraint/solver.py · _func_add_contact_row (qd.static(rigid_config.enable_torsional_friction))](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- 학습에 쓰는 법: 학습 동안 바뀌지 않는 장면 속성(섬 1개, 마찰 모델)을 상수로 넣어 루프·분기 제거
- 함정: 설정 조합마다 컴파일 → fastcache=True 디스크 캐시로 보완

```
if qd.static(rigid_config.is_single_island):
    n_dofs = constraint_state.nt_H.shape[1]   # 컴파일러가 아는 상수 → 루프 횟수 고정
```

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · markActiveSlabPGS __launch_bounds__(SOLVE_BLOCK_PARTITION, 8)](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu), [physx/source/gpucommon/src/CUDA/radixSortImpl.cu · __launch_bounds__(RADIX_SORT, 1)](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/src/CUDA/radixSortImpl.cu)
- 학습에 쓰는 법: 커널마다 목표 occupancy를 launch_bounds로 컴파일러에 알림
- 함정: solveBlockPartition 의 __launch_bounds__ 는 주석 처리돼 있음 — 레지스터 제한이 오히려 느렸던 흔적(추정)

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- 근거: [src/solve.jl · get_fvm_parameters](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl)
- 학습에 쓰는 법: 설정 분기를 타입/템플릿 인자로 올려 핫루프 안 분기를 없앤다.

```
function get_fvm_parameters(prob, parallel::Val{B}) where {B}
```

### [andrealaffly/ACSL-flightstack](../../analyses/andrealaffly__ACSL-flightstack.md)

- 근거: [src/control/control_callback.cpp · #if (SELECTED_CONTROLLER == __HYBRID_TWO_LAYER_MRAC__)](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/src/control/control_callback.cpp), [include/flightstack/control/control.hpp · ControlType](https://github.com/andrealaffly/ACSL-flightstack/blob/8e90bea79aaec3d81aa659b01833116d90f6193d/include/flightstack/control/control.hpp)
- 학습에 쓰는 법: 실시간 루프에서 설정 분기를 템플릿/매크로로 없애 런타임 분기·가상 호출을 제거.
- 함정: if constexpr 대안이 주석 처리돼 있음 — 매크로라 제어기 바꿀 때 재빌드

```
#if (SELECTED_CONTROLLER == __HYBRID_TWO_LAYER_MRAC__)
  control_->postIntegrationAlgorithm(this->time_current_.load());
#endif
```

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- 근거: [src/dynamics/solver/plugin.rs · fn solve_contacts<const USE_BIAS: bool>](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- 학습에 쓰는 법: 단계별 플래그를 템플릿 인자로 고정해 내부 루프 분기 제거

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- 근거: [lib/FlightCore/src/modeling.jl · Base.getproperty (@generated)](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightCore/src/modeling.jl)
- 학습에 쓰는 법: 동적 이름 조회를 타입 파라미터로 옮겨 계층 모델 접근 비용을 0 으로 만든다
- 함정: 모든 갱신 메서드가 nothing 을 반환해야 타입 안정(주석 명시)

```
@generated function Base.getproperty(mdl::Model{D, Y, U, X, S, P, B}, ::Val{Property}) where {...}
    if Property ∈ fieldnames(Model)
        return :(getfield(mdl, $(QuoteNode(Property))))
    elseif Property ∈ fieldnames(B)
        return :(getfield(getfield(mdl, :submodels), $(QuoteNode(Property))))
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · _solve_megakernel (@cache_kernel factory)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: 장면 고정 속성을 상수로 박기
- 함정: 조합마다 커널 컴파일

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/sim/sim.py · build_step_fn (pipeline 스냅샷 주석) / step_pipeline (append_fn)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py), [crazyflow/sim/pipeline.py · append_fn](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/pipeline.py)
- 학습에 쓰는 법: 환경 설정 분기는 파이썬에서 함수 목록으로 조립해 커널 안에 분기를 남기지 않는다.
- 함정: 설정이 바뀌면 파이프라인 재구성 필요(docstring)

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [include/fatrop/ip_algorithm/ip_algorithm.hxx · IpAlgorithm<ProblemType>](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/include/fatrop/ip_algorithm/ip_algorithm.hxx), [src/ocp/instantiate.cpp · 명시적 인스턴스화](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/instantiate.cpp)
- 학습에 쓰는 법: 하나의 알고리즘 코드를 문제 구조별 선형대수 백엔드로 정적 디스패치

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/backend/numpy_backend/_trace_kernel.py · trace_basic_plan / trace_plan](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/backend/numpy_backend/_trace_kernel.py), [docs/developers_guide/performance_internals.rst · Two kernels](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/docs/developers_guide/performance_internals.rst)
- 효과: claim: 기본 커널 분리 전 Cooke triplet 추적 5~7% 느림(실행 안 되는 코드 때문); source: docs/developers_guide/performance_internals.rst; conditions: 30000/200000 광선, 단일 파장
- 학습에 쓰는 법: 드문 기능(고장·충돌·특수 모드)은 특수화 플래그로 기본 커널에서 코드 자체를 빼기
- 함정: 루프 중첩 변경이 LLVM 벡터화를 바꿀 수 있어 새 단계는 플래그 뒤나 별도 함수로, 성능 게이트로 확인

```
Numba removes the branches that the constants do not take before it compiles a kernel,
so trace_basic_plan has no code for per-ray values and for the Newton-Raphson iteration.
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/aba.hxx · AbaWorldConventionForwardStep1::algo](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/aba.hxx), [include/pinocchio/src/multibody/visitor/joint-unary-visitor.hxx · JointUnaryVisitorBase](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/multibody/visitor/joint-unary-visitor.hxx)
- 학습에 쓰는 법: 개체(로봇·관절)별 분기를 런타임 if가 아니라 템플릿 특수화로 풀면 스텝 루프의 분기·가상호출 비용이 사라진다
- 함정: 관절 종류가 늘수록 variant 인스턴스화로 컴파일 시간·바이너리 크기가 커진다(추정)

```
struct AbaWorldConventionForwardStep1
: public fusion::JointUnaryVisitorBase<AbaWorldConventionForwardStep1<...>>
template<typename JointModel>
static void algo(const JointModelBase<JointModel> & jmodel, ...)
{ jmodel.calc(jdata.derived(), q.derived(), v.derived()); ... }
```

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [csrc/selective_scan/static_switch.h · BOOL_SWITCH](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/static_switch.h)
- 학습에 쓰는 법: 런타임 플래그를 템플릿 bool 로 올려 핫루프 분기를 없앤다
- 함정: 조합 폭발로 컴파일 시간·바이너리 증가(dtype 별 .cu 분할)

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm-gpu/src/lbm.wgsl · override AA_MODE / REGULARIZED / MRT / SMAGORINSKY / WG ...](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl)
- 학습에 쓰는 법: 환경 변형(난류 모델 on/off 등)을 런타임 if 대신 특수화 상수로 컴파일해 커널을 가볍게.
- 함정: Metal 은 파이프라인 생성을 지연 컴파일해 비용이 첫 dispatch 로 옮겨간다(throughput 테스트가 생성 시간을 따로 출력).

