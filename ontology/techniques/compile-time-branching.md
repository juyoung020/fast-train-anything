# 문제 유형(OCP/dense/graph/resto)을 템플릿 인자로 IP 알고리즘을 정적 특수화 (`compile-time-branching`)

- 분류: `divergence`
- 병목: `algorithmic-complexity`, `branch-divergence`, `developer-time`, `python-overhead`, `recompilation`, `register-pressure`
- 사용 저장소: 8개

다른 이름: @generated getproperty 로 하위 모델·파라미터 접근을 컴파일 시 해석 / RigidConfig 필드를 qd.static으로 커널에 박아 마찰 종류·섬 구조·배치 여부 분기를 제거 / Val(true/false) 로 직렬/병렬 경로를 타입으로 고정 / WGSL pipeline override 상수로 기능별 분기를 셰이더 특수화 / __launch_bounds__(블록, 최소 블록/SM)와 템플릿 커널(PGS/TGS 별도)로 레지스터·분기 고정 / cone_type·ls_iterations·fuse_jv 를 커널 factory 인자로 특수화, @cache_kernel 로 캐시 / 관절 타입을 boost::variant + fusion visitor로 컴파일 시점 디스패치 / 문제 유형(OCP/dense/graph/resto)을 템플릿 인자로 IP 알고리즘을 정적 특수화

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

- 근거: [mujoco_warp/_src/warp_util.py · cache_kernel](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py), [mujoco_warp/_src/solver.py · fuse_jv = m.nv <= 50 and (...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: 모델 상수로 분기를 컴파일 시점에 접고, factory 결과를 인자 해시로 캐시해 재컴파일을 막는다.

```
fuse_jv = m.nv <= 50 and (not m.is_sparse or (d.qacc.device.is_cuda and d.nworld >= 4 * d.qacc.device.sm_count))
jv_stream = None if fuse_jv else side_stream(d.qacc.device)
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [include/fatrop/ip_algorithm/ip_algorithm.hxx · IpAlgorithm<ProblemType>](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/include/fatrop/ip_algorithm/ip_algorithm.hxx), [src/ocp/instantiate.cpp · 명시적 인스턴스화](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/instantiate.cpp)
- 학습에 쓰는 법: 하나의 알고리즘 코드를 문제 구조별 선형대수 백엔드로 정적 디스패치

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

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm-gpu/src/lbm.wgsl · override AA_MODE / REGULARIZED / MRT / SMAGORINSKY / WG ...](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm-gpu/src/lbm.wgsl)
- 학습에 쓰는 법: 환경 변형(난류 모델 on/off 등)을 런타임 if 대신 특수화 상수로 컴파일해 커널을 가볍게.
- 함정: Metal 은 파이프라인 생성을 지연 컴파일해 비용이 첫 dispatch 로 옮겨간다(throughput 테스트가 생성 시간을 따로 출력).

