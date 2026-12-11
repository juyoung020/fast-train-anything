# 프레임마다 버퍼 재할당 대신 scratch 보존·valid 플래그로 무효화 (`fixed-capacity-buffers`)

- 분류: `memory-layout`
- 병목: `correctness-risk`, `launch-overhead`, `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `recompilation`
- 사용 저장소: 11개

다른 이름: in-place 우변 pde_odes!(dudt,u,p,t) + @inbounds 내부 루프 / nconmax/naconmax/njmax 사전 할당 + atomic_add append + overflow 플래그(world별 atomic_or) / 고정 크기 교통 컨테이너, 가득 차면 가장 먼/낮은 경보 대상과 교체 / 그래프용 정적 입력 버퍼 + 문맥 키별 최대 객체 수로 패딩 / 산란점 LUT 용량 초과 시 오류(조용한 잘림 금지) / 솔버 작업 메모리를 캐시 객체로 미리 할당해 반복 호출 간 재사용 / 스크래치 벡터·히스토리 행렬을 생성자에서 한 번 할당 / 스텝 출력·배치 광선 질의 버퍼를 개체별로 캐시해 매 스텝 힙 할당 제거 / 전사 시 지지점 수만큼 배열·사전 크기 미리 확보(sizehint!, undef 배열, @inbounds) / 접촉 버퍼를 대표 부하의 장치 측 최대값+여유로 크기 결정, verify_buffers 로 overflow 경고 / 프레임마다 버퍼 재할당 대신 scratch 보존·valid 플래그로 무효화

## 사례

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- 근거: [include/cppoptlib/solver/lbfgs.h · x_diff_memory_ / grad_diff_memory_ / scratch buffers](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- 효과: claim: 작은 문제(2~50차원)에서 반복당 할당이 전체의 ~10%; source: include/cppoptlib/solver/lbfgs.h; conditions: trigonometric-10D
- 학습에 쓰는 법: 작은 상태의 핫루프에서는 동적 할당 제거가 눈에 띄는 비율(10%)을 차지한다.

```
// Scratch buffers used every outer iteration.  Pre-sizing them
// once here avoids a malloc/free pair per OptimizationStep call.
// ... at small problem sizes (2-50 D) those per-iteration allocations accounted for ~10
// percent of total run time on the trigonometric-10D benchmark.
```

### [SciML/FiniteVolumeMethod1D.jl](../../analyses/SciML__FiniteVolumeMethod1D.jl.md)

- 근거: [src/equations.jl · pde_odes!](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/equations.jl)
- 학습에 쓰는 법: 스텝 함수는 출력 버퍼에 in-place 로 쓰고 경계 검사 제거.
- 함정: 확산계수 D 를 노드마다 3번(이웃이 중복) 평가 — 면 기준 루프로 바꾸면 1/3(추정)

```
@inbounds for i in (firstindex(dudt) + 1):(lastindex(dudt) - 1)
    ...
    dudt[i] = inv(Vᵢ) * (D̄ᵢᵢ₊₁ * ((u[i + 1] - u[i]) / hᵢ) - D̄ᵢ₋₁ᵢ * ((u[i] - u[i - 1]) / hᵢ₋₁)) + Rᵢ
```

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- 근거: [rust/src/core/panoc/panoc_cache.rs · PANOCCache](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_cache.rs), [rust/src/alm/alm_cache.rs · AlmCache](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/alm/alm_cache.rs)
- 학습에 쓰는 법: MPC 를 매 제어 주기마다 풀 때 캐시를 재사용해 할당 0, 이전 해로 웜스타트.

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- 근거: [changelog/unreleased/2026-12-06-perf-5j-rune-alloc-reuse.md · Presented valid: bool flag](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/changelog/unreleased/2026-12-06-perf-5j-rune-alloc-reuse.md)
- 학습에 쓰는 법: 롤아웃 버퍼를 에피소드마다 새로 만들지 말고 유지하며 valid 마스크로 무효화.
- 함정: 큰 창이 줄면 과대 저장소를 shrink 해야 한다(문서가 테스트로 확인).

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/systems/physics/Physics.cc · batchRayCache (BatchRayCacheEntry) / stepOutput{std::in_place}](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- 학습에 쓰는 법: 레이캐스트 센서 질의·출력 벡터를 재사용(clear 후 refill, capacity 유지)

```
/// \brief Per-entity cached batch ray query buffers to avoid per-step
/// heap allocation. Input is cleared and refilled each step; output retains
/// its allocated capacity so the physics engine can reuse it.
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/collision_driver.py · cid = wp.atomic_add(ncollision_out, 0, 1)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/collision_driver.py), [mujoco_warp/_src/forward.py · _check_overflow_builder](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py)
- 학습에 쓰는 법: 가변 개수 이벤트는 고정 용량+원자 append+overflow 카운터, 학습 로그에 overflow 를 함께 출력.
- 함정: 한도 초과 접촉은 버려지고 빨라 보임 — nightly 가 overflow 0 확인

```
cid = wp.atomic_add(ncollision_out, 0, 1)  # kernel_analyzer: ignore[atomic]
prev = wp.atomic_or(overflow_out, worldid, OverflowType.BADQACC)
```

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- 근거: [src/TranscriptionOpt/transcribe.jl · _transcribe_infinite_variable (sizehint!(Dict...), @inbounds vrefs[var_idx...])](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl)
- 학습에 쓰는 법: 큰 이산화 문제 구축 시 컨테이너 재할당 방지.

### [lyusupov/SoftRF](../../analyses/lyusupov__SoftRF.md)

- 근거: [software/firmware/source/SoftRF/src/TrafficHelper.cpp · AddTraffic (max_dist_ndx, min_level_ndx)](https://github.com/lyusupov/SoftRF/blob/06a2eb359f812595bba3ca169b8aa719c38917d3/software/firmware/source/SoftRF/src/TrafficHelper.cpp)
- 학습에 쓰는 법: 다수 개체 관측(주변 N대)을 고정 슬롯으로 두고 우선순위(거리·위협도)로 교체하면 관측 크기가 고정되어 배치가 쉽다

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · CUDAGraphCfg.context_buffer_sizes / _TrainCUDAGraphManager._ensure_context_buffer](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py), [src/campd/training/base.py · _TrainCUDAGraphManager.copy_batch](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: 관측의 가변 길이 집합(적기 수, 장애물 수)을 최대 개수로 패딩한 정적 버퍼에 copy_ 해서 그래프 재생을 가능하게 한다.
- 함정: 가변 개수 장애물을 최대치로 패딩해야 그래프 주소·모양이 고정된다

```
# Context buffer sizes: mapping from context key to max number of objects
# e.g. {"spheres": 10, "cuboids": 5}
self.traj_buffer.copy_(batch.trajectory, non_blocking=True)
self._graph_stream.wait_stream(torch.cuda.current_stream(self.device))
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Size contact and constraint buffers](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 학습 시작 전 대표 장면에서 최대 접촉 수를 장치에서 재 버퍼 크기를 정하고 overflow 를 지표로 남긴다.
- 함정: 일반 입자 soft contact 는 경고 없이 overflow — peak 를 직접 비교
- 함정: 전 world 공유 용량과 world별 용량을 구분

```
Buffers that are too large waste memory and can also cost time, because some kernels, such as
deterministic contact sorting, work over the full capacity rather than only the active entries.
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [CHANGELOG.md · [ERROR_PO_LUT_OVERFLOW]](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 학습에 쓰는 법: 고정 용량 버퍼 overflow 를 결과 누락 대신 명시 오류로

