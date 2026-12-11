# 환경별 에이전트 상태·unroll 을 학습자 쪽 고정 크기 Aggregator/UnrollStore 에 보관, 리셋은 인덱스 where (`fixed-capacity-buffers`)

- 분류: `memory-layout`
- 병목: `communication`, `correctness-risk`, `launch-overhead`, `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `recompilation`
- 사용 저장소: 16개

다른 이름: KV 캐시를 최대 길이로 미리 할당하고 길이 텐서로 관리, 수락된 토큰 KV 만 copy_ 로 앞당김 / in-place 우변 pde_odes!(dudt,u,p,t) + @inbounds 내부 루프 / nconmax/njmax 사전 할당 + 전 world 공용 접촉 풀에 atomic_add 로 append + overflow 검사 / 고정 크기 교통 컨테이너, 가득 차면 가장 먼/낮은 경보 대상과 교체 / 그래프용 정적 입력 버퍼 + 문맥 키별 최대 객체 수로 패딩 / 산란점 LUT 용량 초과 시 오류(조용한 잘림 금지) / 셀 리스트·이웃 리스트를 최대 점유×capacity_multiplier(기본 1.25)로 할당, 넘침은 did_buffer_overflow 비트로 알리고 호스트가 재할당 / 솔버 작업 메모리를 캐시 객체로 미리 할당해 반복 호출 간 재사용 / 스크래치 벡터·히스토리 행렬을 생성자에서 한 번 할당 / 스텝 출력·배치 광선 질의 버퍼를 개체별로 캐시해 매 스텝 힙 할당 제거 / 스텝별 wake 크기(min(step, max_wake_rows)×스팬 패널)를 미리 계산해 모든 스텝 배열을 run 전에 사전 할당 / 전사 시 지지점 수만큼 배열·사전 크기 미리 확보(sizehint!, undef 배열, @inbounds) / 정적 할당 고정 용량 객체 풀·큐 레지스트리(힙 없음, 가득 차면 nullptr·오류코드) / 캐리 h·a_prod 를 VMEM scratch 에 두고 블록 단위 fori_loop, 누산 fp32, 블록 크기는 나누어떨어질 때까지 반감 / 프레임마다 버퍼 재할당 대신 scratch 보존·valid 플래그로 무효화 / 환경별 에이전트 상태·unroll 을 학습자 쪽 고정 크기 Aggregator/UnrollStore 에 보관, 리셋은 인덱스 where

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

### [SafeAILab/EAGLE](../../analyses/SafeAILab__EAGLE.md)

- 근거: [eagle/model/kv_cache.py · KVCache.cat, initialize_past_key_values](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/kv_cache.py)
- 학습에 쓰는 법: 동적 cat 대신 사전 할당 + 제자리 복사

```
dst.copy_(tgt, non_blocking=True)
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

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [pterasoftware/_unsteady_ring_vortex_lattice_method.py · Pre-allocate the per step wake stacks (wake_sizes_per_step)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_unsteady_ring_vortex_lattice_method.py)
- 학습에 쓰는 법: 가변 길이 상태(궤적·wake)는 최대 크기로 사전 할당.
- 함정: 모든 스텝을 보관해 메모리는 스텝 수에 비례(벤치마크가 메모리도 따로 측정)

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/systems/physics/Physics.cc · batchRayCache (BatchRayCacheEntry) / stepOutput{std::in_place}](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- 학습에 쓰는 법: 레이캐스트 센서 질의·출력 벡터를 재사용(clear 후 refill, capacity 유지)

```
/// \brief Per-entity cached batch ray query buffers to avoid per-step
/// heap allocation. Input is cleared and refilled each step; output retains
/// its allocated capacity so the physics engine can reuse it.
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/collision_driver.py · _add_geom_pair (cid = wp.atomic_add(ncollision_out, 0, 1))](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/collision_driver.py), [mujoco_warp/_src/forward.py · _check_overflow_builder](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py)
- 학습에 쓰는 법: 동적 접촉을 정적 메모리로, 넘침은 지표로 보고
- 함정: 초과 접촉은 조용히 버려짐 — --measure_alloc, overflow_behavior=error 로 맞춤

### [google-deepmind/recurrentgemma](../../analyses/google-deepmind__recurrentgemma.md)

- 근거: [recurrentgemma/jax/pallas.py · linear_rnn_pallas_kernel, compute_tile_size, get_acc_dtype](https://github.com/google-deepmind/recurrentgemma/blob/2efa84dac0e68e63547a27a18fa943c98f1c312e/recurrentgemma/jax/pallas.py)
- 학습에 쓰는 법: 스캔 커널 타일 선택

### [google-research/seed_rl](../../analyses/google-research__seed_rl.md)

- 근거: [agents/vtrace/learner.py · UnrollStore, Aggregator.reset(envs_needing_reset)](https://github.com/google-research/seed_rl/blob/0e1e0ac9178a670ad1e1463baed92020e88905ec/agents/vtrace/learner.py)
- 학습에 쓰는 법: RNN 상태를 액터에 왕복 전송하지 않음

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- 근거: [src/TranscriptionOpt/transcribe.jl · _transcribe_infinite_variable (sizehint!(Dict...), @inbounds vrefs[var_idx...])](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl)
- 학습에 쓰는 법: 큰 이산화 문제 구축 시 컨테이너 재할당 방지.

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- 근거: [jax_md/partition.py · neighbor_list (capacity_multiplier=1.25)](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py), [jax_md/partition.py · neighbor_fn (max_occupancy = int(occupancy * capacity_multiplier + _extra_capacity))](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- 학습에 쓰는 법: 개체 수가 변하는 상호작용(접촉·이웃)을 jit 안에서 정적 크기로 다루는 표준 패턴
- 함정: 넘침 확인은 호스트에서 해야 하므로 lax.scan 바깥 청크 단위로 검사(문서 예제 패턴)
- 함정: 재할당하면 shape 가 바뀌어 jit 재컴파일

```
max_occupancy = int(occupancy * capacity_multiplier + _extra_capacity)
err = err.update(PEC.CELL_LIST_OVERFLOW, cl.did_buffer_overflow)
# 사용자 루프: if nbrs.did_buffer_overflow: nbrs = neighbor_fn.allocate(R)  (재컴파일)
```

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

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- 근거: [modules/rtos_core/include/hemerion/rtos_core/memory_pool.h · MemoryPool<T, Capacity>](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/include/hemerion/rtos_core/memory_pool.h), [modules/rtos_core/src/queue_registry.cpp · QueueRegistry::register_queue (kRegistryFull)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/src/queue_registry.cpp)
- 학습에 쓰는 법: 실시간 루프에서 동적 할당 제거.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [CHANGELOG.md · [ERROR_PO_LUT_OVERFLOW]](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- 학습에 쓰는 법: 고정 용량 버퍼 overflow 를 결과 누락 대신 명시 오류로

