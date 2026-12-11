# 함수 데코레이터로 NVTX 범위(@nvtxp)와 MPI 리듀스되는 채널 타이머(@cr, 호출 수·min·max·합) 계측 (`layered-profiling`)

- 분류: `diagnose`
- 병목: `developer-time`, `gpu-idle`, `host-sync`, `measurement-error`, `pcie-transfer`, `python-overhead`
- 사용 저장소: 12개

다른 이름: NVTX 범위 표시 후 nsys 타임라인으로 동기화·유휴 구간 찾기 / Newton 이력에 선형계 설정·풀이 시간, 분해 횟수, 선형 반복 수 누적 / PyTorch 프로파일러 → nsys → ncu 순서로 CUDA 확장 커널 프로파일 / START_PROFILER/STOP_PROFILER 매크로로 솔버 하위 단계 계측 / cuda-trace — nvcc 로 scan 한 앱을 nsys profile --trace=cuda,nvtx 로 돌려 커널·복사·CUDA API 활동을 원본/현재 각각 캡처 / nsys로 시스템 병목·핫 커널을 찾고 ncu로 그 커널만 분석 / torch.profiler + record_function 구간 표시 / 벽시계 → Nsight Systems(GPU 빈틈) → Nsight Compute(--graph-profiling node), 그래프 전체 추적과 노드 추적을 분리 / 실제 설정(EP64 TP1 4K 학습, EP32 프리필, EP128 디코드)의 트레이스로 겹침 검증 / 실제 워크로드를 언어 자체 프로파일러로 돌려 포함 시간 순위·호출자·호출 수와 '같이 옮길 것/배치할 것' 조언 / 액터 루프 구간별 타이머(inference, device_to_host, env_step, storage, prepare_data, queue_put) / 함수 데코레이터로 NVTX 범위(@nvtxp)와 MPI 리듀스되는 채널 타이머(@cr, 호출 수·min·max·합) 계측

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/utils/nvtxp.py · nvtxp](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/nvtxp.py), [pyLOM/utils/cr.py · channel (tmax, tmin, tsum, nop), mpi_reduce](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/cr.py)
- 학습에 쓰는 법: 학습 루프 단계별로 데코레이터 하나씩 붙여 Nsight 타임라인과 랭크별 min/max 시간을 동시에 얻는다
- 함정: nvtx가 없으면 데코레이터가 no-op

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/cuda.rs · capture](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs)
- 학습에 쓰는 법: 학습 루프의 GPU 커널·memcpy·동기화 타임라인을 최적화 전후로 남긴다
- 함정: 보고서만 저장, 자동 분석·비교는 없음

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- 근거: [stoix/systems/ppo/sebulba/ff_ppo.py · timer.time("inference_time") 등](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py)
- 학습에 쓰는 법: 비동기 파이프라인에서는 어느 단계가 병목인지 구간 타이머로 먼저 확인
- 함정: np.asarray 가 비동기 추론 완료를 기다리므로 inference_time 이 아니라 device_to_host_time 에 추론 시간이 잡힐 수 있음(추정)

```
with timer.time("device_to_host_time"):
    cpu_action = np.asarray(a_tm1)
with timer.time("env_step_time"):
    timestep = envs.step(cpu_action)
```

### [Infatoshi/cuda-course](../../analyses/Infatoshi__cuda-course.md)

- 근거: [05_Writing_your_First_Kernels/03 Profiling/README.md · start with Nsight Systems ... then use Nsight Compute](https://github.com/Infatoshi/cuda-course/blob/79681bfd003d403170dd93c0436c6f2a45cb390f/05_Writing_your_First_Kernels/03 Profiling/README.md)
- 학습에 쓰는 법: 학습 루프 프로파일 순서
- 함정: nvprof는 폐기 — nsys/ncu 사용

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- 근거: [tutorials/cuda-cpp/notebooks/02.02-Asynchrony/Solutions/nvtx.cpp · nvtx3 범위](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.02-Asynchrony/Solutions/nvtx.cpp)
- 학습에 쓰는 법: 학습 루프 단계(롤아웃·GAE·업데이트·로그)에 NVTX를 달아 GPU 빈 구간 확인

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_linsolve.jl · nlhistory.tlinsolve_setup / nlhistory.nlu](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl)
- 학습에 쓰는 법: 솔버 기반 환경에서 분해·조립·풀이 시간을 상시 기록.

### [deepseek-ai/profile-data](../../analyses/deepseek-ai__profile-data.md)

- 근거: [train.json · DualPipe 청크 한 쌍(4 MoE 층)](https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/train.json)
- 학습에 쓰는 법: 자기 학습 루프 트레이스를 같은 방식으로 떠서 통신 겹침을 본다.
- 함정: PP 통신 제외, 균형 라우팅 모사라 실제보다 낙관적.

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/profile.rs · profile (MCP 도구 profile)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/profile.rs), [src/profile_hotpath.rs · hot path 선택](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/profile_hotpath.rs)
- 학습에 쓰는 법: 학습 루프에서 GPU 밖(파이썬 환경 step·보상·로깅) 핫스팟을 실측으로 고른 뒤에만 이식 대상으로 삼는다
- 함정: 이미 컴파일된 코드(numba @njit, Cython, jax.jit)는 Rust 로 옮겨도 이득이 적다 — 'Already compiled' 로 따로 표시
- 함정: C·Kotlin·PHP·C#·PowerShell·Swift 는 profile 미지원(perf 등 안내)

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_001/pt_profiler.py · torch.profiler](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_001/pt_profiler.py), [lecture_001/nsys_square.py · nsys 대상](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_001/nsys_square.py), [lecture_008/README.md · nvcc -o benchmark file.cu; ncu benchmark](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/README.md)
- 학습에 쓰는 법: 학습 스텝을 torch 프로파일러로 먼저 쪼개고 핫 커널만 ncu

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (profile, record_function("optimizer_step"))](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 학습 스텝을 epoch_setup/optimizer_step/other_losses 로 나눠 어디가 느린지 본다.

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/solvers/fddp.hxx · START_PROFILER("SolverFDDP::Quu_cholesky")](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- 학습에 쓰는 법: 학습 스텝 하위 단계(관측·보상·역전파)를 이름 붙은 구간으로 상시 계측.

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Profile the timeline / Profile a kernel](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: GPU 유휴 구간부터 찾고 비싼 커널만 깊게
- 함정: 노드 단위 추적은 노드마다 오버헤드 — 전체 시간용 추적과 섞지 말 것

