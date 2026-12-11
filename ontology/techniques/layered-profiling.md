# 함수 데코레이터로 NVTX 범위(@nvtxp)와 MPI 리듀스되는 채널 타이머(@cr, 호출 수·min·max·합) 계측 (`layered-profiling`)

- 분류: `diagnose`
- 병목: `developer-time`, `host-sync`, `measurement-error`, `pcie-transfer`, `python-overhead`
- 사용 저장소: 7개

다른 이름: Newton 이력에 선형계 설정·풀이 시간, 분해 횟수, 선형 반복 수 누적 / START_PROFILER/STOP_PROFILER 매크로로 솔버 하위 단계 계측 / cuda-trace — nvcc 로 scan 한 앱을 nsys profile --trace=cuda,nvtx 로 돌려 커널·복사·CUDA API 활동을 원본/현재 각각 캡처 / torch.profiler + record_function 구간 표시 / 벽시계 → Nsight Systems(유휴·launch 간격) → Nsight Compute, graph 노드 추적은 별도 trace / 실제 워크로드를 언어 자체 프로파일러로 돌려 포함 시간 순위·호출자·호출 수와 '같이 옮길 것/배치할 것' 조언 / 함수 데코레이터로 NVTX 범위(@nvtxp)와 MPI 리듀스되는 채널 타이머(@cr, 호출 수·min·max·합) 계측

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/utils/nvtxp.py · nvtxp](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/nvtxp.py), [pyLOM/utils/cr.py · channel (tmax, tmin, tsum, nop), mpi_reduce](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/cr.py)
- 학습에 쓰는 법: 학습 루프 단계별로 데코레이터 하나씩 붙여 Nsight 타임라인과 랭크별 min/max 시간을 동시에 얻는다
- 함정: nvtx가 없으면 데코레이터가 no-op

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/cuda.rs · capture](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs)
- 학습에 쓰는 법: 학습 루프의 GPU 커널·memcpy·동기화 타임라인을 최적화 전후로 남긴다
- 함정: 보고서만 저장, 자동 분석·비교는 없음

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_linsolve.jl · nlhistory.tlinsolve_setup / nlhistory.nlu](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl)
- 학습에 쓰는 법: 솔버 기반 환경에서 분해·조립·풀이 시간을 상시 기록.

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/profile.rs · profile (MCP 도구 profile)](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/profile.rs), [src/profile_hotpath.rs · hot path 선택](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/profile_hotpath.rs)
- 학습에 쓰는 법: 학습 루프에서 GPU 밖(파이썬 환경 step·보상·로깅) 핫스팟을 실측으로 고른 뒤에만 이식 대상으로 삼는다
- 함정: 이미 컴파일된 코드(numba @njit, Cython, jax.jit)는 Rust 로 옮겨도 이득이 적다 — 'Already compiled' 로 따로 표시
- 함정: C·Kotlin·PHP·C#·PowerShell·Swift 는 profile 미지원(perf 등 안내)

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (profile, record_function("optimizer_step"))](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 학습 스텝을 epoch_setup/optimizer_step/other_losses 로 나눠 어디가 느린지 본다.

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/solvers/fddp.hxx · START_PROFILER("SolverFDDP::Quu_cholesky")](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- 학습에 쓰는 법: 학습 스텝 하위 단계(관측·보상·역전파)를 이름 붙은 구간으로 상시 계측.

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Measure and profile / Profile the timeline](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 증상별 표(유휴 간격=런치 오버헤드, D2H 복사=호스트 동기, 충돌·솔버 지배=버퍼·작업량)로 원인 분류.
- 함정: 노드 단위 추적은 오버헤드를 더해 전체 프레임 시간과 섞지 말 것

```
nsys profile -o h1 --trace=cuda,nvtx,osrt uv run -m newton.examples robot_h1 --viewer null --num-frames 300
To rank individual kernels inside a captured frame, collect a separate trace with --cuda-graph-trace=node.
```

