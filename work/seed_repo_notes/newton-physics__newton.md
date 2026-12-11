# newton-physics/newton

- 분야: GPU 물리엔진 모음(우산 프로젝트) / NVIDIA Warp
- 라이선스: Apache-2.0, 별 6,112. Linux Foundation 프로젝트, Disney Research·DeepMind·NVIDIA 시작

## 무엇을 시뮬레이션하나
- 솔버 여러 개: MuJoCo(=MJWarp 래핑, `newton/_src/solvers/mujoco/solver_mujoco.py`), Kamino(Disney), Steel(Skild AI), VBD(천·소프트바디), Implicit MPM(모래·눈), Style3D(천), Featherstone(미분 가능), XPBD, Semi-Implicit(미분 가능)
- 공통 `Model`/`State`/`SolverBase` 추상화, 한 스텝을 여러 솔버가 나눠 맡는 결합(coupling)
- 메시 접촉 수를 줄이는 `newton/_src/geometry/contact_reduction*.py`

## 속도 주장
- 저장소 안에 공개 숫자 없음. rigid 속도는 MJWarp와 같다고 봄(추정)

## 측정 방법론 (`docs/guide/performance.rst`) — 이 저장소의 핵심 가치
- warm-up → sync → 배치 실행 → sync. 내부 host 타이머 안 씀
- startup과 steady-state 분리 보고, 반복 측정으로 분산 확인
- 단위 구분: `frames×worlds/s`, world-steps/s, 실시간 배율
- 경고: **"터지거나 접촉을 버린 run은 빨라 보인다"**
- 최적화를 **결과 보존형**(graph, sync 제거)과 **결과 변경형**(반복 횟수·하위 스텝 축소)으로 나누고, 결과 변경형은 정확도 지표와 고해상도 기준 run으로 확인
- graph capture 주의: double-buffer를 홀수 substep으로 돌리면 버퍼 교대가 꼬임, OptiX 렌더는 캡처 불가
- 프로파일 계층: 벽시계 → Nsight Systems(GPU 유휴, launch 간격) → Nsight Compute(`--graph-profiling node`, wave 수, SOL)

## CI
- AWS GPU 러너(`g7e.2xlarge`, 대체로 `g6e.2xlarge`)에서 테스트, PR마다 ASV `asv compare` (`pr_target_aws_gpu_benchmarks.yml`)
- solver 반복 횟수 평균·최대도 지표로 추적 (`asv/benchmarks/simulation/bench_mujoco.py`)
