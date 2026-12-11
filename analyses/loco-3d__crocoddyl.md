# loco-3d/crocoddyl — 접촉 로봇 최적제어 FDDP (relevance: core)

## 개요
DDP 계열 솔버(FDDP, Box-FDDP, KKT, Ipopt 인터페이스)를 갖춘 C++ 라이브러리다. 동역학 미분은 Pinocchio의 해석적 미분을 쓰고, 멀티스레드는 OpenMP, 미분 코드 생성은 CppADCodeGen으로 한다. README에 속도 수치는 없다.

## 기법
1. **노드별 병렬 미분** (`shooting.hxx::calc/calcDiff`): `parallelFor(0, T_, nthreads_, ...)`로 지평선의 각 노드에서 calcDiff를 따로 돌린다. 노드마다 전용 data 객체가 있어 경쟁이 없다. 비용 합은 `#pragma omp simd reduction`으로 구한다.
2. **Riccati 후방 패스** (`fddp.hxx::computeActionValueFunction/computePolicy`): Fxᵀ·Vxx를 한 번 계산해 Qxx와 Qxu 양쪽에 재사용한다. 이어 Quu를 Cholesky로 풀어 K와 k를 얻는다. 단계마다 `START_PROFILER` 이름이 붙어 있다.
3. **실현성 구동 다중 사격(FDDP)**: 동역학 갭이 남은 초기 추측에서 시작한다. 기대 개선량 `dPhiexp_ = dVexp_ + α·υ·dfeas_`로 비용과 갭을 함께 줄인다. 하이브리드 사격은 구간 길이를 `T / max(3, nthreads)`로 정해 스레드 수에 맞춘다.
4. **정규화 스케줄**: 스텝이 성공하면 ÷5, 실패하면 ×10이다. 같은 값을 Vxx, Qxx, Quu 대각에 더한다.
5. **코드 생성** (`codegen/action.hxx`): calc, calcDiff, 종단 노드, quasiStatic을 AD 테이프로 기록한다. 이를 C 소스로 떠서 GCC나 Clang 동적 라이브러리로 만든다. 파라미터는 런타임에 넘기므로 다시 컴파일할 필요가 없다.

## 검증·측정
- `benchmark/*_timings.cpp`: 부품마다 5만 회 돌려 평균과 표준편차를 µs 단위로 낸다. 솔버 벤치는 시행 수와 보행 종류를 인자로 받는다.

## 학습에 쓰는 법
- 궤적 최적화로 RL 시연이나 웜스타트 데이터를 만들 때는 FDDP에 비실현 보간 궤적을 그대로 넣어도 된다.
- GPU로 옮긴다면 (노드 × 환경) 그리드로 펼친다(추정).
- 미분이 핫스팟이면 AD 테이프 코드 생성으로 대체한다.

## 출처
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/optctrl/shooting.hxx
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/codegen/action.hxx
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/benchmark/arm_manipulation_timings.cpp
