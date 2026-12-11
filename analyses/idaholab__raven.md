# idaholab/raven

## 개요
INL 의 UQ·최적화 프레임워크로, 외부 시뮬레이션 코드를 블랙박스로 돌린다. 학습 고속화와 관련된 볼거리는 두 가지다.
- 평가 작업 스케줄러(JobHandler)의 락 경합 수정
- 평가 횟수를 아끼는 경사 추정과 수렴 판정

## 속도 주장
없다. 수치로 된 성능 주장이 없다.

## 기법
- **per-job-event-instead-of-polling** (`JobHandler.py`, `__jobEvents`)
  - 원래 문제: EnsembleModel 의 평가 스레드 N≈100 개가 `isThisJobFinished()` 를 바쁜 대기로 호출했다. 호출할 때마다 `__queueLock` 을 잡았다.
  - 결과: 단일 폴링 스레드가 굶어서 `cleanJobQueue` 를 실행하지 못했고, 작업이 끝난 상태로 넘어가지 못해 영구 정지했다.
  - 수정: 작업마다 `threading.Event` 를 만든다. 대기 쪽은 `wait()` 만 하고, 완료 처리 쪽이 `set()` 을 부른다.
  - 효과: 대기 경로에서 락이 사라졌다.
- **bounded-queue-backpressure**: `maxQueueSize` 로 대기 큐 길이를 제한한다. 단, 워커가 굶지 않도록 여유분을 둔다.
- **spsa-single-perturbation-gradient**: `SPSA.chooseEvaluationPoints` 는 초구에서 뽑은 무작위 방향 하나만 쓴다. 그래서 차원 수와 상관없이 평가 2회로 경사를 추정한다.
- **gradient-history-step-adapt**: 경사 방향이 유지되면 스텝을 ×1.25, 뒤집히면 ÷1.15 한다.
- **layered-termination-criteria**: 수렴 조건을 세 겹으로 둔다.
  - 경사, 목적함수, 스텝 크기 기준
  - persistence: 조건을 연속으로 여러 번 만족해야 수렴으로 인정
  - terminateFollowers: 같은 점에 겹친 궤적은 종료
- **optional-ray-remote-decorator**: Ray 가 있으면 원격 실행, 없으면 직접 호출로 대체한다.

## 검증·측정
`rook/` 회귀 하네스가 골드 출력과 CSV·XML 을 비교한다.

## 반면교사
- BayesianOptimizer 가 `self.batch = 1` 로 고정돼 있다(FIXME: 병렬 EI). 병렬 자원이 놀게 된다.
- 바쁜 대기 폴링이 락을 잡아 정지한 사례 자체가 교훈이다.

## 학습에 쓰는 법
보상 계수나 하이퍼파라미터를 비싼 평가로 탐색할 때 쓸 조합이다.
- 경사 추정: SPSA
- 스텝 조절: 적응형 스텝
- 수렴 판정: persistence
- 평가 워커 동기화: 폴링 대신 Event

## 출처
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/JobHandler.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/gradients/SPSA.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/stepManipulators/GradientHistory.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/GradientDescent.py
- https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/BayesianOptimizer.py
