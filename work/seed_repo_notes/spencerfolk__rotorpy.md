# spencerfolk/rotorpy

- 분야: 멀티로터 / 파이썬 (순차판 + PyTorch 배치판)

## 속도 주장
- "1000대 이상에서 순차 대비 CPU 25배" — 상대값만, 절대값 없음

## 구조
- 순차판: `scipy solve_ivp(RK45)` 적응형 하위 스텝 (`rotorpy/vehicles/multirotor.py::step`) → 느리고 시간 예측 어려움
- 배치판: 전부 `.double()` + `torchdiffeq.odeint` (`examples/benchmark_batched_simulation.py`) → GPU에서 FP64는 큰 손해 (추정)

## 강점
- 공력 모델이 가장 풍부: 유도 유입, 플래핑, H-force

## 의미
- 정확도 쪽 모델은 좋지만, 적응형 적분 + FP64가 배치 속도의 함정 사례
