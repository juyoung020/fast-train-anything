# spencerfolk/rotorpy

## 개요
공력 효과(로터 항력, 플래핑 모멘트, H-force, 유도 양력)를 넣은 멀티로터 시뮬레이터. 순차판 `Multirotor`(numpy + `scipy.integrate.solve_ivp`)와 배치판 `BatchedMultirotor`(PyTorch + `torchdiffeq.odeint`)가 같은 API로 공존. RL용 `QuadrotorEnv`는 SB3 `VecEnv`를 상속하고 배치판을 RK4로 돌린다.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| >1000대에서 CPU만으로 순차 대비 25배 | README.md | 절대값 없음, 같은 궤적, dopri5 |

## 기법
1. **배치 축 텐서화** (`rotorpy/vehicles/multirotor.py::BatchedMultirotor._s_dot_fn`). 회전행렬(roma), 로터 추력·항력, `einsum('bijk,bik->bj')` 모멘트를 (N,…) 텐서로. 병목: 파이썬 루프. 함정: 순차판과 코드 이중화.
2. **남은 드론만 적분** (`rotorpy/simulate.py::simulate_batch`): `running_idxs = np.nonzero(~done)`로 부분집합만 `step`. 끝난 드론 기록은 NaN. 함정: 팬시 인덱싱 + numpy 판정이 매 스텝 호스트 동기화.
3. **고정 스텝 RK4**: 학습 환경은 `integrator="rk4"`, 벤치 주석에도 "rk4 for fixed step size (faster)". 기본은 dopri5.
4. **정적 충돌 기하 장치 상주** (`world_collision_tensors`): 블록 기하를 한 번 텐서화해 매 스텝 충돌 검사를 장치에서.
5. **프로세스 풀 데이터 수집** (`examples/parallel_data_collection.py`): `multiprocessing.Pool(min(cpu,40))`, `torch.set_num_threads(1)`.

학습에 쓰는 법: RL 환경은 고정 dt, 배치 텐서, 장치 상주 정적 데이터. 단, 아래 반면교사를 피해야 GPU 이득이 난다.

## 검증·측정
- `tests/test_batched_sims.py::test_batched_operators`: 배치판 대 순차판 원소별 대조(제어 추상화 7종, 허용오차 5e-2).
- `examples/benchmark_batched_simulation.py`: 배치 크기 2~20000 스윕, FPS = 종료 스텝 합/벽시계, ru_maxrss.

## 반면교사
- 배치판 전부 `.double()` — GPU FP64 손해(추정).
- 매 스텝 numpy↔torch 왕복, 환경별 파이썬 for 루프로 info·reset.
- IMU용 `statedot` 재평가(스텝당 동역학 1회 추가).
- GPU 측정에 `cuda.synchronize` 없음.
- 순차판 `solve_ivp` 적응형을 1스텝마다 호출.

## 출처
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/simulate.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/learning/quadrotor_environments.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py
- https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/tests/test_batched_sims.py
