# clementdumeril/WingJEPA

## 개요
PX4 `advanced_plane` 고정익을 파이썬으로 포팅한 시뮬에서 TECS 자동조종 비행 2만 개를 만들고, 작은 세계모델(TCN+GRU, 약 11k 파라미터)을 JEPA/예측/물리 헤드로 학습해 비교(SkyJEPA 재현). 학습 시간 자체는 CPU 수 시간 규모라 "작은 모델 학습을 어떻게 싸게 돌리나"의 측정 습관이 볼거리.

## 속도 주장
| 항목 | 값 |
|---|---|
| A0 학습 | 1.7 h, 4 CPU 스레드 |
| C-direct(RK4 in loop) | 7.7 h, 2 스레드, `--compile 1` |

## 기법
### `compile-step-not-loop`
- `wingjepa/models/physics.py` `PhysicsHead.compile_step`: RK4 단계+사전+Newton–Euler 한 스텝만 `torch.compile(dynamic=False)`. 지평선 루프는 파이썬 → 커리큘럼으로 지평선이 커져도 재컴파일 없음.
- 이유(docstring): "a few hundred tiny tensor operations, whose fixed cost dominates the training time".

### `parity-assert-before-bench`
- `bench_compile.sbatch`: 컴파일판/일반판 출력 <1e-4, 기울기 <1e-3 assert 후 속도 측정. `bench_device.sbatch`: GPU=CPU 상대 1e-2(TF32).

### `thread-count-sweep-for-packing`, `device-choice-benchmark`
- 22k 파라미터 모델 → 스레드 늘려도 이득 적을 수 있음 → 노드에 여러 런을 채우는 CPU 수를 측정으로 결정. GPU/CPU 스텝 시간으로 전체 런 시간 환산.

### `rollout-length-curriculum`
- T → T-max 선형. 결과: 잠재 모델 3 s 위치 오차 15.5 m(T=1) → 3.6 m(T=20). 한 스텝 오차는 거의 그대로.

### `step-checkpoint-restart`, `shard-data-generation`

## 검증·측정
- C++ 전사본과 시뮬 대조(`tools/compare_advanced_cpp`), pytest.
- s/step = 로그 첫·끝 레코드 차, 첫 스텝(컴파일) 분리.

## 학습에 쓰는 법
학습된 시뮬로 RL/MPPI 를 할 때: 다단계 롤아웃 손실 + 스텝만 컴파일 + 작은 모델은 GPU 보다 CPU 다중 런이 나은지 측정.

## 출처
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/wingjepa/models/physics.py
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_compile.sbatch
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_device.sbatch
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/README.md
