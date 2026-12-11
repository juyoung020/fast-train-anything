# learnsyslab/safe-control-gym

## 개요
PyBullet 기반 CartPole·쿼드로터 안전 제어 벤치마크. 환경마다 CasADi 기호 사전모델을 제공해 MPC/GP-MPC/안전 RL 을 같은 조건으로 비교. CPU 전용. relevance: partial (처리량보다 기호 모델 제공이 목적).

## 속도 주장 (README, i7-1068NG7, GPU 없음)
| 환경 | GUI | 제어 | 물리 | 제약·외란 | 배속 | 환산 |
|---|---|---|---|---|---|---|
| cartpole | X | 50 Hz | 1000 Hz | 없음 | 24.73x | 약 24,700 물리스텝/s |
| quadrotor | X | 50 Hz | 1000 Hz | 없음 | 9.28x | 약 9,300 |
| quadrotor | X | 50 Hz | 1000 Hz | 있음 | 7.62x | 약 7,600 |
| gym-pyb-drones | X | 50 Hz | 1000 Hz | 없음 | 21.50x | 약 21,500 |

## 기법
1. **CasADi 기호 모델** (symbolic-prior-model-casadi, 신규) — `math_and_models/symbolic_systems.py`: fc·fd(cs.integrator)·df/dx·df/du·비용 2차 미분 함수.
2. **acados 생성 솔버** (model-codegen-compiled-solver) — `controllers/mpc/mpc_acados.py`.
3. **하위 스텝 루프** (substeps-in-kernel, 파이썬판) — `base_aviary.py` `_advance_simulation`.
4. **SubprocVecEnv** — `env_wrappers/vectorized_env/subproc_vec_env.py`.

## 반면교사
- 파이썬 루프 + CPU 물리 → 수만 스텝/s 상한. GPU 배치(crazyflow 등)와 자릿수 차이.

## 출처
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/README.md
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/math_and_models/symbolic_systems.py
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/envs/gym_pybullet_drones/base_aviary.py
- https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/controllers/mpc/mpc_acados.py
