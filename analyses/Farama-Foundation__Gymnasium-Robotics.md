# Farama-Foundation/Gymnasium-Robotics 분석

## 개요
MuJoCo 로봇 RL 환경 모음(Fetch, Shadow Hand, Adroit, Franka Kitchen, Point/Ant Maze, MaMuJoCo). commit 600a0b4. 환경은 단일 CPU 인스턴스, 병렬화는 Gymnasium VectorEnv 몫.

## 속도 주장
없음.

## 기법
1. **보상 외부화(GoalEnv)** — `gymnasium_robotics/core.py` `compute_reward(achieved, desired, info)` 계약: step 보상과 동일해야 함. Fetch 는 `np.linalg.norm(..., axis=-1)` 로 배치 입력도 처리 → HER 재라벨링을 배치로.
2. **하위 스텝 엔진 내부** — `envs/robot_env.py` `mj_step(model, data, nstep=n_substeps)`.
3. **스냅샷 리셋** — `_reset_sim`: `mj_resetData` + 초기 qpos/qvel 복사 + `mj_forward`.

## 반면교사
mujoco_py 구버전 환경 병존.

## 출처
- https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/core.py
- https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/fetch/fetch_env.py
- https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py
