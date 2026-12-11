# PKU-Alignment/safety-gymnasium

## 개요
안전 RL 벤치마크(비용 신호). MuJoCo CPU 과제(Goal/Button/Push/Circle, 속도 과제, 다중 에이전트)와 Isaac Gym GPU 과제(ShadowHand Safe, Franka).

## 속도 주장
없음.

## 기법
1. **공유 메모리 비동기 벡터 환경** (`safety_gymnasium/vector/async_vector_env.py`): 관측은 `write_to_shared_memory`, 파이프로는 (보상, 비용, 종료, info)만.
2. **GPU 과제 보상·비용 jit 융합** (`ShadowHandOver_Safe_joint.py::compute_hand_reward`, `compute_cost`): `@torch.jit.script`, `torch.where`.
3. **frameskip 하위 스텝** (`bases/underlying.py::simulation_forward`): `mj_step` × binomial(10, p=1.0) → `mj_forward` 1회.
4. **의사 라이다** (`bases/base_task.py::_obs_lidar_pseudo`): 레이캐스트 대신 각도 빈에 해석적으로 "가까움" 값. 자연 라이다(`mj_ray` 빈별 루프)는 선택.

## 검증·측정
pytest 스모크 수준. 벤치 없음.

## 반면교사
- 자연 라이다: 빈마다 파이썬에서 `mj_ray`.
- Isaac 과제의 `reset_buf.nonzero()` 동기화.

## 출처
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/underlying.py
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/bases/base_task.py
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/vector/async_vector_env.py
- https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py
