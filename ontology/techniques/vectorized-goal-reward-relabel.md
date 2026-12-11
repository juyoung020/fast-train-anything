# 보상 함수를 (달성 목표, 원하는 목표) 순수 함수로 외부화 — 배치 재라벨링 (`vectorized-goal-reward-relabel`)

- 분류: `training-loop`
- 병목: `python-overhead`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- 근거: [gymnasium_robotics/core.py · GoalEnv.compute_reward](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/core.py), [gymnasium_robotics/envs/fetch/fetch_env.py · goal_distance (np.linalg.norm(..., axis=-1)) / compute_reward](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/fetch/fetch_env.py)
- 학습에 쓰는 법: HER 에서 리플레이 배치 전체 목표를 바꿔 보상을 한 번에 재계산(시뮬 재실행 불필요)
- 함정: env.step 보상과 compute_reward 결과가 같아야 함(core.py docstring 의 assert 계약)

```
def goal_distance(goal_a, goal_b):
    return np.linalg.norm(goal_a - goal_b, axis=-1)
...
return -(d > self.distance_threshold).astype(np.float32)
```

