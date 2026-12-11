# Isaac Gym 과제는 보상·비용·리셋을 torch.jit.script 함수와 torch.where 로 전 환경 일괄 계산 (`fused-obs-reward-reset`)

- 분류: `training-loop`
- 병목: `branch-divergence`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py · compute_hand_reward (@torch.jit.script) / compute_cost](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py), [safety_gymnasium/tasks/safe_isaac_gym/utils/torch_jit_utils.py · compute_heading_and_up / compute_rot (@torch.jit.script)](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/utils/torch_jit_utils.py)
- 학습에 쓰는 법: 제약 RL 비용 신호도 보상과 같은 GPU 텐서 경로·마스크로 계산
- 함정: reset_buf.nonzero() 는 호스트 동기화(동적 크기)

```
self.cost_buf = torch.where(actions[:, 4] < -0.5, torch.ones_like(self.cost_buf), self.cost_buf)
env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
```

