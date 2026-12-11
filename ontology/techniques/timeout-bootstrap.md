# TimeLimit 절단 시 terminal_observation 의 가치로 보상 부트스트랩 (`timeout-bootstrap`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- 근거: [stable_baselines3/common/on_policy_algorithm.py · OnPolicyAlgorithm.collect_rollouts](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py)
- 학습에 쓰는 법: 시간 절단을 종료로 취급하지 않게 해 가치 추정 편향을 막는다.
- 함정: 개별 환경마다 파이썬 루프 + 텐서 변환 - 대량 병렬에선 느림

```
and infos[idx].get("TimeLimit.truncated", False)
    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
    with th.no_grad():
        terminal_value = self.policy.predict_values(terminal_obs)[0]
    rewards[idx] += self.gamma * terminal_value
```

