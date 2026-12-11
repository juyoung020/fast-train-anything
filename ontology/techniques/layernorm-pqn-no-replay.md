# 리플레이 버퍼·타깃망 없이 LayerNorm + Q(λ) + 다수 병렬 env 로 안정화한 PQN (`layernorm-pqn-no-replay`)

- 분류: `algo-selection`
- 병목: `memory-capacity`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- 근거: [cleanrl/pqn.py · QNetwork (nn.LayerNorm), Q(lambda) targets (q_lambda=0.65)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/pqn.py)
- 학습에 쓰는 법: 벡터화 GPU env 에서 리플레이 버퍼 메모리·샘플링 비용을 없애고 on-policy 처럼 배치 학습하는 DQN 계열

```
+ args.gamma * (args.q_lambda * returns[t + 1] + (1 - args.q_lambda) * next_value) * nextnonterminal
```

