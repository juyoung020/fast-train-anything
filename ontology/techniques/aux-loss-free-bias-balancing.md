# 라우터 편향은 선택에만, 게이트 가중은 무편향 softmax(DeepSeek-V3 식) (`aux-loss-free-bias-balancing`)

- 분류: `optimizer-design`
- 병목: `load-imbalance`
- 사용 저장소: 3개

다른 이름: MoE 부하 균형을 보조 손실 대신 선택용 편향 갱신(γ=0.001)으로, 서열 단위 보조손실은 α=0.0001 로 극소 / 게이트 점수에 전문가별 편향을 더해 선택(top-k)에만 쓰고 가중치는 원래 점수로 — 편향은 과부하면 -γ, 저부하면 +γ 갱신 / 라우터 편향은 선택에만, 게이트 가중은 무편향 softmax(DeepSeek-V3 식)

## 사례

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- 근거: [inference/model.py · Gate.forward (scores + self.bias, weights = original_scores.gather)](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py), [https://arxiv.org/abs/2412.19437 · 2.1.2 Auxiliary-Loss-Free Load Balancing](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/https://arxiv.org/abs/2412.19437)
- 효과: claim: 보조손실 대비 HumanEval 40.2→46.3, GSM8K 70.7→74.5 (228.7B MoE); source: https://arxiv.org/abs/2412.19437; conditions: γ=0.001(14.3T 토큰), 이후 0
- 학습에 쓰는 법: 보조손실이 성능을 깎지 않게 부하 균형을 손실 밖(편향 갱신)으로 뺀다.

```
original_scores = scores
if self.bias is not None:
    scores = scores + self.bias
...
weights = original_scores.gather(1, indices)
```

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- 근거: [open_mythos/main.py · MoEFFN.forward](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/open_mythos/main.py)
- 학습에 쓰는 법: 전문가 부하 균형을 보조 손실 없이 맞춰 기울기 오염 없이 전문가 활용률을 높인다.

```
scores = F.softmax(logits, dim=-1)
_, topk_idx = (logits + self.router_bias).topk(self.topk, dim=-1)
topk_scores = scores.gather(-1, topk_idx)
```

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2412.19437 · 2.1.2](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2412.19437)
- 효과: claim: 1B MoE 검증 손실 2.258(서열 보조손실)→2.253; source: https://arxiv.org/abs/2412.19437; conditions: ablation
- 학습에 쓰는 법: 균형용 항이 주 목표를 해치지 않게 손실 밖으로.

