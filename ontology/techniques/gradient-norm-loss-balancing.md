# 조건별 손실의 파라미터 기울기 노름 비율로 손실 가중을 지수 이동 평균 갱신(NTK식) (`gradient-norm-loss-balancing`)

- 분류: `training-loop`
- 병목: `ill-conditioning`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- 근거: [pina/_src/weighting/ntk_weighting.py · NeuralTangentKernelWeighting.update_weights](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/weighting/ntk_weighting.py)
- 학습에 쓰는 법: RL 보조 손실·다중 목적 손실의 스케일 불균형을 기울기 노름으로 자동 조정
- 함정: 조건마다 역전파 1회 추가 → update_every_n_epochs로 빈도 제한

```
grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
norms[condition] = torch.cat([g.flatten() for g in grads if g is not None]).norm()
w = alpha * last + (1 - alpha) * norms[condition] / sum(norms.values())
```

