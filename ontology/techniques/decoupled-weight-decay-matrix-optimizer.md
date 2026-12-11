# 직교화 옵티마이저에도 decoupled weight decay(대규모 학습 안정성) (`decoupled-weight-decay-matrix-optimizer`)

- 분류: `optimizer-design`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- 근거: [examples/toy_train.py · Muon.step](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- 학습에 쓰는 법: 긴 학습에서 가중치·활성값 RMS 가 커져 bf16 범위를 벗어나는 것을 막는다(README 의 '대규모 확장 핵심 2가지' 중 하나).
- 함정: wd 는 보정 전 lr 로 곱하고 업데이트는 보정 후 lr — 둘을 섞으면 감쇠가 행렬 크기에 따라 달라짐

```
p.data.mul_(1 - lr * wd)
p.data.add_(u, alpha=-adjusted_lr)
```

