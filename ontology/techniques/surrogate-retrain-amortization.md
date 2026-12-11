# 대리모델 재학습을 N개 제안마다 한 번 (`surrogate-retrain-amortization`)

- 분류: `surrogate-optimization`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/main/config_selector.py · ConfigSelector.__iter__ (retrain_after=8)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/main/config_selector.py)
- 학습에 쓰는 법: 평가가 싸서 대리모델 학습이 병목이 될 때 모델 재학습 주기를 늘려 제안 비용을 상환한다.
- 함정: 병렬 워커가 많으면 같은 모델로 제안이 몰려 다양성 감소 — 무작위 설정 교차 삽입으로 보완

```
retrain = counter == self._retrain_after
if retrain:  # break -> 새 반복에서 대리모델 재학습
```

