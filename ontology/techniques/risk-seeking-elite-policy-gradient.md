# 배치 상위 risk_factor 분위 엘리트만으로 정책경사(위험추구 PG) (`risk-seeking-elite-policy-gradient`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- 근거: [physo/learn/learn.py · learner](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/learn/learn.py)
- 학습에 쓰는 법: 최적 1개를 찾는 탐색형 RL(설계·식 탐색)에서 상위 분위 샘플만 써서 기울기 분산과 비용을 줄인다.
- 함정: 최악이 아닌 최고 성능을 노리는 목표 - 평균 보상 최적화와 다름

```
n_keep = int(risk_factor*batch_size)
keep    = R.argsort()[::-1][0:n_keep].copy()
actions_array_train = actions_array [:, keep]
R_train = torch.tensor(R[keep], requires_grad=False)
```

