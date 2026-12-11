# 잔차 제곱 비례 확률 + 균등 혼합으로 배치점 재표집(RAR) (`residual-adaptive-collocation`)

- 분류: `training-loop`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/collocation.py · AdaptiveCollocationSampler._resample](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/collocation.py)
- 효과: claim: can halve the number of epochs needed to reach a target accuracy (문헌 인용); source: pinneapple_neural/trainer/collocation.py; conditions: 날카로운 기울기 문제
- 학습에 쓰는 법: RL 초기조건·커리큘럼 풀에서 TD 오차/실패율 비례 + 균등 혼합 표집(우선순위 재표집과 같은 구조).
- 함정: 균등 성분(1-α)이 없으면 한 점으로 붕괴
- 함정: 표집이 NumPy(호스트)에서 이뤄져 GPU 학습 시 잔차를 호스트로 복사(추정)

```
p_i = α · r_i² / Σ r_j²  +  (1-α) / N_pool
idx_res = np.random.choice(self._n_pool, size=n_res, replace=False, p=p)
remaining = np.setdiff1d(np.arange(self._n_pool), idx_res, assume_unique=True)
```

