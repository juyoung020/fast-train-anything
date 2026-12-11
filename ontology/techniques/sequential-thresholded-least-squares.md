# 릿지 회귀 → 작은 계수 0 → 남은 열만 재회귀, 지지집합이 안 바뀌면 종료 (`sequential-thresholded-least-squares`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- 근거: [pysindy/optimizers/stlsq.py · STLSQ._regress / STLSQ._no_change](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/stlsq.py)
- 학습에 쓰는 법: 학습 중 동역학 모델을 희소 기호식으로 식별하면 대리 환경 스텝이 몇 개 항 계산으로 끝난다.
- 함정: LinAlgWarning 이 나면 alpha 를 2배씩 키우는 자동 정칙화(조용히 모델이 바뀜)
- 함정: 임계값은 열 스케일에 민감 - normalize_columns 권장

```
coef = ridge_regression(x, y, self.alpha, **kw)
...
return all(bool(i) == bool(j) for i, j in zip(this_coef, last_coef))
```

