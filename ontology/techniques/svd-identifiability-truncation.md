# Jacobian SVD 로 조건수·약식별 방향을 찾아 공분산을 잘라내고 경고 (`svd-identifiability-truncation`)

- 분류: `problem-structure`
- 병목: `correctness-risk`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [src/aeroid/estimation.py · _identifiability](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py)
- 학습에 쓰는 법: 도메인 랜덤화 범위를 데이터로 정할 때 데이터가 구분 못 하는 파라미터 조합을 먼저 찾아 고정하거나 묶는다.

```
_, singular_values, vt = np.linalg.svd(jacobian, full_matrices=False)
condition = float(singular_values[0] / smallest) if smallest > 0 else np.inf
```

