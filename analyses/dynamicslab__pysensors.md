# dynamicslab/pysensors

- 커밋 `65400cd1`, Python, MIT, 별 124. 희소 센서 배치(SSPOR/SSPOC).
- relevance: partial — 관측 축소·ROM 기저 선택 재료. 수치 가속 기법은 적음.

## 속도 주장
없음.

## 기법
- `randomized-svd-subspace-iteration`: `basis/_svd.py` — `TruncatedSVD(algorithm="randomized")`(Halko 2009).
- `pivoted-qr-greedy-selection`: `optimizers/_qr.py` — `qr(basis.T, pivoting=True)` 피벗이 곧 센서 순위. `_ccqr.py` — 피벗 기준을 `norm - cost`로 바꾼 파이썬 Householder 루프.
- `prior-regularized-reconstruction`: `reconstruction/_sspor.py::_regularized_reconstruction` — `prior_cov = 1/prior**2`, 잡음 기본은 prior 평균.

```python
for j in range(k):
    u, i_piv = qr_reflector(R[j:, j:], self.sensor_costs[p[j:]])
    R[j:, j:] -= np.outer(u, np.dot(u, R[j:, j:]))
```

## 검증
- `tests/` 단위 테스트. 성능 측정 없음.

## 반면교사
- CCQR 순수 파이썬 루프, 열 교환마다 전체 행 복사.

## 출처
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_qr.py
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_ccqr.py
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/reconstruction/_sspor.py
- https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/basis/_svd.py
