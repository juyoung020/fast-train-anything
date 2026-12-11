# 열 피벗 QR 한 번으로 센서(행) 순위를 탐욕 선택 (`pivoted-qr-greedy-selection`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- 근거: [pysensors/optimizers/_qr.py · QR.fit (scipy qr(basis.T, pivoting=True) → pivots_)](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_qr.py), [pysensors/optimizers/_ccqr.py · CCQR.fit / qr_reflector (argmax norm(r[:,i]) - costs[i])](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/optimizers/_ccqr.py)
- 학습에 쓰는 법: 관측 차원 축소(어떤 상태·센서를 정책 입력으로 쓸지)를 조합 탐색 대신 QR 피벗 한 번으로 고른다.
- 함정: CCQR 는 순수 파이썬 루프 Householder — LAPACK 피벗 QR 보다 훨씬 느림(추정)
- 함정: n_features > n_samples 면 앞 n_samples 개만 순위 보장

```
for j in range(k):
    u, i_piv = qr_reflector(R[j:, j:], self.sensor_costs[p[j:]])
    i_piv += j
    p[[j, i_piv]] = p[[i_piv, j]]
    R[:, [j, i_piv]] = R[:, [i_piv, j]]
    R[j:, j:] -= np.outer(u, np.dot(u, R[j:, j:]))
```

