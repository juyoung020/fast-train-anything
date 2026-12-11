# SVHT(Gavish–Donoho)로 SVD 랭크 자동 결정 (`optimal-hard-threshold-rank`)

- 분류: `convergence-control`
- 병목: `algorithmic-complexity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: Gavish–Donoho 최적 하드 문턱·에너지 비율로 POD 랭크 자동 선택 / SVHT(Gavish–Donoho)로 SVD 랭크 자동 결정

## 사례

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- 근거: [pydmd/utils.py · _svht, _compute_rank](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py)
- 학습에 쓰는 법: 궤적 데이터로 선형 모델(코프만/DMD)을 만들 때 랭크를 잡음 문턱으로 자동 선택.

```
omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
tau = np.median(sigma_svd) * omega
```

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- 근거: [ezyrb/parallel/pod.py · POD._truncation](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/pod.py)
- 학습에 쓰는 법: 관측·상태 압축 차원을 손으로 정하지 말고 특이값 분포에서 잡음 문턱으로 정한다.

```
def omega(x):
    return 0.56 * x**3 - 0.95 * x**2 + 1.82 * x + 1.43
if self.rank == 0:
    beta = np.divide(*sorted(X.shape))
    tau = np.median(s) * omega(beta)
    rank = np.sum(s > tau)
```

