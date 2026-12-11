# 체비쇼프 미분·적분 행렬로 구간 전체를 대수 방정식화 (`pseudospectral-mission-discretization`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Methods/Utilities/Chebyshev/chebyshev_data.py · chebyshev_data](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Utilities/Chebyshev/chebyshev_data.py), [RCAIDE/Framework/Mission/Common/Numerics.py · Numerics.__defaults__](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Mission/Common/Numerics.py)
- 학습에 쓰는 법: 궤적·임무 단위 기준해(시연 데이터, 보상 기준선)를 시간 적분 대신 행렬곱 D·f, I·f 로 한 번에 푸는 방식
- 함정: 기본 제어점 16개, 고정 차수 — 구간이 길거나 불연속이면 차수를 키워야 함

```
x = 0.5*(1 - np.cos(np.pi*np.arange(0,N)/(N-1)))
...
D = D - np.diag( np.sum( D.T, axis=0 ) );
if integration:
    I = np.linalg.inv(D[1:,1:]);
```

