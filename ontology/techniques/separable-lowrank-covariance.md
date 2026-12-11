# 대각(sep-CMA)·저랭크(VD/VkD) 공분산으로 선형 시간 (`separable-lowrank-covariance`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/options_parameters.py · CMA_diagonal='0*100*N/popsize**0.5'](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/options_parameters.py), [cma/restricted_gaussian_sampler.py · GaussVkDSampler](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/restricted_gaussian_sampler.py)
- 학습에 쓰는 법: 신경망 가중치처럼 n 이 수천~수만인 ES 탐색은 대각 또는 rank-k 공분산으로 메모리·시간을 선형으로 만든다.
- 함정: 변수 간 상관이 강한 문제(회전된 ellipsoid)에서는 대각 모드가 느려진다. 초반 N 세대만 대각으로 쓰는 옵션이 절충

```
class GaussVkDSampler(...):
    """O(N*k^2 + k^3) Time/Space Variant of CMA-ES with C = D * (I + V * V^T) * D"""
```

