# 비싼 함수를 구간 다항식 근사로 코드 생성 (`polyfit-approx-function`)

- 분류: `precision`
- 병목: `fp64-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/backends/base/makoutil.py · polyfit](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py)
- 학습에 쓰는 법: 대기 밀도·추력 곡선 같은 1차원 함수를 Horner 다항식으로 박아 표 조회·초월함수 대체
- 함정: 구간 밖 입력에서 오차 폭증, 구간 보장 필요

```
coeffs = np.polynomial.polynomial.polyfit(x, y, n)
pfexpr = f' + {var}*('.join(str(c) for c in coeffs) + ')'*n
```

