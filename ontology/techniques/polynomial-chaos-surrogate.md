# 고비용 해석 대신 PCE 대리모델 - 샘플 응답에 직교 다항식 기저를 최소제곱으로 맞춰 평균(0차 계수)·분산·Sobol 지수를 계수에서 바로 계산 (`polynomial-chaos-surrogate`)

- 분류: `model-reduction`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/UQPCE](../../analyses/nasa__UQPCE.md)

- 근거: [uqpce/pce/_helpers.py · solve_coeffs / calc_sobols](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/_helpers.py), [uqpce/mdao/coeffcomp.py · CoefficientsComp.compute (mean = matrix_coeffs[0])](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/mdao/coeffcomp.py)
- 학습에 쓰는 법: 도메인 무작위화 파라미터에 대한 성능 통계를 몬테카를로 대신 소수 샘플 + PCE 로 추정(정책 강건성 평가 비용 절감)
- 함정: 정규방정식(XᵀX) 풀이는 조건수를 제곱 — 코드가 조건수 20 초과 시 경고만 냄

```
basis_transform = np.dot(var_basis_T, var_basis)
matrix_coeffs = solve(basis_transform, np.dot(var_basis_T, responses))
```

