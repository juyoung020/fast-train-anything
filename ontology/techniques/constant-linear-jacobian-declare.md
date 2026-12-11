# 출력이 입력에 선형인 컴포넌트는 야코비안 (XᵀX)⁻¹Xᵀ 를 setup 때 상수 val 로 한 번 선언, compute_partials 생략 (`constant-linear-jacobian-declare`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/UQPCE](../../analyses/nasa__UQPCE.md)

- 근거: [uqpce/mdao/coeffcomp.py · CoefficientsComp.setup (declare_partials val=...)](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/mdao/coeffcomp.py)
- 학습에 쓰는 법: 선형 후처리(정규화·평균·통계)의 미분은 상수로 미리 계산해 매 반복 재계산 제거
- 함정: 명시적 inv 사용(수치적으로는 분해 재사용이 안전)

```
self.declare_partials(of='matrix_coeffs', wrt='responses',
    val=np.dot(np.linalg.inv(self._basis_transform), self._var_basis_T))
```

