# 수렴해의 파라미터 미분을 접선 모드로 — 파라미터당 선형 풀이 1회, 솔버 자신의 Newton 선형화를 근사역으로 쓰는 결함 보정 (`tangent-sensitivity-defect-correction`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/solvers/sensitivity.py · tangent / defect_correction](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/sensitivity.py)
- 학습에 쓰는 법: 수렴하는 내부 솔버(평형·정상상태)를 통과하는 기울기는 반복을 역전파하지 말고 암시적 함수 정리로 구한다.
- 함정: 2차 정확 스킴의 정확 Jacobian 에서는 같은 라인 전처리 Krylov 가 정체한다 → 결함 보정 x←x+G(b−Ax) 로(모듈 docstring).
- 함정: 파라미터 수가 많으면 접선 모드보다 adjoint 가 유리(추정).

```
_, jacobian = jax.linearize(lambda u: residual(u, p), U)
rhs = jax.jvp(lambda q: residual(U, q), (p,), (dp,))[1]
dU, errors[name] = defect_correction(jacobian, -rhs, approximate_inverse, tol, maxiter)
columns[name] = jax.jvp(outputs, (U, p), (dU, dp))[1]
```

