# 어셈블러 행렬-벡터 곱으로 행렬 없는 연산자 (`matrix-free-newton-krylov`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 3개

다른 이름: Newton 스텝마다 jax.linearize 한 번, 그 JVP를 Krylov 전체가 재사용 / 반복 선형풀이기 선택 시 밀집 야코비안을 구성하지 않고 JVP/VJP 기반 JacobianOperator로 행렬 없는 풀이 수행 / 어셈블러 행렬-벡터 곱으로 행렬 없는 연산자

## 사례

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- 근거: [lib/NonlinearSolveBase/src/jacobian.jl · construct_jacobian_cache](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl)
- 학습에 쓰는 법: 상태 차원이 큰 CFD·FEM·다물체 암시적 스텝에서 O(N^2) 야코비안 메모리와 구성 비용 없이 뉴턴 스텝을 계산한다.
- 함정: 전처리기 없이 조건수가 나쁜 시스템에 행렬 없는 GMRES를 쓰면 Krylov 반복 수가 폭증하므로 사용자 정의 SciMLOperator 또는 희소 전처리기가 필요함

```
elseif !needs_jac
    JacobianOperator(_prob, fu, u; jvp_autodiff = _jvp_ad, vjp_autodiff = _vjp_ad)
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/solvers/implicit.py · residual, jvp = jax.linearize(operator.residual, U); volume_over_dt[None] * dU + jvp(dU)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/implicit.py)
- 학습에 쓰는 법: 미분 가능한 암시적 시뮬 스텝에서 Jacobian 조립 없이 linearize 1회 + JVP 반복.
- 함정: jacobian_source 로 저차 근사 Jacobian 을 쓸 수 있으나 정확도·안정성 trade-off.

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/TACSMatrixFreeMat.h · TACSMatrixFreeMat::mult](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMatrixFreeMat.h)
- 학습에 쓰는 법: 큰 구조 시뮬의 Krylov 풀이에서 전역 행렬 저장 생략

