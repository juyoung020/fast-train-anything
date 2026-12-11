# 어셈블러 행렬-벡터 곱으로 행렬 없는 연산자 (`matrix-free-newton-krylov`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: Newton 스텝마다 jax.linearize 한 번, 그 JVP를 Krylov 전체가 재사용 / 어셈블러 행렬-벡터 곱으로 행렬 없는 연산자

## 사례

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/solvers/implicit.py · residual, jvp = jax.linearize(operator.residual, U); volume_over_dt[None] * dU + jvp(dU)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/implicit.py)
- 학습에 쓰는 법: 미분 가능한 암시적 시뮬 스텝에서 Jacobian 조립 없이 linearize 1회 + JVP 반복.
- 함정: jacobian_source 로 저차 근사 Jacobian 을 쓸 수 있으나 정확도·안정성 trade-off.

### [smdogroup/tacs](../../analyses/smdogroup__tacs.md)

- 근거: [src/TACSMatrixFreeMat.h · TACSMatrixFreeMat::mult](https://github.com/smdogroup/tacs/blob/3bd1f4dfc415aec3e58a2dec3d48219cb393635c/src/TACSMatrixFreeMat.h)
- 학습에 쓰는 법: 큰 구조 시뮬의 Krylov 풀이에서 전역 행렬 저장 생략

