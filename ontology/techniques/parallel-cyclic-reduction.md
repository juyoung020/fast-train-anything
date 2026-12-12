# 순차 3중대각 대신 순환 축소 (`parallel-cyclic-reduction`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `low-occupancy`
- 사용 저장소: 1개

다른 이름: 라인 암시적 블록 3중대각 전처리를 Thomas 대신 순환 축소로

## 사례

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/core/linalg.py · factor_cyclic_reduction / solve_cyclic_reduction](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/linalg.py), [src/jaxrans/solvers/preconditioners.py · line_implicit_j](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/preconditioners.py)
- 효과: claim: Newton 스텝 136 → 21.5 ms(RAE 2822), 186 → 127 ms(M6 135k); source: CHANGELOG.md; conditions: A100, 해는 반올림 수준 동일
- 학습에 쓰는 법: 순차 재귀(3중대각·스캔)는 GPU에서 순환 축소/연관 스캔으로 병렬화.

