# 기체 화학종 변수를 해석적으로 소거해 뉴턴 선형계 크기를 화학종 수 (`reduced-element-space-newton`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: 기체 화학종 변수를 해석적으로 소거해 뉴턴 선형계 크기를 화학종 수(수백~2000+)에서 원소·활성 응축상 수(수~십수 개)로 축소하고 사전 할당 행렬 버퍼를 인플레이스 재사용

## 사례

### [nasa/cea](../../analyses/nasa__cea.md)

- 근거: [source/equilibrium.f90 · EqSolver_assemble_matrix](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · EqSolver_solve](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- 학습에 쓰는 법: 다종 화학반응·열역학 평형 시뮬레이션이나 CFD 결합 연소 모델에서 O(N_species^3) 대신 O(N_elem^3) 비용으로 평형 조성을 푼다.
- 함정: 응축상 활성 집합 변경이나 미량 원소 소멸로 축소 행렬이 특이해질 수 있으므로 correct_singular에서 원소 축소·복원 로직이 필수임

```
G => soln%G(:num_eqn, :num_eqn+1)
do i = 1, ne
    tmp = nj_linear * A_g(:, i)
    do j = 1, ne
        G(r, c) = dot_product(tmp, A_g(:, j))
```

