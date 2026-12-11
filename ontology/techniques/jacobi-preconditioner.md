# 대각 역수(0 은 1 로) Jacobi 전처리 — 조립 경로는 diags, 행렬 없는 경로는 원소곱 (`jacobi-preconditioner`)

- 분류: `linear-algebra`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [nasa/puma](../../analyses/nasa__puma.md)

- 근거: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.assemble_Amatrix](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- 학습에 쓰는 법: 계수 대비가 큰 확산 문제의 가장 싼 전처리.
- 함정: 전도도 0 셀 대각 0 → 1 로 바꿔 나눗셈 방지

