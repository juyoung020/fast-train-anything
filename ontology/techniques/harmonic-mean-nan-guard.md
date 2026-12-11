# 이웃 둘 다 k=0 일 때 조화평균 0/0 NaN 을 조립 직후 nan_to_num 으로 0 처리 (`harmonic-mean-nan-guard`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [nasa/puma](../../analyses/nasa__puma.md)

- 근거: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.assemble_Amatrix (np.nan_to_num)](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- 학습에 쓰는 법: 계수 평균에서 0/0 이 생기는 시뮬 조립은 NaN 가드를 한 곳에 둔다.

