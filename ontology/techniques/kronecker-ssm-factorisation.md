# 상태공간 공분산을 isotropic(스칼라×공유 행렬)·blockdiag(차원별 블록 vmap)·matfree 로 분해 (`kronecker-ssm-factorisation`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/_probdiffeq/ssm_impl_isotropic.py · IsotropicLatentCond](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_isotropic.py), [probdiffeq/_probdiffeq/ssm_impl_blockdiag.py · BlockDiagLatentCond (func.vmap(revert_conditional))](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_blockdiag.py), [probdiffeq/_probdiffeq/ssm_impl_matfree.py · state_space_model_matfree](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_matfree.py)
- 학습에 쓰는 법: d 차원 상태의 (d·ν)² 공분산 대신 ν² 하나 또는 d 개의 ν² 블록만 다뤄 고차원 신경 ODE·필터의 비용을 O(d³) 에서 O(d) 수준으로
- 함정: isotropic 은 모든 ODE 차원에 같은 사전분포 가정(TS0 등 일부 선형화와만 호환)

```
revert_vmap = func.vmap(revert_conditional)
cholesky = func.vmap(cholesky_util.sum_of_sqrtm_factors)(R_stack)
```

