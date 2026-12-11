# 선형 FE(K,M) 모드로 투영한 고유(속도·변형률) 좌표 비선형 ODE — 2차 결합 텐서 사전계산 (`intrinsic-modal-nonlinear-rom`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- 근거: [feniax/intrinsic/dq_common.py · contraction_gamma1 / contraction_gamma2 (einsum 'ijk,jk->i')](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dq_common.py), [feniax/intrinsic/couplings.py · Gamma1, Gamma2 결합 계수 계산](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/couplings.py)
- 효과: claim: 비선형 해석이 선형 Nastran 해와 비슷하거나 더 짧은 시간; source: README.md; conditions: 초고세장비 항공기 예제
- 학습에 쓰는 법: 유연 기체 동역학을 몇백 개 모드 좌표 2차 ODE 로 바꿔 RL 환경 스텝을 einsum 몇 번으로 만든다.
- 함정: 결합 텐서는 모드 수 Nm 의 세제곱 메모리(300 모드면 2,700만 원소, 추정)
- 함정: 모드 절단 정확도는 Nastran sol 400 과 대조로 확인

```
res = jnp.einsum("ijk,jk->i", gamma1, jnp.tensordot(q1, q1, axes=0))
```

