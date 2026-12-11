# 초기·경계조건을 출력 재매개화(u0 + (1-e^{-(t-t0)})·N)로 정확히 만족시켜 조건 손실 제거 (`hard-constraint-reparam`)

- 분류: `problem-structure`
- 병목: `ill-conditioning`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NeuroDiffGym/neurodiffeq](../../analyses/NeuroDiffGym__neurodiffeq.md)

- 근거: [neurodiffeq/conditions.py · IVP.enforce, DirichletBVP.enforce, IBVP1D.enforce](https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/conditions.py)
- 학습에 쓰는 법: 정책·가치 출력에 물리 제약(작동기 한계, 종단 조건)을 구조로 박아 벌점 항·튜닝을 없앤다
- 함정: 복잡한 형상·불규칙 경계는 재매개화 설계가 어렵다(IrregularBoundaryCondition 별도)

```
return u_0 + (1 - torch.exp(-t + self.t_0)) * output_tensor
return u_0 * (1 - t_tilde) + u_1 * t_tilde + (1 - torch.exp((1 - t_tilde) * t_tilde)) * output_tensor
```

