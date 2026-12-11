# 전방 뉴턴은 Gauss-Newton 접선, 수반(adjoint)은 정확 접선 (`gauss-newton-forward-exact-adjoint`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/fast_assembly.py · skip_d2P / hessian kernel (Dirichlet-active point only)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/fast_assembly.py)
- 학습에 쓰는 법: 미분 가능 시뮬로 정책/설계를 학습할 때 전방 풀이엔 싼 근사 야코비안, 역전파엔 정확 야코비안을 쓴다.
- 함정: 근사 접선은 뉴턴 수렴 속도만 바꾸지만 수반 기울기는 정확 접선이어야 기울기 오차가 없다

