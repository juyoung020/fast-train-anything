# float32 반복해의 잔차 바닥을 고려한 허용오차·정체 판정 (`precision-aware-tolerance`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/jax_amg_solver.py · config tolerance 1e-6(f64) / 5e-6 / 2e-4(mixed), component-wise tolerance](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- 학습에 쓰는 법: 혼합 정밀도 시뮬 내부 풀이는 정밀도별 도달 가능한 잔차 바닥에 맞춰 허용오차를 정하고, 축별 하중 비중으로 성분별 판정한다.
- 함정: f32 에서 f64 허용오차를 요구하면 반복 한도까지 헛돈다(코멘트: 깊이 6 큐브가 1000회에서 11배 모자람)

```
# How far above the tolerance a stalled residual sits.  A Krylov method in
# float32 cannot push the residual below roughly the condition number times the ...
```

