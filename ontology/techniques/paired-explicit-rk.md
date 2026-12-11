# 안정성 다항식 최적화로 만든 PERK(쌍 명시 RK) 다중률 적분 (`paired-explicit-rk`)

- 분류: `algo-selection`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/time_integration/paired_explicit_runge_kutta/paired_explicit_runge_kutta.jl · AbstractPairedExplicitRK / calculate_cfl](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/time_integration/paired_explicit_runge_kutta/paired_explicit_runge_kutta.jl), [src/time_integration/paired_explicit_runge_kutta/polynomial_optimizer.jl · bisect_stability_polynomial (Convex+ECOS 확장)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/time_integration/paired_explicit_runge_kutta/polynomial_optimizer.jl)
- 학습에 쓰는 법: 스펙트럼에 맞춰 최적화한 명시 RK 로 스텝당 허용 dt 를 키워 RHS 호출 수 절감
- 함정: dt_opt 를 반드시 제공해야 함

