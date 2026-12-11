# 증강 라그랑지안/페널티 외부 루프 — 페널티 ×5 증가, 내부 허용오차 ε←max(ε, βε) 점진 강화 (`alm-penalty-tolerance-schedule`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- 근거: [rust/src/alm/alm_optimizer.rs · AlmOptimizer (penalty_update_factor 5.0, epsilon_tolerance 1e-6, with_inner_tolerance_update_factor)](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/alm/alm_optimizer.rs)
- 학습에 쓰는 법: 제약 RL(라그랑지안 승수)에서 승수 갱신과 내부 정확도를 함께 스케줄.
- 함정: 제약 위반이 θ 비율만큼 줄지 않을 때만 페널티를 올린다(불필요한 악조건 방지).

