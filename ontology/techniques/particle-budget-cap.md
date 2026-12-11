# 최대 입자 수 사전 할당 + 정적 입자 매 스텝 제거 (`particle-budget-cap`)

- 분류: `memory-layout`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- 근거: [src/FLOWUnsteady_simulation.jl · max_particles = Int(1e5)](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl), [src/FLOWUnsteady_vehicle_vlm_unsteady.jl · generate_static_particle_fun (remove_particle 역순 루프)](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_vehicle_vlm_unsteady.jl)
- 학습에 쓰는 법: 동적으로 늘어나는 개체(입자·투사체)는 상한 고정 버퍼로
- 함정: 상한 초과 시 동작은 FLOWVPM 쪽 — 사용자 설정 필요

