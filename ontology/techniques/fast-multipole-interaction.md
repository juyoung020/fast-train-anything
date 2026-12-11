# N체 입자 상호작용을 FMM(p=4, ncrit=50, θ=0.4)으로 O(N) (`fast-multipole-interaction`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- 근거: [src/FLOWUnsteady_simulation.jl · vpm_UJ = vpm.UJ_fmm / vpm_fmm = vpm.FMM(; p=4, ncrit=50, theta=0.4, …)](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl)
- 학습에 쓰는 법: 다수 개체 상호작용(군집·입자 센서)을 전수 O(N²) 대신 다중극 근사로
- 함정: 직접 합(vpm.UJ_direct)과 선택 가능 — 소규모에선 직접합이 빠를 수 있음(추정)
- 함정: FMM 구현은 별도 저장소(FLOWVPM/ExaFMM)

