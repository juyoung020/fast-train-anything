# 같은 모델을 준정상(저충실도)~비정상 rVPM(고충실도)로 전환 (`variable-fidelity-switch`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- 근거: [src/FLOWUnsteady_simulation_types_quasisteady.jl · quasi-steady 시뮬 타입](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation_types_quasisteady.jl), [src/FLOWUnsteady_vehicle_vlm_quasisteady.jl · QVLMVehicle](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_vehicle_vlm_quasisteady.jl)
- 학습에 쓰는 법: 학습 초반·대량 탐색은 저충실도, 검증·미세조정은 고충실도로 같은 인터페이스

