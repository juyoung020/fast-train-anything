# VLM 패널 좌표·유도속도를 float32 로 (`fp32-default`)

- 분류: `precision`
- 병목: `fp64-throughput`, `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 3개

다른 이름: GPU 경로 FP32, 특이점 컷오프 상수 RCUT / GPU 는 real_type=Float32 권장, 리터럴 f0 접미사로 타입 안정 / VLM 패널 좌표·유도속도를 float32 로

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/VLM.py · VLM (docstring)](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/VLM.py), [RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py · settings.floating_point_precision](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py)
- 학습에 쓰는 법: 대형 영향계수 행렬은 FP32 로 메모리를 절반으로 줄이고 최종 계수만 검증 데이터와 대조
- 함정: float16 도 선택 가능하다고 적혀 있으나 정확도 검증 근거는 없음

```
# By default in Vortex_Lattice, VLM performs calculations based on panel coordinates with float32 precision.
# The user may also choose to use float16 or float64, but be warned that the latter can be memory intensive.
mach = np.array(mach,dtype=np.float32)
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · RCUT/RCUT2 ("TODO verify that these thresholds are correct for single precision floats")](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- 학습에 쓰는 법: 소비자 GPU 에서 FP32 로 두되 특이점 컷오프·평활(Vatistas sigma) 상수를 정밀도에 맞게 검증.
- 함정: FP32 에서 컷오프 임계값 검증이 TODO 로 남음

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [docs/src/heterogeneous.md · real_type ... GPU workflows typically benefit from setting this to Float32](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- 학습에 쓰는 법: FP32 전환 시 모든 상수·초기조건을 eltype 기반으로 써서 몰래 FP64 승격 방지
- 함정: dt=1.0 같은 Float64 리터럴이 시간을 Float64 로 승격 — dt=1(정수) 권장

