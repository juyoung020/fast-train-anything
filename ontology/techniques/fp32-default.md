# 데이터 정밀도 기본 fp32(16/64 선택) (`fp32-default`)

- 분류: `precision`
- 병목: `fp64-throughput`, `instruction-throughput`, `memory-bandwidth`, `memory-capacity`, `numerical-drift`
- 사용 저장소: 6개

다른 이름: GPU 경로 FP32, 특이점 컷오프 상수 RCUT / GPU 는 real_type=Float32 권장, 리터럴 f0 접미사로 타입 안정 / JAX 기본 float32 / VLM 패널 좌표·유도속도를 float32 로 / 기본 float32, freq > 10000 이면 x64 요구 / 데이터 정밀도 기본 fp32(16/64 선택)

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · precision: Literal[16, 32, 64] = 32](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- 학습에 쓰는 법: 적합도 평가처럼 정밀도 민감도가 낮은 대량 평가는 fp32 를 기본으로.
- 함정: turbo·bumper 는 16비트 미지원

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/VLM.py · VLM (docstring)](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/VLM.py), [RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py · settings.floating_point_precision](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py)
- 학습에 쓰는 법: 대형 영향계수 행렬은 FP32 로 메모리를 절반으로 줄이고 최종 계수만 검증 데이터와 대조
- 함정: float16 도 선택 가능하다고 적혀 있으나 정확도 검증 근거는 없음

```
# By default in Vortex_Lattice, VLM performs calculations based on panel coordinates with float32 precision.
# The user may also choose to use float16 or float64, but be warned that the latter can be memory intensive.
mach = np.array(mach,dtype=np.float32)
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/sim/sim.py · Sim.__init__ (freq > 10_000 and not jax_enable_x64)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py)
- 학습에 쓰는 법: 정밀도 정책을 dt 에 연결해 명시적으로 검사.

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · RCUT/RCUT2 ("TODO verify that these thresholds are correct for single precision floats")](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- 학습에 쓰는 법: 소비자 GPU 에서 FP32 로 두되 특이점 컷오프·평활(Vatistas sigma) 상수를 정밀도에 맞게 검증.
- 함정: FP32 에서 컷오프 임계값 검증이 TODO 로 남음

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [docs/src/heterogeneous.md · real_type ... GPU workflows typically benefit from setting this to Float32](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- 학습에 쓰는 법: FP32 전환 시 모든 상수·초기조건을 eltype 기반으로 써서 몰래 FP64 승격 방지
- 함정: dt=1.0 같은 Float64 리터럴이 시간을 Float64 로 승격 — dt=1(정수) 권장

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- 근거: [envs/core/simulators/fighterplane/dynamics.py · update](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/dynamics.py)
- 학습에 쓰는 법: 소비자 GPU 기본 정밀도.

