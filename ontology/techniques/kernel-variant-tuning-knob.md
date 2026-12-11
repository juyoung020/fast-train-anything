# 정확산술상 동일한 커널 변형(HalfSweep/FullSweep/FullSweepGlobal)을 설정으로 선택 (`kernel-variant-tuning-knob`)

- 분류: `autotuning`
- 병목: `low-occupancy`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [src/solvers/dgsem/dgsem.jl · struct HalfSweep / FullSweep / FullSweepGlobal](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/dgsem.jl), [docs/src/heterogeneous.md · tuning = Tuning(flux_differencing_kernel = FullSweep())](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md)
- 학습에 쓰는 법: 같은 물리를 계산 중복(플럭스 2배) vs 공유메모리 교환으로 짠 두 커널을 두고 장비별 선택
- 함정: HalfSweep 은 최근 NVIDIA 에서 대체로 빠름, FullSweep 은 변수 적고 차수 높거나 MI210 등 구형에서 경쟁력(문서)
- 함정: 변형 간 결과는 반올림 수준에서 다름

