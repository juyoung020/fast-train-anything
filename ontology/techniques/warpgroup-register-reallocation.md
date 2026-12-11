# setmaxnreg 로 생산자 워프 레지스터 반납(40/24)·소비자에 재할당(232/240) (`warpgroup-register-reallocation`)

- 분류: `registers-occupancy`
- 병목: `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp · LoadRegisterRequirement / MmaRegisterRequirement](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp)
- 학습에 쓰는 법: 로드 전담 워프는 레지스터가 거의 필요 없으니 반납해 누산 워프의 타일을 키운다
- 함정: 총합이 SM 레지스터 파일(64K)을 넘으면 실행 실패 — 워프그룹 수×128스레드×레지스터 합 계산 필요

```
static constexpr uint32_t LoadRegisterRequirement = !HeavyRegisterPressure ? 40 : 24;
static constexpr uint32_t MmaRegisterRequirement = !HeavyRegisterPressure ? 232 : 240;
if (Producer) cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
else          cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
```

