# 워프 특화에서 메모리(적재) 스레드에 레지스터를 적게(기본 40) 주고 나머지를 계산 스레드들에 균등 분배 (`warpgroup-register-reallocation`)

- 분류: `registers-occupancy`
- 병목: `register-pressure`
- 사용 저장소: 5개

다른 이름: TMA 워프 40개, 수학 워프 232~248개로 레지스터 재할당 / setmaxnreg 로 생산자 워프 레지스터 반납(40/24)·소비자에 재할당(232/240) / setmaxnreg로 생산자 워프그룹 레지스터를 줄이고 소비자(누산기)에 몰아주기 / 생산자 decrease_registers<32>, 소비자 increase_registers<160> / 워프 특화에서 메모리(적재) 스레드에 레지스터를 적게(기본 40) 주고 나머지를 계산 스레드들에 균등 분배

## 사례

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [kernels/attention/mha_h100/mha_h100.cu · warpgroup::decrease_registers<32> / increase_registers<160>](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu)
- 학습에 쓰는 법: 로더 워프 레지스터를 반납해 계산 워프 타일을 키운다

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

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · kNumTMARegisters / kNumMathRegisters](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- 학습에 쓰는 법: 생산자-소비자 분리 커널에서 생산자 레지스터 반납은 거의 공짜 이득

```
constexpr uint32_t kNumTMARegisters = 40;
constexpr uint32_t kNumMathRegisters = kNumMathThreads == 128 ? 248 : 232;
cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();   // TMA 워프
cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();    // 수학 워프
```

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md · emit_pipeline_warp_specialized (memory_registers)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md)
- 학습에 쓰는 법: 직접 CUDA 에선 setmaxnreg 로 생산자 워프그룹 레지스터를 줄이고 소비자에 몰아준다
- 함정: 스필이 보이면 값을 조정 — 계산 쪽 누산 타일이 크면 메모리 쪽을 더 줄임

```
`memory_registers` controls how many registers to allocate to the memory thread. The remaining registers
are partitioned evenly among the compute threads. The default value is 40 and should be adjusted up or
down depending on whether register spills are encountered.
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · warpgroup_reg_dealloc / warpgroup_reg_alloc](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- 학습에 쓰는 법: 누산기 타일이 큰 커널(m64n256 fp32 = 스레드당 128 레지스터)에서 스필 없이 큰 타일을 쓰게 한다
- 함정: 블록 전체 레지스터 예산(__launch_bounds__(NUM_THREADS)) 안에서만 재분배 가능

```
constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
warpgroup_reg_dealloc<num_regs>();      // producer
...
constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
warpgroup_reg_alloc<num_regs>();        // consumer
```

