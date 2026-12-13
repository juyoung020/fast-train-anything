# In warp specialization give producer (load) threads few registers (default 40) and split the rest evenly among consumer threads (`warpgroup-register-reallocation`)

- Category: `registers-occupancy`
- Bottleneck: `register-pressure`
- Repositories: 5

Also known as: In warp specialization give the memory (load) thread few registers (default 40) and split the rest evenly across compute threads / Producer decrease_registers<32>, consumer increase_registers<160> / Reallocate registers to 40 for TMA warps and 232-248 for math warps / Return producer-warp registers with setmaxnreg (40/24) and reassign them to consumers (232/240) / Shrink producer-warpgroup registers with setmaxnreg and give them to the consumers (accumulators)

## Cases

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [kernels/attention/mha_h100/mha_h100.cu · warpgroup::decrease_registers<32> / increase_registers<160>](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu)
- Use in training: Loader warps give back registers so compute warps get larger tiles

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp · LoadRegisterRequirement / MmaRegisterRequirement](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp)
- Use in training: Load-only warps need almost no registers, so return them to enlarge the accumulating warps' tiles
- Pitfalls: Launch fails if the total exceeds the SM register file (64K) - must compute warpgroups x 128 threads x registers

```
static constexpr uint32_t LoadRegisterRequirement = !HeavyRegisterPressure ? 40 : 24;
static constexpr uint32_t MmaRegisterRequirement = !HeavyRegisterPressure ? 232 : 240;
if (Producer) cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
else          cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · kNumTMARegisters / kNumMathRegisters](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- Use in training: In producer-consumer split kernels, giving back producer registers is a nearly free win

```
constexpr uint32_t kNumTMARegisters = 40;
constexpr uint32_t kNumMathRegisters = kNumMathThreads == 128 ? 248 : 232;
cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();   // TMA warps
cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();    // math warps
```

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md · emit_pipeline_warp_specialized (memory_registers)](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md)
- Use in training: In hand-written CUDA, use setmaxnreg to shrink producer warpgroup registers and give them to consumers
- Pitfalls: Adjust if spills appear — with large compute-side accumulator tiles, cut the memory side further

```
`memory_registers` controls how many registers to allocate to the memory thread. The remaining registers
are partitioned evenly among the compute threads. The default value is 40 and should be adjusted up or
down depending on whether register spills are encountered.
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · warpgroup_reg_dealloc / warpgroup_reg_alloc](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- Use in training: Allows large tiles without spills in kernels with large accumulator tiles (m64n256 fp32 = 128 registers per thread)
- Pitfalls: Redistribution is possible only within the whole-block register budget (__launch_bounds__(NUM_THREADS))

```
constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);
warpgroup_reg_dealloc<num_regs>();      // producer
...
constexpr int num_regs = (num_consumers == 1 ? 256 : (num_consumers == 2 ? 240 : 160));
warpgroup_reg_alloc<num_regs>();        // consumer
```

