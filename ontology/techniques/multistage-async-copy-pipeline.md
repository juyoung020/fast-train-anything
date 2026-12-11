# 주석 붙은 루프를 생산자(적재)·소비자(계산) 단계로 나눈 소프트웨어 파이프라인으로 재작성(버퍼 다중 버전 floormod 인덱싱) (`multistage-async-copy-pipeline`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `latency-bound`, `memory-bandwidth`, `register-pressure`
- 사용 저장소: 14개

다른 이름: Pallas emit_pipeline — max_concurrent_steps 만큼 GMEM→SMEM 비동기 복사를 띄워 두는 다중 버퍼 파이프라인(2는 점유율, 4~6은 메모리 활용) / T.Pipelined(num_stages) 한 줄로 전역→공유 복사를 다단 비동기화(cp.async/TMA 자동 선택) / cp.async 2~4단 / TMA 3단 파이프라인 / cp.async 다단(4단) 전역→공유 파이프라인 + 공유→레지스터 이중 버퍼 / cp.async 로 전역→공유 다단(stages) 파이프라인, 레지스터 이중 버퍼와 겹치기 / cp.async.cg 16B 전역→smem 비동기 복사 + K_STAGE(2~4)단 링 + commit/wait_group / cp.async.cg(+L2 캐시 힌트) 다단 공유메모리 파이프라인, 공유메모리 패딩(SMEM_PAD_A/B)으로 ldmatrix 충돌 회피 / cp.async/TMA 다단(K_PIPE_MAX) 공유메모리 파이프라인과 mbarrier 기반 생산자-소비자 동기화 / full/empty mbarrier 링(최대 16단), 단 수 = (smem 용량 - 고정분)/단당 크기, 최소 3~4단 강제 / memcpy_async/cuda::pipeline 로 전역→공유 복사를 레지스터 거치지 않고 비동기·다단 / num_pipeline_stages-1 개 타일을 cp.async 로 미리 적재(commit/wait_group), A 는 ldmatrix 스위즐 패턴, 마지막 k 이후 단계는 마스크로 처리 / num_stages 로 컴파일러 소프트웨어 파이프라이너가 cp.async/TMA 다단 버퍼 생성 / 연속·정렬된 전역→공유 vector 전송을 nvgpu.device_async_copy(cp.async) 그룹으로 바꿔 비동기화(마스크 있는 0채움 처리) / 주석 붙은 루프를 생산자(적재)·소비자(계산) 단계로 나눈 소프트웨어 파이프라인으로 재작성(버퍼 다중 버전 floormod 인덱싱)

## 사례

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- 근거: [https://docs.nvidia.com/cuda/cuda-c-programming-guide/ · 4.13 Asynchronous Data Copies / 4.12 Pipelines](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/https://docs.nvidia.com/cuda/cuda-c-programming-guide/), [src/mma/mma_async_stage3.cu · mmaAsyncStage3Kernel (K_STAGE 3, CP_ASYNC_CG, CP_ASYNC_WAIT_GROUP)](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu), [src/common/ptx.h · CP_ASYNC_CG](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/common/ptx.h)
- 학습에 쓰는 법: 큰 배치 정책 GEMM·관측 인코더에서 다음 K 타일 적재를 계산과 겹친다
- 함정: .cg는 L1 우회(스트리밍), .ca는 L1 캐시 — 재사용 없는 GEMM 타일은 .cg
- 함정: L2::128B 프리페치 힌트는 CUDA 11.4+ 매크로 분기

```
#define CP_ASYNC_CG(dst, src, Bytes) \
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(Bytes))
...
CP_ASYNC_COMMIT_GROUP();
smem_store_idx = (smem_store_idx + 1) % K_STAGE;
```

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · Marlin (main loop, cp_async_wait<stages - 2>)](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 직접 쓴 학습용 GEMM·융합 커널에서 전역 읽기를 계산과 겹치는 기본 틀
- 함정: 두 파이프라인 길이를 짝수로 맞춰야 다음 반복이 항상 0번 단계에서 시작해 공유메모리 주소가 정적으로 풀림

```
const int STAGES = 4; // 4 pipeline stages fit into shared memory
for (int pipe = 0; pipe < stages;) {
  fetch_to_registers(k + 1, pipe % stages);
  fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
```

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- 근거: [cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu · MatrixMulAsyncCopyMultiStageLargeChunk](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu)
- 학습에 쓰는 법: Ampere+ GEMM·컨볼루션의 로드 지연 숨김

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [examples/cute/tutorial/sgemm_sm80.cu · gemm_device (cp_async_fence / cp_async_wait<K_PIPE_MAX-2>)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu), [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · load / mma (producer_acquire, consumer_wait, consumer_release)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [media/docs/cpp/pipeline.md · Async Pipeline](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/pipeline.md)
- 학습에 쓰는 법: GPU 시뮬·학습 커널에서 큰 입력 스트림은 다단 비동기 복사로 계산과 겹친다
- 함정: sm80 은 stage 수가 많을수록 공유메모리 증가 → CTA 수 감소. 보통 3~5단
- 함정: wgmma 는 비동기라 warpgroup_wait 전에 smem 버퍼를 풀면 안 됨

```
pipeline.producer_acquire(smem_pipe_write);
copy(tma_load_a.with(*tma_barrier, mcast_mask_a), tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage));
...
pipeline.consumer_wait(smem_pipe_read, barrier_token);
warpgroup_arrive(); cute::gemm(tiled_mma, ...); warpgroup_commit_batch();
warpgroup_wait<K_PIPE_MMAS>();          // 진행 중 wgmma 1개 허용
pipeline.consumer_release(smem_pipe_release);
```

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [src/s_tir/transform/inject_software_pipeline.cc · PipelineRewriter / PipelineBodyRewriter](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/transform/inject_software_pipeline.cc), [src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc · MultiLevelTilingObj::AddAsyncPipeline](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/schedule_rule/multi_level_tiling.cc)
- 학습에 쓰는 법: 직접 커널에서 K 루프 적재를 단계 수만큼 앞당기고 버퍼를 단계 수만큼 복제
- 함정: 비동기 복사를 지원하지 않는 아키텍처에선 stages 가 비어 생략

```
* \brief Rewriter for the body of the software pipeline. This pass inserts `floormod` to indices
* of the remapped tensor to select the version corresponding to the pipeline stage.
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [csrc/jit_kernels/heuristics/sm90.hpp · get_pipeline_config (smem_capacity = 232448, kNumMaxStages = 16)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp), [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · full_barriers / empty_barriers](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- 학습에 쓰는 법: 파이프라인 단 수는 smem 예산에서 계산하고 최소 단 수 미달 구성은 버린다
- 함정: empty 배리어 도착 수 = 멀티캐스트 CTA 수 × 수학 워프 수 — 틀리면 교착

```
const int num_stages = std::min((smem_capacity - smem_extra) / smem_per_stage, kNumMaxStages);
// To hide TMA latency, the stage count should be at least 3; for small matrices, at least 4
if (num_stages < 3 or (block_m * block_n < 128 * 192 and num_stages < 4)) continue;
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [02_matmul_sm80/matmul_v6.cu · load_AB (stage_id = k_iter % NUM_STAGES)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/matmul_v6.cu), [07_attention/README.md · v4 (cp.async 4-stage) / v6 (TMA 3-stage)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/07_attention/README.md)
- 효과: claim: 어텐션 v1 68.2% → v3(2단) 90.6% → v6(TMA 3단) 96.96% SOL; source: 07_attention/README.md; conditions: RTX 5090 400W
- 학습에 쓰는 법: 어텐션·GEMM 기반 정책망에서 HBM 적재를 계산 뒤로 숨긴다
- 함정: 4단이 3단보다 느린 경우도(5090 600W v4 vs v5) — 단 수는 실측으로

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- 근거: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md · plgpu.emit_pipeline (max_concurrent_steps)](https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md)
- 학습에 쓰는 법: JAX 커스텀 커널에서 단계 수를 2와 4~6 둘 다 측정
- 함정: 단계 수만큼 SMEM 증가 — 자동 튜닝 권장

```
Low values (e.g. 2) can sometimes achieve higher occupancy (due to lower SMEM usage) which can improve
throughput in ALU-heavy kernels ... Larger values (between 4 and 6) will work best for kernels that
can't take advantage of extra occupancy
```

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- 근거: [mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp · createAsyncGroups](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp)
- 학습에 쓰는 법: cp.async 는 레지스터를 거치지 않아 적재 중 레지스터 압력이 줄고 계산과 겹친다
- 함정: 비연속·마스크된 쓰기는 변환 불가 — 레지스터 경유 복사로 남음

```
/// Return "true" if the given vector transfer op is contiguous and suitable
/// for replacement with an async copy.
/// ... A vector.mask with a passthru is not
/// supported, since the async copy zero-fills the elements that it does not read.
```

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- 근거: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · cp_async_cg_A / global_to_share_one_stage_A](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- 학습에 쓰는 법: Marlin 과 같은 계열 파이프라인

```
"  @p cp.async.cg.shared.global" L2_CACHEHINT(128) " [%1], [%2], %3;"
```

### [modular/modular](../../analyses/modular__modular.md)

- 근거: [max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · multistage_mma (prefetch_init, async_copy_commit_group, async_copy_wait_group, make_ldmatrix_swizzle)](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo)
- 학습에 쓰는 법: Ampere 급 GPU 직접 GEMM 의 기본 파이프라인 형태
- 함정: FP8 + transpose_b=False 에선 B 스위즐 미지원(TODO KERN-1337)

```
# Prefetch (num_pipeline_stages - 1) stages. A stage past the last k tile
comptime for stage in range(num_pipeline_stages - 1):
    if stage < prefetch_iters:
comptime swizzle_a_pattern = make_ldmatrix_swizzle[...]
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- 근거: [examples/gemm/example_gemm.py · T.Pipelined](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm.py)
- 학습에 쓰는 법: 학습 커널을 DSL 로 쓰면 파이프라인·스위즐을 컴파일러가 맡음
- 함정: 스테이지 수는 공유메모리 용량·점유율과 맞바꿈 — 자동 튜닝으로 고름

```
for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
    T.copy(A[by * block_M, k * block_K], A_shared)
    T.copy(B[k * block_K, bx * block_N], B_shared)
    T.gemm(A_shared, B_shared, C_local)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [lib/Dialect/TritonGPU/Transforms/Pipeliner/SoftwarePipeliner.cpp · SoftwarePipeliner](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Pipeliner/SoftwarePipeliner.cpp), [lib/Dialect/TritonGPU/Transforms/Pipeliner/WGMMAPipeline.cpp · WGMMA 파이프라인](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Pipeliner/WGMMAPipeline.cpp)
- 학습에 쓰는 법: Triton 커널은 num_stages 를 튜닝 축에 넣어 메모리 지연 숨김을 컴파일러에 맡긴다
- 함정: stage 수를 늘리면 공유메모리가 늘어 동시 블록 수가 준다 — 튜너로 탐색

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/quantization/marlin/marlin_template.h · Marlin (wait_for_stage, fetch_to_shared, start_pipes)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h)
- 학습에 쓰는 법: 메모리 바운드 커널은 다음 타일 적재를 현재 타일 계산 뒤에 숨긴다
- 함정: 레지스터 이중 버퍼 때문에 동시에 날아가는 적재는 stages-2 개뿐
- 함정: 파이프라인 길이를 짝수로 맞춰 다음 반복이 인덱스 0에서 시작하게 해야 모든 공유메모리 주소가 정적이 된다

```
// We only have `stages - 2` active fetches since we are double buffering
cp_async_wait<stages - 2>();
__syncthreads();
...
if (k == b_sh_wr_iters - 2) {
  fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
  pipe++; wait_for_stage();
}
matmul(k, pipe - (k >= b_sh_wr_iters - 2 ? 1 : 0));
```

