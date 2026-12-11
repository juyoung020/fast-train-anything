# num_stages 로 컴파일러 소프트웨어 파이프라이너가 cp.async/TMA 다단 버퍼 생성 (`multistage-async-copy-pipeline`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 4개 · 씨앗 목록에 없는 새 기법

다른 이름: cp.async 다단(4단) 전역→공유 파이프라인 + 공유→레지스터 이중 버퍼 / cp.async 로 전역→공유 다단(stages) 파이프라인, 레지스터 이중 버퍼와 겹치기 / cp.async/TMA 다단(K_PIPE_MAX) 공유메모리 파이프라인과 mbarrier 기반 생산자-소비자 동기화 / num_stages 로 컴파일러 소프트웨어 파이프라이너가 cp.async/TMA 다단 버퍼 생성

## 사례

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

