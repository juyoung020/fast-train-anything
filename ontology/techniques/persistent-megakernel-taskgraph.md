# SM 당 지속 블록 1개(__launch_bounds__(WORKER_NUM_THREADS,1)) (`persistent-megakernel-taskgraph`)

- 분류: `kernel-structure`
- 병목: `gpu-idle`, `host-sync`, `launch-overhead`, `low-occupancy`, `memory-bandwidth`
- 사용 저장소: 4개

다른 이름: LLM 디코드 층 전체(RMSNorm·w13·w2·어텐션)를 하나의 메가커널/융합 GEMV로 / SM 당 지속 블록 1개(__launch_bounds__(WORKER_NUM_THREADS,1)) — blockIdx 로 작업자/스케줄러 역할 분리, 작업 그래프 전체를 커널 한 번에 실행 / 모델 전체 디코드 스텝을 하나의 지속 Triton 커널로(MegaTritonKernel) / 지속형 메가커널 + 장치 태스크 그래프 스케줄러

## 사례

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- 근거: [docs/getting-started/megakernel/megakernel.md · mega_triton_kernel](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/getting-started/megakernel/megakernel.md)
- 효과: claim: Qwen3-8B TP8 H800 디코드 5.49ms(cudagraph)→3.33ms; source: docs/getting-started/megakernel/megakernel.md; conditions: batch 1, ctx 512
- 학습에 쓰는 법: RL 롤아웃의 작은 배치 디코드에서 커널 경계 거품을 없앤다.

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [12_megakernel/README.md · End2end decode benchmark / MLP Benchmark](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/12_megakernel/README.md), [12_megakernel/mlp_gemv_cuda_v1.cu · 융합 GEMV](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/12_megakernel/mlp_gemv_cuda_v1.cu)
- 효과: claim: 'M=1 MLP: eager 22.26us → CUDA GEMV 15.40us(5090), H200 62.61 → 11.65us'; source: 12_megakernel/README.md; conditions: N=3072, K=1024
- 학습에 쓰는 법: 배치 작은 RL 정책 추론(행동 선택)을 층별 커널 대신 하나로 묶어 발사·HBM 왕복 제거
- 함정: M=256처럼 계산이 커지면 융합 이득이 사라지거나 역전(5090 Triton fused 48.61us > eager 47.35us)

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- 근거: [include/mirage/persistent_kernel/persistent_kernel.cuh · persistent_kernel / execute_worker / execute_scheduler](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh)
- 효과: claim: LLM 추론 지연 1.2×~6.7× 감소; source: README.md; conditions: 조건 미기재
- 학습에 쓰는 법: 작은 정책망 추론·환경 스텝처럼 커널이 많고 짧은 경우 발사·경계 동기화를 없애는 최종 형태
- 함정: 블록 수를 작업자 수의 배수로 맞추지 않으면 꼬리 지연(README 권고)
- 함정: sm90 에서 printf 초기화 전에 작업자를 띄우면 멈춤 — init_kernel 에서 먼저 설정

```
__global__ __launch_bounds__(WORKER_NUM_THREADS, 1) void persistent_kernel(RuntimeConfig config) {
  if (blockIdx.x < config.num_workers) {
    execute_worker(config);
  } else {
    execute_scheduler(config, -(SCHEDULERS_PER_BLOCK * config.num_workers));
  }
}
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/megakernel_impl.inl · megakernelImpl](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/megakernel_impl.inl), [src/mw/device/taskgraph.cpp · TaskGraph::getWork](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp)
- 학습에 쓰는 법: 환경 스텝의 수십 개 작은 단계를 커널 수십 번 대신 launch 1번으로, 노드 사이 의존은 장치 원자 카운터로
- 함정: 모든 시스템이 한 커널이라 가장 레지스터를 많이 쓰는 시스템이 전체 occupancy를 정함
- 함정: 노드 사이에는 전역 진행(cur_node_idx_) 대기가 있어 짧은 노드가 많으면 스핀(__nanosleep) 낭비

```
while (true) {
  WorkerState s = taskgraph.getWork(&node_data,&func_id,&node_id,&off);
  if (s == Exit) break;
  if (s == Loop) { __nanosleep(0); continue; }
  if (s == Run) dispatch(func_id, node_data, off);   // switch(func_id)
  taskgraph.finishWork(lane_executed);
}
```

