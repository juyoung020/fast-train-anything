# 클러스터 1x2/2x1 TMA 멀티캐스트, 단 1웨이브 이하면 비활성 (`tma-multicast-cluster`)

- 분류: `async-pipelining`
- 병목: `memory-bandwidth`
- 사용 저장소: 4개

다른 이름: 2-CTA 클러스터(cta_group::2) MMA 와 워프그룹 병렬 / TMA 기술자(descriptor) 프리페치와 클러스터 멀티캐스트 로드 / 스레드블록 클러스터 안에서 같은 A/B 타일을 TMA 멀티캐스트로 한 번만 읽기 / 클러스터 1x2/2x1 TMA 멀티캐스트, 단 1웨이브 이하면 비활성

## 사례

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [kernels/gemm/educational_b200/level_09.cu · Level 09](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/level_09.cu)
- 효과: claim: 1050 → 1285 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: B200 4096^3
- 학습에 쓰는 법: Blackwell 에서 두 SM 이 한 MMA 를 나눠 입력 로드 절반

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · prefetch_tma_descriptor / mcast_mask_a](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu · multicast 예제](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu)
- 학습에 쓰는 법: 같은 A 행 블록을 쓰는 이웃 CTA 들이 L2 왕복 없이 한 번의 로드를 공유
- 함정: 클러스터 크기가 크면 스케줄 유연성이 떨어지고 일부 SM 이 놀 수 있음

```
cute::prefetch_tma_descriptor(mainloop_params.tma_load_a.get_tma_descriptor());
copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a), ...);  // 클러스터 내 여러 CTA 에 한 번에
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [csrc/jit_kernels/heuristics/sm90.hpp · disable_multicast / cluster_m, cluster_n 루프](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp)
- 학습에 쓰는 법: 큰 GEMM 에서만 멀티캐스트

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · load_async_multicast / arrive_cluster (mapa.shared::cluster)](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- 학습에 쓰는 법: 같은 가중치 타일을 여러 SM이 읽는 큰 배치 GEMM에서 L2→SM 트래픽을 클러스터 크기만큼 줄인다
- 함정: empty 배리어 도착 수가 num_consumers*CLUSTERS — 다른 CTA 소비자 모두가 놓아줘야 재사용

```
"cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
...
"mapa.shared::cluster.u32  remAddr32, %0, %1;\n"
"mbarrier.arrive.shared::cluster.b64  _, [remAddr32], %2;\n"
```

