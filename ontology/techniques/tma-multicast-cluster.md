# TMA 기술자(descriptor) 프리페치와 클러스터 멀티캐스트 로드 (`tma-multicast-cluster`)

- 분류: `async-pipelining`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · prefetch_tma_descriptor / mcast_mask_a](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu · multicast 예제](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu)
- 학습에 쓰는 법: 같은 A 행 블록을 쓰는 이웃 CTA 들이 L2 왕복 없이 한 번의 로드를 공유
- 함정: 클러스터 크기가 크면 스케줄 유연성이 떨어지고 일부 SM 이 놀 수 있음

```
cute::prefetch_tma_descriptor(mainloop_params.tma_load_a.get_tma_descriptor());
copy(mainloop_params.tma_load_a.with(*tma_barrier, mcast_mask_a), ...);  // 클러스터 내 여러 CTA 에 한 번에
```

