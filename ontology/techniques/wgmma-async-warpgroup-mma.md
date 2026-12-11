# Hopper wgmma — 128스레드 워프그룹이 smem 기술자로 비동기 MMA, commit/wait 로 겹치기 (`wgmma-async-warpgroup-mma`)

- 분류: `tensor-cores`
- 병목: `register-pressure`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp · mma (warpgroup_arrive / warpgroup_commit_batch / warpgroup_wait)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp), [examples/cute/tutorial/hopper/wgmma_tma_sm90.cu · wgmma 예제](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)
- 학습에 쓰는 법: H100 학습 커널은 wgmma 를 써야 텐서코어 정격에 근접, mma.sync 는 절반 수준(추정:)
- 함정: SS(둘 다 smem)/RS(A 레지스터) 변형 선택 — RS 는 A 변환(혼합 정밀) 시 유리

```
warpgroup_arrive();
cute::gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), accum);
warpgroup_commit_batch();
warpgroup_wait<K_PIPE_MMAS>();
```

