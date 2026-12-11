# 여러 벡터 내적(DotProdMulti)·선형결합을 그리드=nvec 커널 하나와 축소 버퍼 한 번 복사로 (`multi-reduction-single-launch`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [llnl/sundials](../../analyses/llnl__sundials.md)

- 근거: [src/nvector/cuda/nvector_cuda.cu · N_VDotProdMulti_Cuda (grid = nvec; dotProdMultiKernel<..., GridReducerAtomic>), N_VLinearCombination_Cuda, N_VEnableFusedOps_Cuda](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/cuda/nvector_cuda.cu)
- 학습에 쓰는 법: GMRES 직교화처럼 내적이 여러 개 필요한 곳에서 내적마다 동기화하지 말고 한 커널·한 동기로 끝낸다.
- 함정: 포인터 배열을 장치로 복사하는 FusedBuffer 준비 비용 — 벡터 수가 적으면 이득 작음

```
grid = nvec;
InitializeReductionBuffer(x, ZERO, nvec);
dotProdMultiKernel<sunrealtype, sunindextype, GridReducerAtomic>
```

