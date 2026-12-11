# 작은 블록(nVar 4~6) 희소 행렬 GPU 커널에서 블록당 여러 행을 묶어(~128 스레드) 워프 빈칸·낮은 점유율 제거 (`batched-rows-per-block-spmv`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`, `uncoalesced-access`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/src/linear_algebra/CSysMatrixGPU.cu · BlockLDU_SpMV_kernel / ApplyJacobiPreconditionerKernel](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- 학습에 쓰는 법: 개체당 상태가 작은 GPU 환경 커널은 개체 하나당 블록이 아니라 블록 하나에 여러 개체를 채워 점유율을 올린다
- 함정: 스레드→(행, 변수) 매핑이 nVar 간격이라 완전 stride-1은 아님(부분 coalescing) — 공유메모리 없이 얻는 절충

```
nVar is typically ~4-6, so one-row-per-block leaves most of a warp's lanes permanently idle
and caps occupancy at a few resident (mostly-empty) warps per SM, well before DRAM bandwidth is the limit.
constexpr unsigned long targetThreadsPerBlock = 128;
const auto rowsPerBlock = std::max<unsigned long>(1, targetThreadsPerBlock / nVar);
```

