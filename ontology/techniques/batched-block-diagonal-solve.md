# 독립 소형 계 다수를 블록대각 CSR 로 모아 cuSOLVER 배치 QR(기호 분석 1회 재사용) (`batched-block-diagonal-solve`)

- 분류: `linear-algebra`
- 병목: `launch-overhead`, `low-occupancy`
- 사용 저장소: 1개

## 사례

### [llnl/sundials](../../analyses/llnl__sundials.md)

- 근거: [src/sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu · cusolverSpXcsrqrAnalysisBatched, cusolverSpDcsrqrsvBatched (nblock, blockrows, blocknnz)](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/sunlinsol/cusolversp/sunlinsol_cusolversp_batchqr.cu)
- 학습에 쓰는 법: 환경 N 개의 암시적 적분 선형계(모양 같음)를 블록대각 배치 하나로 풀어 GPU 를 채운다.
- 함정: 희소 구조가 바뀌면 기호 분석을 다시 해야 함(재사용 불가 주석)

