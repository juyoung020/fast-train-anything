# 랭크별 GPU 선택(rank % gpu_per_node) + 작은 matmul·QR·SVD로 CUDA 컨텍스트 예열 (`gpu-context-warmup`)

- 분류: `measurement`
- 병목: `launch-overhead`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/utils/gpu.py · gpu_device / gpu_warmup](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/gpu.py)
- 학습에 쓰는 법: 측정 전 cuBLAS/cuSOLVER 핸들·컨텍스트 생성 비용을 미리 치워 첫 호출이 타이밍에 섞이지 않게 한다

