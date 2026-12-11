# 축소 결과용 장치/핀 호스트 버퍼를 크기 늘 때만 재할당, 핀 할당 실패 시 일반 메모리 (`pinned-reduction-buffer-reuse`)

- 분류: `memory-layout`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [llnl/sundials](../../analyses/llnl__sundials.md)

- 근거: [src/nvector/cuda/nvector_cuda.cu · InitializeReductionBuffer (reduce_buffer_dev, reduce_buffer_host, 'Allocate pinned memory on the host')](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/cuda/nvector_cuda.cu)
- 학습에 쓰는 법: 스텝마다 GPU 에서 스칼라(노름·보상 합)를 읽어야 하면 핀 버퍼를 재사용해 할당·전송 지연을 줄인다.

