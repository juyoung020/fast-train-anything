# KV 블록처럼 잘게 쪼개진 H2D 복사를 CUDA 복사 엔진 대신 GPUDirect RDMA NIC 로 (`gdr-rdma-swap-in`)

- 분류: `communication-overlap`
- 병목: `gpu-idle`, `pcie-transfer`
- 사용 저장소: 1개

다른 이름: KV 블록처럼 잘게 쪼개진 H2D 복사를 CUDA 복사 엔진 대신 GPUDirect RDMA NIC 로 — PCIe 를 채우고 SM 을 쓰지 않음; 층별로 forward 와 겹침

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [doc/inference_deployment_qa.md · How is the cache-related overhead overlapped away?](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md)
- 학습에 쓰는 법: 작은 조각 다수의 호스트→GPU 전송은 복사 엔진 효율이 낮다 — 묶거나 RDMA 경로.

