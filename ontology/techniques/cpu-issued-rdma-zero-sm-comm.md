# RDMA PostSend 를 CPU 스레드가 발행해 통신에 GPU SM 0개 사용 (`cpu-issued-rdma-zero-sm-comm`)

- 분류: `communication-overlap`
- 병목: `communication`, `compute-bound`
- 사용 저장소: 1개

## 사례

### [stepfun-ai/StepMesh](../../analyses/stepfun-ai__StepMesh.md)

- 근거: [README.md · NetSend/NetRecv Threads, RDMATransport](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/README.md)
- 학습에 쓰는 법: 통신 커널이 GEMM SM 을 뺏지 않게 한다.
- 함정: CPU 가 경로에 들어가므로 CPU-free 는 아님

