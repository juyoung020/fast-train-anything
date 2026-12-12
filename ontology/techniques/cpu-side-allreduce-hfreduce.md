# PCIe A100 클러스터에서 기울기를 D2H(GDRCopy) 후 CPU SIMD 로 노드 내 리덕션, IB 로 노드 간 allreduce (`cpu-side-allreduce-hfreduce`)

- 분류: `parallelism-data`
- 병목: `communication`, `pcie-transfer`
- 사용 저장소: 1개

다른 이름: PCIe A100 클러스터에서 기울기를 D2H(GDRCopy) 후 CPU SIMD 로 노드 내 리덕션, IB 로 노드 간 allreduce — NVLink 없는 노드에서 NCCL 보다 빠름

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2408.14158 · HFReduce](https://arxiv.org/abs/2408.14158)
- 효과: claim: 노드 간 6.3~8.1 GB/s vs NCCL 1.6~4.8 GB/s; source: https://arxiv.org/abs/2408.14158; conditions: 186 MiB, 16~1,440 GPU
- 학습에 쓰는 법: GPU 간 고속 링크 없는 소비자급 다중 GPU 에서 리덕션을 CPU 로 옮겨 GPU 를 계산에.
- 함정: 메모리 트래픽이 데이터의 24배 — 호스트 메모리 대역이 상한.

