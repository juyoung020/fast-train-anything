# PCIe·NVLink·NIC 토폴로지 그래프를 탐색해 링·트리 경로와 채널 수를 정함 (`topology-aware-channel-search`)

- 분류: `multi-device`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/graph/search.cc · 그래프 탐색](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/search.cc), [src/graph/topo.cc · 토폴로지 구성](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/graph/topo.cc), [docs/contrib/architecture/learning/en/topology-and-tuning.md · topology and tuning](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/contrib/architecture/learning/en/topology-and-tuning.md)
- 학습에 쓰는 법: 다중 GPU RL 학습 전 토폴로지 확인(nvidia-smi topo -m)으로 PCIe 만 있는 소비자 보드의 통신 상한을 먼저 계산한다
- 함정: 문서는 nvidia-smi topo -m, nvbandwidth 로 하드웨어 대역폭을 먼저 확인하고 그다음 NCCL 설정을 보라고 함

