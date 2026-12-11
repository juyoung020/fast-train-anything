# 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송 (`ring-allreduce-bandwidth-optimal`)

- 분류: `parallelism-data`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/general/all_reduce.cuh · ncclGenkRun_AllReduce_Ring_Flow](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/general/all_reduce.cuh), [src/tuning/ring.cc · nSteps = 2*(nRanks-1)](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc)
- 학습에 쓰는 법: 데이터 병렬 그래디언트 동기화의 기본, 큰 버킷일수록 링이 대역폭 상한에 붙는다
- 함정: 지연항이 랭크 수에 비례 → 노드가 많고 메시지가 작으면 트리(log2 노드) 가 이김

