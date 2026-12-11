# 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송 (`ring-allreduce-bandwidth-optimal`)

- 분류: `parallelism-data`
- 병목: `communication`, `memory-roundtrip`, `network-bandwidth`
- 사용 저장소: 2개

다른 이름: 랭크당 청크 하나 + 청크를 세그먼트(최소 2P)로 나눠 전송·감산 이중 버퍼 겹치기 / 링 all-reduce(reduce-scatter + all-gather)로 랭크 수와 무관하게 2(n-1)/n 바이트만 전송

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/general/all_reduce.cuh · ncclGenkRun_AllReduce_Ring_Flow](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/general/all_reduce.cuh), [src/tuning/ring.cc · nSteps = 2*(nRanks-1)](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc)
- 학습에 쓰는 법: 데이터 병렬 그래디언트 동기화의 기본, 큰 버킷일수록 링이 대역폭 상한에 붙는다
- 함정: 지연항이 랭크 수에 비례 → 노드가 많고 메시지가 작으면 트리(log2 노드) 가 이김

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- 근거: [gloo/allreduce.cc · ring](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/gloo/allreduce.cc)
- 학습에 쓰는 법: CPU 다중 프로세스 학습(분산 액터·학습자) 그래디언트 평균에서 세그먼트 크기 상한으로 캐시 적중을 유지
- 함정: maxSegmentSize 를 원소 크기 배수로 내림해야 반올림 후 상한을 넘지 않음(코드 주석의 10→12 예)
- 함정: 짧은 수신이 미초기화 바이트를 노출하지 않게 스크래치를 0 초기화

```
// we split up a chunk into multiple segments (>= 2), and
// ensure we have one segment in flight while computing a reduction
// on the other. The segment size has an upper bound to minimize
// memory usage and avoid poor cache behavior.
const size_t numSegments = roundUp(std::max((totalBytes + (maxSegmentBytes - 1)) / maxSegmentBytes,
    (size_t)context->size * 2), (size_t)context->size);
```

