# 프로토콜 후보마다 성능 함수(지연+크기/대역폭)를 추정해 크기 구간별로 최적 프로토콜 선택 (`alpha-beta-cost-model-select`)

- 분류: `algo-selection`
- 병목: `communication`, `latency-bound`, `network-bandwidth`
- 사용 저장소: 3개

다른 이름: NIC 속도(sysfs)·NVLink 유무로 통신 시간 추정해 겹치기 분할 선택 / 지연+바이트/대역폭 비용 표로 알고리즘·프로토콜·채널 수를 메시지마다 선택 / 프로토콜 후보마다 성능 함수(지연+크기/대역폭)를 추정해 크기 구간별로 최적 프로토콜 선택

## 사례

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- 근거: [python/triton_dist/kernels/nvidia/comm_perf_model.py · estimate_reduce_scatter_time_ms / get_nic_gbps_per_gpu](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/comm_perf_model.py), [python/triton_dist/kernels/nvidia/gemm_perf_model.py · gemm perf model](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/gemm_perf_model.py)
- 학습에 쓰는 법: 통신·GEMM 시간 모델로 겹치기 청크 크기·SM 분할을 정한다.
- 함정: /sys/class/net/*/speed 를 못 읽으면 0 반환 — 경고만

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/tuning/ring.cc · generalBandwidths / generalLatencies 계산](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc), [src/tuning/tuning.cc · 비용 표 조회](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tuning.cc), [docs/contrib/architecture/learning/en/math-and-performance.md · estimated time = latency + bytes/effective bandwidth](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/docs/contrib/architecture/learning/en/math-and-performance.md)
- 학습에 쓰는 법: 자체 통신(헤일로·리플레이 동기화)도 크기별로 지연형/대역폭형 경로를 alpha+n/beta 로 골라 둔다
- 함정: 사용자 문서는 NCCL_ALGO/PROTO/MIN_CTAS 강제는 한 벤치에서 좋아도 다른 곳에서 나빠질 수 있다고 경고

```
float busBw = bw * comm->graphs[algo].nChannels;
if (proto == NCCL_PROTO_LL) busBw = std::min(llMaxBw, busBw * .5);
if (proto == NCCL_PROTO_LL128)
  busBw = std::min(busBw * (0.92 /*120.0/128.0*/), nChannels * perChMaxRingLL128Bw);
generalBandwidths[c][algo][proto] = busBw * comm->nRanks / nSteps;
generalLatencies[c][algo][proto] += (nSteps - nInterSteps) * intraLat + nInterSteps * interLat;
```

### [openucx/ucx](../../analyses/openucx__ucx.md)

- 근거: [src/ucp/proto/proto_select.c · proto select](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/proto/proto_select.c), [src/ucp/proto/proto_perf.c · ucp_proto_perf](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/proto/proto_perf.c)
- 학습에 쓰는 법: 데이터 전송 경로(복사/공유/제로카피)를 크기 구간별로 미리 계산한 표로 고른다

