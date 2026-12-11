# pytorch/gloo 분석

커밋 f516f7802acd854a69deea3dd91639709384d890 · relevance partial

## 개요
PyTorch CPU 집합 통신 백엔드. 알고리즘 표(docs/algorithms.md)가 핵심 교재: P=프로세스 수, S=버퍼 크기.

| 알고리즘 | 단계 | 바이트 |
|---|---|---|
| ring | P-1 | P·S |
| ring_chunked | 4P | 2S |
| halving_doubling | 2·lg P | 2S |

## 기법
- **세그먼트 겹치기 링** (`gloo/allreduce.cc::ring`): 청크를 최소 2P 세그먼트로, 한 세그먼트 전송 중 다른 세그먼트 감산. 세그먼트 상한은 메모리·캐시 때문.
- **halving-doubling**: 고지연 망에 유리(단계 수 log).
- **NUMA·IRQ 고정, TSO** (docs/latency.md): 일화로 TSO 없이 10Gb/s@CPU100% vs TSO 40Gb/s@CPU30%.

## 학습에 쓰는 법
CPU 분산 RL(액터 다수)의 동기화·데이터 로더 프로세스 NUMA 고정.

## 출처
- https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/algorithms.md
- https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/gloo/allreduce.cc
- https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/latency.md
