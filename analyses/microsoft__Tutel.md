# microsoft/Tutel

- URL: https://github.com/microsoft/Tutel
- commit: `f6610fd55b6b694ad9f033306b87cf37468f87c3`
- relevance: core

## 개요

Microsoft MoE 라이브러리. 실행 중 병렬화(DP/EP/MP) 무비용 전환(adaptive_r), all-to-all 과 전문가 FFN 을 쪼개 겹치기(a2a_ffn_overlap_degree), 노드 내→노드 간 2단계(2DH) all-to-all, 희소 dispatch JIT 커널.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| 4.96x and 5.75x speedup of a single MoE layer over 16 and 2,048 A100 GPUs | A100 | 16 / 2048 GPU | 5.75 x speedup |

## 기법

### adaptive-moe-parallelism-switch — 매 반복 adaptive_r 로 DP/EP/MP 조합을 바꿔도 가중치 재배치 비용이 없게 배치

- 분류 `parallelism-model`, 병목 load-imbalance, communication
- 근거: [tutel/impls/moe_layer.py · adaptive_r](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/moe_layer.py)
- 학습에 쓰는 법: 라우팅 부하가 바뀌는 MoE 에서 단계별로 통신이 적은 병렬화 선택.

### hierarchical-2d-all-to-all — 2DH all-to-all — 노드 안(NVLink)에서 먼저 모으고 노드 간은 큰 메시지로 한 번

- 분류 `communication-overlap`, 병목 communication, network-bandwidth
- 근거: [tutel/impls/communicate.py · use_2dh / local_size](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/communicate.py)
- 함정: nproc_per_node 가 노드의 실제 GPU 수와 같아야 함, 규모 클 때만 이득
- 학습에 쓰는 법: 수백 GPU 이상 EP 에서 작은 메시지 다수를 줄임.

### expert-parallel-all-to-all — all-to-all 과 전문가 FFN 을 용량 축으로 degree 조각 나눠 파이프라인 겹침

- 분류 `communication-overlap`, 병목 communication, gpu-idle
- 근거: [tutel/impls/overlap.py · a2a_ffn_overlap_forward](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/overlap.py)

```
split_size = input.shape[split_dim] // a2a_ffn_overlap_degree
input_split = input.split(split_size, dim=split_dim)
```
- 학습에 쓰는 법: EP 통신을 전문가 계산 뒤에 숨긴다.

## 메모

- 최근 README 는 추론 서빙 위주로 바뀜.
