# ref/microsoft

- URL: https://arxiv.org/abs/2306.10209
- commit: `0`
- relevance: core

## 개요

DeepSpeed 논문 — ZeRO++, Ulysses, Domino 의 코드 없는 요약(코드는 deepspeedai__DeepSpeed 기록).

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| up to 2.16x better throughput at 384 GPU scale | unknown | 384 GPU | 2.16 x speedup |

## 기법

### zeropp-quantized-hierarchical — ZeRO++ — 블록 양자화 all-gather, 노드 안에 가중치 사본 두는 재매핑(hpZ), all-to-all 기반 양자화 기울기 평균

- 분류 `parallelism-data`, 병목 communication, network-bandwidth
- 근거: [https://arxiv.org/abs/2306.10209 · ZeRO++](https://arxiv.org/abs/2306.10209)
- 효과: 통신량 4배 감소, 384 GPU 최대 2.16x (저대역 클러스터)
- 학습에 쓰는 법: 느린 망·작은 GPU당 배치에서 ZeRO-3.

### ulysses-a2a-sequence-parallel — Ulysses — 시퀀스 축 분할, 어텐션 전후 all-to-all 로 헤드 축으로 바꿔 계산

- 분류 `parallelism-model`, 병목 communication, activation-memory
- 근거: [https://arxiv.org/abs/2309.14509 · DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509)
- 효과: 기존 대비 4배 긴 시퀀스를 2.5배 빠르게; 시퀀스·장치 비례 증가 시 통신량 일정 ()
- 함정: 병렬도 ≤ 헤드 수
- 학습에 쓰는 법: 긴 문맥 학습.

### tp-batch-split-overlap — Domino — 배치를 독립 조각으로 나눠 한 조각의 TP 통신을 다른 조각 계산과 겹침

- 분류 `communication-overlap`, 병목 communication
- 근거: [https://arxiv.org/abs/2409.15241 · Domino](https://arxiv.org/abs/2409.15241)
- 효과: Megatron-LM 대비 최대 1.3x (DGX-H100)
- 학습에 쓰는 법: TP 통신 숨기기.

## 메모

- Phi 보고서 인프라 절·MSCCL 은 읽지 못함(mscclpp 기록으로 대체).
