# stas00/ml-engineering

## 개요
대형 모델 학습 공학 공개 책. 가장 값진 코드: `compute/accelerator/benchmarks/mamf-finder.py`(v4).

## 속도 주장(실측 표, BF16)
| GPU | MAMF | MSMF | 이론 | 형상 |
|---|---|---|---|---|
| H100 SXM | 853 (86.2%) | 786 (79.5%) | 989 | 2816x1536x40960 |
| H200 SXM | 850 (85.9%) | 755 (76.3%) | 989 | 1536x2816x40960 |
| B300 SXM | 1892 (84.1%) | 1519 (67.5%) | 2250 | 10752x14336x3072 |

## 기법
- `achievable-peak-measurement`: 매 반복 `l2_cache.zero_()`(256MiB) + `C.copy_(C_rand)` 후 이벤트 기록, 버스트 전체를 큐잉하고 마지막에 한 번 동기화. 반복마다 동기화하면 1.6–19% 손해(형상 따라)·작은 형상 편향.
- `wave-quantization-tile-select`: 128B 정렬, (128,256) 타일 배수, 타일 수 = SM 수 배수. K는 연산 강도만 결정.
- `background-telemetry-sampler`: 20 ms 전력·클록 샘플 스레드.
- `straggler-rank-detection`: gpu-straggler-finder.py.

## 학습에 쓰는 법
MFU 분모는 MSMF. 정책망·배치 크기를 SM·타일 배수로.

## 출처
- https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py
- https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/README.md
