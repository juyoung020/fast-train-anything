# jax-ml/scaling-book — "How to Scale Your Model" (루프라인으로 병렬화 결정하기)

## 개요
DeepMind 저자들이 쓴 LLM 확장 교과서 원본. 장: roofline, tpus, gpus, sharding, transformers, training, applied-training, inference, applied-inference, profiling, jax-stuff. 모든 결정을 "산술 강도 vs 하드웨어 임계값" 부등식으로 바꾼다.

## 핵심 정량 규칙 (원문 takeaway)
| 규칙 | 값 | 장 |
|---|---|---|
| bf16 matmul 계산 한계 조건 | 토큰 배치 > 240(TPU v5e), ≈280(H100) | roofline, inference |
| int8 가중치 + bf16 계산 | 배치 > 120 | roofline |
| Adam + 순수 DP 최대 파라미터 | HBM/10 | training |
| DP·ZeRO 계산 한계 | GPU당 ≈2500 토큰(H100/B200) | gpus |
| TP 통신 한계 | Y > F/2475 → 노드 안 TP만 | gpus |
| 최적 FSDP 크기 | X_opt = sqrt(B/F · M_X/M_Y · N) | training |
| 노드 안 AllGather | ≈ B/450e9 (H100), 실측 NVLink ≈370GB/s | gpus |
| SHARP | 이론 2배, 실측 ≈30% | gpus |
| 생성 단계 어텐션 | 강도 낮고 상수 → 항상 메모리 한계 | inference |
| 블록 remat | 층 입력만 저장, 층당 체크포인트 1개 | transformers |

## 기법
- **roofline-analysis**: Intensity(matmul)=BDF/(BD+DF+BF) → B ≪ D,F이면 ≈B.
- **comm-roofline-parallelism-choice**: AllGather 시간은 장치 수와 무관, 배열 크기/대역폭.
- **zero-redundancy-optimizer**, **selective-activation-checkpoint**, **prefill-decode-disaggregation**.

## 반면교사
배치를 시퀀스 수로 세면 임계값 판단이 틀린다(토큰 수 기준).

## 학습에 쓰는 법
RL 학습에서 "GPU가 노는" 원인을 루프라인으로 먼저 분류: 정책 업데이트 미니배치(상태 수)가 임계 배치(≈수백)보다 작으면 텐서코어는 원천적으로 놀고, 해결책은 미니배치 키우기·여러 업데이트 묶기·작은 MLP 메가커널. 다중 GPU는 GPU당 배치 2500 토큰 규칙으로 DP 한계를 본다.

## 출처
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/roofline.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/inference.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/gpus.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/training.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/sharding.md
- https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/transformers.md
