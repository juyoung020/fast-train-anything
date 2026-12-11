# 참고 문서: How To Scale Your Model (jax-ml/scaling-book)
출처: https://jax-ml.github.io/scaling-book/ (저장소 jax-ml/scaling-book 173fb08; 저장소 기록은 다른 에이전트 작성)
- bf16 matmul 계산 묶임 조건: 토큰 배치 > 240 (대부분 TPU). 생성 단계 B_crit 120/240.
- MXU 채우려면 가중치 차원 256 배수(v6e 이전 128).
- v6e int8/int4 는 bf16 대비 2x/4x, TPU7x fp8 2x.
- TPU 사양표: v5p 96GiB HBM, 2.8e12 B/s, 4.59e14 bf16 FLOP/s; TPU7x 192GiB, 7.4e12 B/s, 2.31e15.
- Adam+순수 DP 최대 모델 ≈ HBM/10 (v5p 약 9B).
- FSDP/DP 통신 묶임: 장치당 배치 < 2550/M_X. TP: Y > M_Y·F/2550 (보통 8~16-way). 최적 FSDP X = sqrt(B/F · M_X/M_Y · N). FSDP+TP 로 칩당 약 100 토큰까지.
- 포드 간 순수 DP 는 포드당 배치 ≥ 73k 토큰.
- GPU: H100 노드 내 450GB/s(실측 370 넘기 어려움), 노드 간 400GB/s, SHARP 실측 약 30% 개선, DP/ZeRO 는 GPU 당 약 2500 토큰 필요.
연결 기법: per-chip-batch-comm-roofline, roofline-analysis, pad-to-multiple-bound-shapes
