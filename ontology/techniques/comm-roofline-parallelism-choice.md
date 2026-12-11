# 집합 통신 비용식(AllGather/ReduceScatter ≈ B/W, AllReduce 2배)으로 DP·FSDP·TP·EP 범위를 정량 결정 (`comm-roofline-parallelism-choice`)

- 분류: `parallelism-model`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- 근거: [sharding.md · AllGather time depends only on array size and bandwidth, not number of devices](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/sharding.md), [gpus.md · DP/ZeRO need ~2500 tokens per GPU; TP comm-bound when Y > F/2475](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/gpus.md), [training.md · X_opt = sqrt(B/F · M_X/M_Y · N) (최적 FSDP 크기)](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/training.md)
- 학습에 쓰는 법: 다중 GPU RL 학습에서 GPU당 배치가 임계값 아래면 TP·FSDP 대신 DP+더 큰 배치, 통신 겹치기 가정 확인
- 함정: H100 NVLink 명목 450GB/s지만 실제 370GB/s 넘기 어려움
- 함정: SHARP 이론 2배, 실측 약 30% 개선
- 함정: MoE는 임계 배치가 E/k배

```
Takeaway: Data parallelism and ZeRO sharding require a per-GPU batch size of about 2500 tokens
to be compute-bound on an H100 or B200 ...
Takeaway: Tensor parallelism over an axis of size Y ... becomes communication-bound when Y > F / 2475
```

