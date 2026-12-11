# 슬라이스 하나가 죽으면 잡 재시작 없이 남은 슬라이스로 계속(재구성 수십 초), 복구 중 약 97% 처리량 (`slice-granularity-elastic-training`)

- 분류: `multi-device`
- 병목: `gpu-idle`, `straggler`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2507.06261 · Training Infrastructure: slice-granularity elasticity](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2507.06261)
- 효과: claim: tens of seconds lost per interruption; ~97% throughput while recovering; vs 10+ min without elasticity; source: https://arxiv.org/abs/2507.06261; conditions: TPUv5p 8960-chip pods, 장애 시간당 여러 번
- 학습에 쓰는 법: 대규모 학습에서 장애 시 재스케줄 대기(10분+)를 없앤다

