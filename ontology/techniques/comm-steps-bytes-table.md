# 알고리즘마다 "통신 단계 수"와 "회선 위 바이트"를 표로 두고 망 특성(지연/대역폭)에 맞춰 선택 (`comm-steps-bytes-table`)

- 분류: `algo-selection`
- 병목: `communication`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- 근거: [docs/algorithms.md · Communication steps / Bytes on the wire](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/algorithms.md)
- 학습에 쓰는 법: 직접 짜는 통신 패턴도 단계 수·바이트 두 지표로 먼저 비교한다

```
### allreduce_ring           Communication steps: P-1     Bytes on the wire: P*S
### allreduce_ring_chunked   Communication steps: 4*P     Bytes on the wire: 2*S
### allreduce_halving_doubling  Communication steps: 2*lg(P)  Bytes on the wire: 2*S
```

