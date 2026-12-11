# NCCL flight recorder(집합 통신 링버퍼 기록) + 온라인 설정 변경 추적 + 느린 랭크 탐지로 멈춤 원인 빠르게 찾기 (`collective-flight-recorder`)

- 분류: `diagnose`
- 병목: `gpu-idle`, `straggler`
- 사용 저장소: 1개

## 사례

### [ref/meta](../../analyses/ref__meta.md)

- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.4 Reliability](https://github.com/ref/meta/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2407.21783)
- 효과: claim: 54일 동안 계획 외 중단 419회(78% 하드웨어, GPU 30.1%, HBM3 17.2%)에도 유효 학습 시간 90% 이상, 수동 개입 3회; source: https://arxiv.org/abs/2407.21783; conditions: 16K H100
- 학습에 쓰는 법: 큰 작업의 행(hang)·느림을 랭크 단위로 지목.
- 함정: 한낮 온도로 처리량 1-2% 일변동, 동기 전력 변동 수십 MW

