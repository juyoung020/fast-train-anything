# 링크가 밀리면 상태 메시지는 최신 사본만 먼저 보내고 오래된 것은 버림(+mavlinkX 압축, RADIO_STATUS 흐름제어) (`freshest-state-first`)

- 분류: `data-pipeline`
- 병목: `network-bandwidth`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [TetherLRS/TetherLRS](../../analyses/TetherLRS__TetherLRS.md)

- 근거: [README.md · optionally the freshest copy of state messages first when the link falls behind](https://github.com/TetherLRS/TetherLRS/blob/329048bf2b9ab6716df661a1686e5668e90d39dc/README.md)
- 학습에 쓰는 법: 비동기 액터-학습기 사이 대역폭이 모자랄 때 가중치·상태는 최신 사본만 덮어쓰기 전송해 지연을 묶는다

