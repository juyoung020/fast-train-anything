# 섬 단위 수면(속도 임계 이하가 일정 시간 지속되면 제외) (`island-sleeping`)

- 분류: `contact-collision`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- 근거: [src/dynamics/solver/islands/sleeping.rs · sleep_threshold / time_to_sleep](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/islands/sleeping.rs)
- 학습에 쓰는 법: 정지한 물체 무리는 솔버·광역 단계에서 제외
- 함정: 학습용 RL 에선 수면 상태가 정책 행동과 엮여 비결정성·응답 지연을 만들 수 있음(추정)

