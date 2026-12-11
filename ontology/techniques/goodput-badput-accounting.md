# 총 시간 중 생산적 학습 비율(goodput)과 초기화·데이터·체크포인트·중단 손실(badput) 분해, 이상 스텝 시간 편차 기록 (`goodput-badput-accounting`)

- 분류: `measurement`
- 병목: `measurement-error`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [docs/guides/monitoring_and_debugging/monitor_goodput.md · enable_goodput_recording / monitor_goodput](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/monitoring_and_debugging/monitor_goodput.md)
- 학습에 쓰는 법: 스텝 시간만 보지 말고 컴파일·평가·저장 포함 벽시계 대비 학습 비율을 보고.

