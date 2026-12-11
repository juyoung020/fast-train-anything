# 텔레메트리 기록·재생·비교(diff/compare/report) (`record-replay-telemetry`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [shanselman/gputaskman](../../analyses/shanselman__gputaskman.md)

- 근거: [src/gputaskman/record.py · record](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/record.py), [src/gputaskman/replay.py · replay](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/replay.py), [src/gputaskman/compare.py · compare](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/compare.py)
- 학습에 쓰는 법: 학습 실행의 GPU 사용 기록을 남겨 설정 변경 전후를 같은 지표로 비교한다.

