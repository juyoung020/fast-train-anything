# 성능 개선은 전후 수치로 증명하고 고정 가능한 수치(상한·인코딩 횟수·캡)는 코드 옆 테스트로 박기 (`pin-gain-with-test`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [M-BSquared/CorvusGCS](../../analyses/M-BSquared__CorvusGCS.md)

- 근거: [.opencode/agents/perf.md · ## How you work (Measure first / Prove it)](https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/.opencode/agents/perf.md)
- 학습에 쓰는 법: 핫루프 최적화(호출 횟수·할당 수·동기화 횟수)를 카운터 테스트로 고정해 회귀를 막는다

