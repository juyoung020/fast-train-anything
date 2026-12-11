# 사용자 교정을 rust/RULES.md 에 한 문장 규칙으로 쌓아 모든 에이전트 프롬프트에 포함, 정체(stall) 감지 시 멈추고 사용자에게 질문 (`agent-rules-file`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/rules.rs · add / load](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/rules.rs), [skills/rust-anything/SKILL.md · Never loosen a verdict to turn it green](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/skills/rust-anything/SKILL.md)
- 학습에 쓰는 법: 학습 최적화 세션에서 사용자가 지적한 규칙(예 FP32 허용, 결정성 필수)을 파일로 남겨 다음 커널에도 적용한다
- 함정: trend.stalled: port.rs 3번 연속 변경에 맞는 케이스 증가 0이면 편집 중단

