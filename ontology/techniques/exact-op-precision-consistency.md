# 같은 결정을 내리는 연산들은 같은 정밀도(fp32)로 통일, 근사 top-k 대신 정확 top-k — 약간의 효율 손해 감수 (`exact-op-precision-consistency`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [ref/anthropic](../../analyses/ref__anthropic.md)

- 근거: [https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues · approximate top-k bug](https://github.com/ref/anthropic/blob/0000000000000000000000000000000000000000/https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
- 학습에 쓰는 법: RL 샘플링·평가 경로에서 근사 연산 사용 전 배치 크기별 대조 테스트.
- 함정: xla_allow_excess_precision 기본 true 가 일부 연산만 fp32 로 올림
- 함정: 근사 연산 오류는 배치 크기·설정·디버그 도구에 따라 나타났다 사라짐 — 평가가 못 잡음

