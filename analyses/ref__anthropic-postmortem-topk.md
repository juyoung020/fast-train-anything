# ref/anthropic

- URL: https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues
- commit: `0`
- relevance: partial

## 개요

Anthropic 사후 분석 — XLA:TPU 근사 top-k 와 bf16/fp32 혼재 정밀도로 특정 배치 크기에서만 틀린 토큰.

## 기법

### exact-op-precision-consistency — 같은 결정을 내리는 연산들은 같은 정밀도(fp32)로 통일, 근사 top-k 대신 정확 top-k — 약간의 효율 손해 감수

- 분류 `verification`, 병목 correctness-risk
- 근거: [https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues · approximate top-k bug](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
- 함정: xla_allow_excess_precision 기본 true 가 일부 연산만 fp32 로 올림
- 함정: 근사 연산 오류는 배치 크기·설정·디버그 도구에 따라 나타났다 사라짐 — 평가가 못 잡음
- 학습에 쓰는 법: RL 샘플링·평가 경로에서 근사 연산 사용 전 배치 크기별 대조 테스트.

