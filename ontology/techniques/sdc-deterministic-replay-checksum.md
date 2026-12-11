# 지표가 수상한 스텝을 결정적으로 즉시 재실행하고 장치별 중간 체크섬을 비교해 조용한 데이터 손상(SDC) 장치를 몇 분 안에 특정 (`sdc-deterministic-replay-checksum`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2507.06261 · split-phase SDC detection](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2507.06261), [https://arxiv.org/abs/2312.11805 · Training Infrastructure: SDC](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2312.11805)
- 효과: claim: ~0.25% of steps replayed, 6% genuine corruption; SDC every week or two at Gemini scale; source: https://arxiv.org/abs/2507.06261; conditions: Gemini 2.5/1.0 학습
- 학습에 쓰는 법: 결정적 학습 스텝을 갖추면 하드웨어 오류를 재실행으로 판별

