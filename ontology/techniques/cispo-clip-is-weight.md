# 토큰 업데이트 대신 중요도 가중치를 클립(stop-grad)해 모든 토큰이 기울기에 기여 (`cispo-clip-is-weight`)

- 분류: `optimizer-design`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [ref/minimax](../../analyses/ref__minimax.md)

- 근거: [https://arxiv.org/abs/2506.13585 · CISPO](https://github.com/ref/minimax/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2506.13585)
- 효과: claim: DAPO 성능에 스텝 50%로 도달; source: https://arxiv.org/abs/2506.13585; conditions: Qwen2.5-32B AIME24
- 학습에 쓰는 법: 낮은 확률 반성 토큰이 클립돼 사라지는 문제를 막는다.
- 함정: 하한 없음(ε_low 크게), ε_high 만 조정

