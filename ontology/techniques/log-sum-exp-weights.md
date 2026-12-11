# 로그 영역 가중치와 log-sum-exp (`log-sum-exp-weights`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/smc/particles.py · Particles._logsum](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/particles.py)
- 학습에 쓰는 법: 중요도 가중치·소프트맥스 정규화를 로그 영역에서 계산해 언더플로 방지
- 함정: 정렬을 매번 수행(O(N log N)) — max 만 필요하므로 불필요한 비용(추정)

