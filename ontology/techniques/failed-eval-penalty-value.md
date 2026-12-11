# 실패·발산한 시뮬은 목적값을 큰 값(value_if_failed)으로 두어 진화에서 자연 도태 (`failed-eval-penalty-value`)

- 분류: `gradient-free`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- 근거: [glennopt/base/individual.py · Individual.IsFailed](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/individual.py), [README.md · Why this tool?](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/README.md)
- 학습에 쓰는 법: RL 하이퍼파라미터 탐색에서 발산·NaN 실행을 예외로 멈추지 말고 벌칙 점수로 기록해 탐색을 계속.
- 함정: 벌칙값이 너무 크면 정규화(대리모델 스케일러)가 망가질 수 있음(추정)

