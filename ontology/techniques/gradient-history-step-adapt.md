# 연속 경사 방향이 같으면 스텝 ×1.25, 뒤집히면 ÷1.15 (`gradient-history-step-adapt`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개

## 사례

### [idaholab/raven](../../analyses/idaholab__raven.md)

- 근거: [ravenframework/Optimizers/stepManipulators/GradientHistory.py · GradientHistory._growth / _shrink](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/stepManipulators/GradientHistory.py)
- 학습에 쓰는 법: 잡음 섞인 경사 최적화의 학습률을 방향 일관성으로 자동 조절.

