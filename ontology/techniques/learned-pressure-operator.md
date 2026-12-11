# 압력 포아송 풀이를 신경 연산자로 대체(실행 중 솔버 교체 가능) (`learned-pressure-operator`)

- 분류: `model-reduction`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [neural_operators/training_utils.py · train_pressure_operator](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/neural_operators/training_utils.py), [solver/pure_functions/step.py · step_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py)
- 학습에 쓰는 법: 환경 내부 가장 비싼 선형 풀이를 학습된 근사로 대체하고 정답 솔버로 주기 검증.
- 함정: 학습 데이터는 같은 솔버로 생성(generate_training_data), 분포 밖 형상에서 오차

