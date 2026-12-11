# SSE 목적함수의 해석 기울기를 scipy minimize 에 제공 (`analytic-gradient-for-scipy`)

- 분류: `gradient-based`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- 근거: [SROMPy/optimize/Gradient.py · Gradient.evaluate](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Gradient.py), [SROMPy/optimize/Optimizer.py · scipy_gradient](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py)
- 학습에 쓰는 법: 유한차분 대신 해석 기울기로 반복 수를 줄인다.
- 함정: 기울기는 SSE 오차에만 제공

