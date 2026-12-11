# 분해(QR/LU)와 평가 행렬을 초기화 때 미리 계산, 매 스텝은 적용만 (`offline-operator-precompute`)

- 분류: `linear-algebra`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precice/precice](../../analyses/precice__precice.md)

- 근거: [src/mapping/BatchedRBFSolver.hpp · 생성자 주석 'allocates device memory and computes the LU decompositions', computeEvaluationOffline](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/BatchedRBFSolver.hpp)
- 학습에 쓰는 법: 고정 기하에서 반복되는 매핑·보간은 factor-apply 분리로 스텝당 비용 최소화
- 함정: 평가 행렬 사전 저장은 메모리 사용 증가

