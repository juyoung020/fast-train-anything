# 표본 위치는 무작위 시험, 확률 가중만 최적화(순차) vs 공동 최적화 선택 (`sequential-variable-split`)

- 분류: `problem-structure`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- 근거: [SROMPy/optimize/Optimizer.py · get_optimal_params(joint_opt=False, num_test_samples=500)](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py)
- 학습에 쓰는 법: 변수 일부를 고정·샘플링하고 나머지만 최적화하면 문제가 작고 볼록에 가까워진다.

