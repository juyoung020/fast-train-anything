# 중첩 반복 대신 방정식 전체 동시 풀이 (`equation-oriented-simultaneous-solve`)

- 분류: `problem-structure`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [paper/paper.md · sequential vs equation-oriented 비교 문단](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/paper/paper.md), [turboflow/axial_turbine/performance_analysis.py · compute_single_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/choking_criterion.py · evaluate_choking](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/choking_criterion.py)
- 학습에 쓰는 법: 시뮬 안의 내부 반복(평형·트림·초크)을 바깥 반복으로 감싸지 말고 잔차로 합쳐 한 번의 뉴턴 계열 풀이로 처리하면 스텝당 함수 평가 수가 준다
- 함정: 초기값이 나쁘면 큰 연립계가 통째로 실패하므로 초기값 전략(재사용·LHS)이 짝으로 필요
- 함정: 초크(choking) 조건도 잔차 방정식으로 넣어야 하며 모델마다 독립변수 집합이 달라짐

```
# paper.md: sequential formulation ... multiple nested iterations ...
# unreliable convergence and prolonged execution times ...
# equation-oriented formulation solves a larger set of equations simultaneously
```

