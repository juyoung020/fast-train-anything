# 필요한 출력 변수만 솔버 안에서 계산·저장, 긴 실험은 구간 처음·끝만 저장(store_first_last) (`output-variable-subset`)

- 분류: `data-pipeline`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm/src/pybamm/solvers/idaklu_solver.py · IDAKLUSolver output_variables / store_first_last](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py)
- 학습에 쓰는 법: 롤아웃 기록은 학습에 쓰는 관측·보상만 장치 안에서 추려 저장
- 함정: store_first_last 면 Hermite 보간이 꺼지고 구간 내 질의는 선형 보간으로 떨어짐

```
output_variables : List of variables to calculate and return. If none are specified then
    the complete state vector is returned (can be very large)
```

