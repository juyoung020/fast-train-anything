# 필요한 출력 변수만 솔버 안에서 계산·저장, 긴 실험은 구간 처음·끝만 저장(store_first_last) (`output-variable-subset`)

- 분류: `postprocessing-reduction`
- 병목: `memory-bandwidth`, `memory-capacity`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: track 옵션('all'/'default'/'none'/필드 튜플)으로 이력에 기록할 상태만 선택해 이력 배열 크기 축소 / 필요한 출력 변수만 솔버 안에서 계산·저장, 긴 실험은 구간 처음·끝만 저장(store_first_last)

## 사례

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- 근거: [src/fmdtools/analyze/history.py · History.init_att (get_sub_include(att, track)) / init_dicthist](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/analyze/history.py), [src/fmdtools/define/container/base.py · BaseContainer.get_track / default_track](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/define/container/base.py)
- 학습에 쓰는 법: 롤아웃 기록은 학습·지표에 쓰는 필드만 사전 할당해 저장(전체 상태 로그 금지)
- 함정: 기록 안 한 변수는 이후 분석·분류에 쓸 수 없음

```
sub_track = get_sub_include(att, track)
if sub_track:
    self[att] = init_dicthist(val, timerange, sub_track)
```

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm/src/pybamm/solvers/idaklu_solver.py · IDAKLUSolver output_variables / store_first_last](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py)
- 학습에 쓰는 법: 롤아웃 기록은 학습에 쓰는 관측·보상만 장치 안에서 추려 저장
- 함정: store_first_last 면 Hermite 보간이 꺼지고 구간 내 질의는 선형 보간으로 떨어짐

```
output_variables : List of variables to calculate and return. If none are specified then
    the complete state vector is returned (can be very large)
```

