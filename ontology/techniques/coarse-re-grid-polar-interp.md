# 고정된 거친 Re 격자(10k~3.2M)의 사전 계산/디스크 캐시된 T1 폴라 사이를 보간해 임의 Re 폴라를 고속 생성 (`coarse-re-grid-polar-interp`)

- 분류: `memory-layout`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- 근거: [airfoileditor/model/polar_set.py · re_grid_values](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/polar_set.py), [airfoileditor/model/polar_set.py · RE_GRID_T2](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/polar_set.py)
- 학습에 쓰는 법: 매 스텝 변화하는 레이놀즈 수·마하수 조건에서 공력 풀이기를 다시 돌리지 않고 로그 간격 격자 캐시 보간으로 평가 비용을 상수화한다.
- 함정: 천이·박리 거동이 급변하는 저레이놀즈 구간에서는 거친 격자 선형 보간 오차가 커질 수 있음

```
RE_GRID_T2 = [10_000, 20_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000, 3_200_000]
```

