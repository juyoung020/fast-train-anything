# 가장 가까운 이미 푼 운전점의 해를 초기값으로 (`nearest-solution-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/axial_turbine/performance_analysis.py · find_closest_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/performance_analysis.py · get_operation_point_distance](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- 학습에 쓰는 법: 연속법처럼 설정 공간을 훑는 배치(트림 테이블, 커리큘럼 초기조건 풀)에서 최근접 해를 초기값으로 쓰면 뉴턴 반복이 크게 준다
- 함정: 거리 계산이 이전 모든 점을 선형 탐색(O(n^2) 누적) — 수천 점 맵이면 KD-tree가 필요(추정)
- 함정: 각도는 90도로 나누는 등 단위별 정규화가 하드코딩

```
if key == "alpha_in":
    deviation = np.abs(value_1 - value_2) / 90
else:
    max_val = max(abs(value_1), abs(value_2), delta)
    deviation = abs(value_1 - value_2) / max_val
return np.linalg.norm(deviation_array)
```

