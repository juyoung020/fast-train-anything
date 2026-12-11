# BOP-DMD 부트스트랩 시도를 초기 해로 warm start, Dask 로 병렬 (`bagging-warm-start-parallel`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- 근거: [pydmd/bopdmd.py · BOPDMDOperator.compute_operator (e_0 초기 optdmd 해, parallel_bagging, Dask Delayed)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py), [pydmd/bopdmd.py · _variable_projection](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py)
- 학습에 쓰는 법: 같은 문제의 여러 부트스트랩/시드 풀이는 먼저 전체 데이터 해를 구해 초기값으로 주고 독립 시도를 병렬화한다.
- 함정: 수렴 못한 시도는 remove_bad_bags 로 제외, 연속 실패 경고
- 함정: parallel_bagging=True 면 실패 시도 재시도 안 함

