# 전방 탐색으로 고른 소수 기준형상 가중합으로 설계공간 차원 축소 (`compact-basis-design-space`)

- 분류: `problem-structure`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [pyRunDbM/main.py · dbm_baseline_names_python (12개 기준 익형) / create_morphed_airfoil](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/main.py), [AirOptimizer.m · nvars = 12](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m)
- 효과: README 기준 UIUC 99% 이상을 MAE < 0.005 로 재구성하면서 변수 25→12
- 학습에 쓰는 법: 정책·형상 파라미터를 대표 기저 몇 개의 가중치로 줄여 탐색 차원·샘플 수를 줄임
- 함정: 기준형상 선택(전방 탐색) 코드는 이 저장소에 없음 — 결과 이름 목록만 하드코딩

```
morphed_airfoil_obj = create_morphed_airfoil(weights, python_baselines, correct_geometry=True)
```

