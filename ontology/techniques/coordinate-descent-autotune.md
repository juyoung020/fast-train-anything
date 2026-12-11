# 휴리스틱 최선 설정에서 출발해 블록 크기·워프·단계를 한 축씩 이웃값으로 바꿔 0.1% 이상 빨라질 때만 이동 (`coordinate-descent-autotune`)

- 분류: `autotuning`
- 병목: `developer-time`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/runtime/coordinate_descent_tuner.py · CoordescTuner.get_neighbour_values / has_improvement](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/coordinate_descent_tuner.py), [torch/_inductor/runtime/triton_heuristics.py · CachingAutotuner.coordinate_descent_tuning](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/triton_heuristics.py)
- 학습에 쓰는 법: 직접 짠 커널 튜닝 시 전수 격자 대신 휴리스틱 시작점 + 좌표 하강으로 측정 횟수를 줄인다
- 함정: 지역 최적에 갇힘 — search_radius 로 넓힘
- 함정: 동률이 개선으로 계산되면 캐시된 설정 사이를 무한 순환(음수 baseline 처리 주석)

```
def has_improvement(baseline, test):
    threshold = 0.001  # 0.1%
    factor = (1 - threshold) if baseline >= 0 else (1 + threshold)
```

