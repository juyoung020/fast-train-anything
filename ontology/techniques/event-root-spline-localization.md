# 이벤트 함수 영점을 최근 스텝 점들로 만든 스플라인 위에서 brentq 로 찾음 (`event-root-spline-localization`)

- 분류: `divergence`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/condor](../../analyses/nasa__condor.md)

- 근거: [src/condor/solvers/sweeping_gradient_method.py · SolverSciPyBase.find_root](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/sweeping_gradient_method.py)
- 학습에 쓰는 법: 충돌·접지 같은 이벤트가 있는 시뮬에서 적분기를 되돌리지 않고 보간 위에서 이벤트 시각을 찾아 비용을 줄인다.
- 함정: 이벤트 직후 점이 적으면 스플라인 차수를 낮춤(k<=3). 동시 이벤트는 separate_events 로 따로 저장

```
k = min(num_points_since_last_event - 1, 3)
g_spl = make_interp_spline(spline_ts[time_sort], spline_gs[time_sort], k=k)
x_spl = make_interp_spline(spline_ts[time_sort], spline_xs[time_sort], k=k)
set_t = self.rootfinder(find_function, ...)
```

