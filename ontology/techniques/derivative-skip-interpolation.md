# 유한차분 동역학 미분을 skip 간격 시점에서만 계산(병렬)하고 사이는 선형 보간 (`derivative-skip-interpolation`)

- 분류: `differentiation`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/planners/model_derivatives.cc · ModelDerivatives::Compute(..., int skip)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/model_derivatives.cc)
- 학습에 쓰는 법: iLQR/미분 기반 궤적최적화에서 비싼 Jacobian 을 일부 시점만 계산하고 보간.
- 함정: 빠른 접촉 변화 구간에서 보간 미분 오차(추정)

```
// evaluate derivatives
mjd_transitionFD(m, d, tol, mode, ...)
// interpolate derivatives
for (int t : interpolate_) { pool.Schedule(... A, B, C, D 보간 ...) }
```

