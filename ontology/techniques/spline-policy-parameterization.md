# 제어열을 스플라인 knot(num_spline_points)으로 매개화해 탐색 차원 축소 (`spline-policy-parameterization`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/spline/spline.h · TimeSpline](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/spline/spline.h), [mjpc/planners/sampling/planner.cc · policy.plan.SetInterpolation(interpolation_)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- 학습에 쓰는 법: 행동 시퀀스 최적화·탐색 잡음을 매 스텝이 아닌 knot 위에 두어 부드럽고 저차원으로.

