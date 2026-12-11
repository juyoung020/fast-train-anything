# 진공(무항력) 해석해로 초기값 → LM 소수 반복 (`analytic-initial-guess`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- 근거: [core/include/openballistics/ballistics.hpp · optimize_launch_direction_impl (vacuum_displacement, Eigen::LevenbergMarquardt<NumericalDiff>)](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/ballistics.hpp)
- 학습에 쓰는 법: 사격·요격 해를 보상이나 전문가 정책에 쓸 때 해석 근사로 시작하면 반복이 크게 준다.
- 함정: NumericalDiff(1e-7) 라 반복마다 궤적 적분 3회 이상(변수 2개 + 기준)

```
const vector3 vacuum_displacement = target - launch_position
    - platform_velocity * time_of_flight
    - 0.5 * environment.gravity(launch_position) * time_of_flight * time_of_flight;
const angles initial_guess = angles::from_direction(vacuum_displacement);
lm.setFactor(pi * 0.1); lm.setMaxfev(max_iterations);
```

