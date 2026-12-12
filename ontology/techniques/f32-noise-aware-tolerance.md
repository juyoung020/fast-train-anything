# fp32 잡음 바닥(_ALPHA_NOISE_EPS × /q1/)을 수렴 허용오차에 반영해 도달 불가능한 gtol 로 헛반복하지 않기 (`f32-noise-aware-tolerance`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개

다른 이름: fp32 잡음 바닥(_ALPHA_NOISE_EPS × |q1|)을 수렴 허용오차에 반영해 도달 불가능한 gtol 로 헛반복하지 않기

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: fp32 GPU 솔버의 종료 조건을 정밀도에 맞춰 반복 횟수 절약

```
gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)
ls_converged = wp.abs(p0[1]) < _ALPHA_NOISE_EPS * q1_abs
```

