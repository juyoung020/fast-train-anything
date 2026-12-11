# f32 잡음 바닥(_ALPHA_NOISE_EPS·|q1|)을 수렴·수락 허용오차 하한으로 (`fp32-noise-aware-tolerance`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · gtol_accept / _ALPHA_NOISE_EPS](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: FP32 GPU 솔버의 종료 기준을 FP64 값 그대로 쓰면 영원히 반복 — 잡음 바닥으로 하한.

```
# set acceptance tolerance to avoid exceeding gtol in f32
gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)
ls_converged = wp.abs(p0[1]) < _ALPHA_NOISE_EPS * q1_abs
```

