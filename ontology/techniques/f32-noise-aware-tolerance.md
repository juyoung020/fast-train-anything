# Include the fp32 noise floor (_ALPHA_NOISE_EPS × /q1/) in convergence tolerance to avoid futile iterations on an unreachable gtol (`f32-noise-aware-tolerance`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Fold the fp32 noise floor (_ALPHA_NOISE_EPS × |q1|) into convergence tolerance to avoid wasted iterations toward unreachable gtol

## Cases

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/solver.py · gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- Use in training: Match fp32 GPU solver termination to precision to save iterations

```
gtol_accept = wp.max(gtol, _ALPHA_NOISE_EPS * q1_abs)
ls_converged = wp.abs(p0[1]) < _ALPHA_NOISE_EPS * q1_abs
```

