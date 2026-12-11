# 커널 occupancy(최소 grid)에서 world당 스레드 수를 계산(6 waves, 워프 정렬) (`occupancy-sized-launch`)

- 분류: `registers-occupancy`
- 병목: `load-imbalance`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/warp_util.py · efc_threads_per_world](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py)
- 학습에 쓰는 법: world 수가 바뀌어도 GPU 를 채우도록 개체당 스레드 수를 occupancy 질의로 정한다.

```
"""Size row launches from kernel occupancy, capped at capacity and aligned to warps."""
# Iterative updates need extra waves as converged worlds stop contributing work.
warps = max(1, num_waves * block_size * min_grid_size // (32 * max(1, nworld)))
```

