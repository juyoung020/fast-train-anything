# wp.get_suggested_block_size 로 occupancy 를 구해 world 당 제약 행 스레드 수를 6 wave 기준·워프 배수로 결정 (`occupancy-sized-threads-per-world`)

- 분류: `registers-occupancy`
- 병목: `load-imbalance`, `low-occupancy`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/warp_util.py · efc_threads_per_world](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py)
- 학습에 쓰는 법: world 수가 적을 땐 world 당 스레드를 늘려 GPU 를 채우고, 많을 땐 줄임

```
block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
# Iterative updates need extra waves as converged worlds stop contributing work.
warps = max(1, num_waves * block_size * min_grid_size // (32 * max(1, nworld)))
return 32 * min(njmax // 32, warps)
```

