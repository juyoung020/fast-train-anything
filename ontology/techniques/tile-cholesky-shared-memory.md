# CSR→dense 블록을 tile_load_indexed 로 올려 shared memory tile Cholesky, 큰 행렬은 32×32 블록 Cholesky (`tile-cholesky-shared-memory`)

- 분류: `linear-algebra`
- 병목: `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/block_cholesky.py · (블록 Cholesky)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/block_cholesky.py), [mujoco_warp/_src/solver.py · wp.tile_reduce(wp.add, ...)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: world당 작은 밀집 선형계는 블록 하나가 shared memory 에서 분해·풀이.
- 함정: tile 크기가 컴파일 상수라 크기별 코드 복제

```
initial_sum = wp.tile_reduce(wp.add, wp.tile(initial, preserve_type=True))[0]
```

