# 접촉으로 연결된 섬(island)을 찾아 섬별로 제약 풀이를 스레드풀에 분배 (`per-island-parallel-solve`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [src/engine/engine_island.c · mj_island (mj_dsuMerge 유니온-파인드, mj_floodFill)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_island.c)
- 학습에 쓰는 법: 독립 물체 그룹을 따로 풀어 행렬 크기·반복을 줄이고 병렬화
- 함정: 큰 섬 하나가 있으면 병렬 이득 없음

