# 레인 tid가 tid+i*TILE 행을 레지스터에 들고, 행 j 소유 레인이 풀고 브로드캐스트하는 열 지향 전진·후진 대입 (`lane-distributed-triangular-solve`)

- 분류: `registers-occupancy`
- 병목: `latency-bound`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/constraint/solver.py · func_island_factor_solve (Column-oriented substitutions on registers)](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- 학습에 쓰는 법: 작은 삼각 풀이를 공유메모리 왕복 없이 워프 레지스터에서
- 함정: 대입은 본질적으로 순차라 지연 위주 — 스텝당 브로드캐스트 1번 + 보유 행당 FMA 1번이 하한

```
N_DOFS_PER_LANE = qd.static((max_dofs + TILE_DIM - 1) // TILE_DIM)
x = qd.Vector.zero(gs.qd_float, N_DOFS_PER_LANE)   # 레지스터 배열
x_j = su.qd_lane_vector_get(x, j_d_, TILE_DIM) / sh_L[r, c]
x[i] = x[i] - sh_L[r2, c2] * x_j
```

