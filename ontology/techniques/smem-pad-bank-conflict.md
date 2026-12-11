# 공유메모리 2차원 타일에 열 1개 패딩해 뱅크 충돌 제거 (`smem-pad-bank-conflict`)

- 분류: `memory-layout`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_packed_tile_shape](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- 학습에 쓰는 법: 열 방향 읽기가 있는 작은 행렬 타일은 (n, n+1) 로 잡는다

