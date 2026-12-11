# 운동학 트리를 레벨별로 훑어 env당 레인 8개가 한 레벨의 링크를 병렬 처리 (`tree-level-parallel-sweep`)

- 분류: `kernel-structure`
- 병목: `latency-bound`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/data.py · RigidConfig.level_sweep_n_lanes = 8](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py), [genesis/engine/solvers/rigid/rigid_solver.py · enable_level_sweep](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py)
- 학습에 쓰는 법: FK/역동역학의 부모→자식 순차 의존을 레벨 단위 병렬로
- 함정: 좁은 레벨은 레인이 놀고 넓은 레벨은 직렬화 — 블록당 4 env 로 절충(주석)

