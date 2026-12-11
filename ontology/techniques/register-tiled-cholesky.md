# 레인 16/32개 레지스터 타일로 블록 left-looking Cholesky, 공유메모리에 하삼각만 압축 저장 (`register-tiled-cholesky`)

- 분류: `linear-algebra`
- 병목: `latency-bound`, `memory-capacity`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_tile_size_for](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py), [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_packed_tile_shape](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py), [genesis/engine/solvers/rigid/constraint/solver.py · func_island_factor_solve (blocked left-looking Cholesky in sh_L)](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- 학습에 쓰는 법: 관절 수십 개 로봇의 Newton 풀이에서 env당 한 워프가 질량·헤시안 분해를 공유메모리에서 끝냄
- 함정: 마지막 크기 등급을 넘는 섬(island)은 전역 메모리 경로로 떨어짐 — 그 경로는 필요할 때만 컴파일
- 함정: pivot 이 EPS*max(H_ii,EPS) 아래면 부분 분해를 버리고 대각 이동을 키워 최대 12회 재시도(바닥값 대체 금지)

```
return 16 if (n_dofs <= 16 or 32 < n_dofs <= 48) else 32   # 놀 레인 최소화
# 하삼각 블록만 위아래로 쌓고, 뱅크 충돌 피하려 열 1개 패딩
return int(n_blocks*(n_blocks+1)//2*n_rows), int(n_rows + 1)
L_kk.cholesky_(0.0); L_kk.solve_triangular_(L_ik)
```

