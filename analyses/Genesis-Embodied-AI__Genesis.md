# Genesis-Embodied-AI/Genesis — 범용 로봇 GPU 시뮬레이터

## 개요
강체(MuJoCo 호환 제약 솔버), MPM, SPH, FEM, PBD와 IPC 결합을 한 플랫폼에. 커널은 Taichi에서 갈라진 DSL `quadrants`(`qd`)로 작성. 강체 제약 솔버(`constraint/solver.py`, 6천 줄)가 핵심 최적화 장소.

## 속도 주장
현재 README에 수치 없음. 성능은 `tests/benchmarks/test_rigid.py`가 commit마다 측정해 wandb 표로 올림.

## 기법
### 1. 레지스터 타일 Cholesky + 압축 하삼각 공유메모리 (register-tiled-cholesky, smem-pad-bank-conflict)
- 타일 폭: `16 if (n_dofs <= 16 or 32 < n_dofs <= 48) else 32` — 33~48 DOF에서 32폭 타일 두 개면 레인 대부분이 놀아서 16을 씀.
- `sh_L`은 하삼각 블록만 위아래로 쌓고 `(n_rows+1)` 열(1열 패딩)으로 뱅크 충돌 회피.
- 섬 크기 등급(`island_tile_caps`: 첫 cap부터 2배씩, 마지막은 공유메모리 한계) 마다 launch 1개. 한계를 넘는 섬은 전역 메모리 경로(필요할 때만 컴파일).
- 블록 left-looking: 열 블록 k가 자기 H 블록을 한 번 읽고 L로 덮어씀 → 두 번째 버퍼 불필요. 타일 폭 = 서브그룹이라 블록 동기 없이 lockstep.
- pivot 실패 시 부분 분해를 버리고 `H + shift*diag(H)`로 최대 12번 재시도 → 받아들인 L은 항상 정확한 SPD 분해.
- 부정 판정은 `qd.simt.subgroup.any_true_tiled`(워프 투표).

### 2. 레지스터 분산 삼각 대입 (lane-distributed-triangular-solve)
레인 tid가 `tid + i*TILE` 행을 레지스터 배열 `x`로 보유, 행 j 소유 레인이 풀고 브로드캐스트, 나머지는 FMA로 기여 제거. 전진/후진 방향은 `qd.static(range(2))`로 컴파일 시 결정해 스텝당 갱신 1개.

### 3. 컴파일 상수 설정 (compile-time-branching)
`RigidConfig`(컴파일 시점 설정)의 수십 개 플래그 — 마찰 원뿔 종류, torsional/rolling, 섬 1개 여부, 모델 정보 배치 여부, 협력 커널, Jacobi 평형화 — 를 `qd.static`으로 분기 제거. `is_single_island`이면 DOF 수가 컴파일 상수가 되어 루프 횟수 고정. 커널은 `@qd.kernel(fastcache=True)`로 디스크 캐시.

### 4. 메모리 배치
- 기본: 필드 `(…, ENVS)` — env 축이 가장 안쪽(스레드=env일 때 coalesced).
- 협력 커널(블록=env)용 배열만 env-first(`enable_constraint_env_first`).
- 모델 상수는 `batch_*_info`가 꺼져 있으면 env 축 없이 한 벌(shared-model-params-unbatched).
- 가장 큰 배열인 Hessian이 레지스터 타일 질량행렬 스크래치를 재사용(`_binds`).

### 5. 트리 레벨 병렬 (tree-level-parallel-sweep)
FK·역동역학 트리 순회를 레벨 단위로, env당 레인 8개(`level_sweep_n_lanes`), 블록당 4 env.

### 6. Hibernation
연속 10스텝 속도 임계 이하 링크는 잠재움. 미분 모드에선 꺼짐.

## 검증·측정
`run_benchmark`: 1스텝+sync로 CUDA 초기화를 끝낸 뒤 20초 워밍업, 5초 기록, `runtime_fps = steps × n_envs / t`. 이 처리 전 g1_fall에서 50% 넘는 가짜 회귀가 났다고 주석에 기록. 커밋 타임스탬프별 옵션 매핑으로 과거 릴리스와 같은 장면 유지.

## 반면교사
- 콜드스타트를 워밍업 시간 예산에 섞으면 기록 구간이 느린 스텝을 잰다.

## 출처
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/tests/benchmarks/test_rigid.py
