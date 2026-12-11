# pybamm-team/PyBaMM

## 개요
물리 기반 배터리 모델(SPM, SPMe, DFN) 프레임워크. 기호 식 트리 → 이산화(유한체적) → 백엔드(CasADi / JAX / **Rust 코어**) → 솔버(IDAKLU = SUNDIALS IDA + KLU, diffsol, JAX BDF). 최근 `packages/pybamm-rust`가 CasADi 역할을 대신하는 식 컴파일러로 들어왔다(`model.convert_to_format = "rust"`).

## 속도 주장
README 수치 없음.

## 기법
1. **식 DAG → 평면 테이프** (`pybamm-core/src/lib.rs`, `ir/mod.rs`, `arena.rs`): 아레나 할당(공유 부분식) → simplify/zero_propagate/CSE/DCE → 고정 크기 명령 + 단일 스크래치 버퍼 + 상수 풀.
2. **색칠 야코비안** (`coloring.rs`) + **상수 원소 접기** (`const_entries.rs`).
3. **순방향/역방향 선택** (`tangent.rs`, `adjoint.rs`, `row_extract.rs`).
4. **비트 동일 레인 배치** (`eval_batch.rs`, `tangent_batch.rs`): K레인, 누적 순서 보존 → 비트 동일. 레인 폭은 비용 모델(M4 기준 상수).
5. **병렬 입력 집합** (`solver/batch.rs`): rayon 팬아웃, 직렬과 비트 동일. IDAKLU도 `num_threads/num_solvers`.
6. **스크래치 풀** (`pybamm-python/src/scratch_pool.rs`): GIL 해제 후 동시 호출 무할당.
7. **JAX 솔버 장치별 배치** (`jax_solver.py`): CPU는 asyncio, GPU는 vmap, 모델별 컴파일 캐시.
8. **출력 변수 부분집합 / 처음·끝만 저장** (`idaklu_solver.py`).

학습에 쓰는 법: 환경 동역학·보상을 기호식으로 쓰고 평면 테이프·커널로 낮추되, 원본과 비트 대조 테스트를 같이 둔다(카트·공중전 생성 커널 방향과 같은 구조).

## 검증·측정
- `tests/test_residual_bit_exactness.rs`: 단순화 전후 비트 동일.
- proptest: 재작성 의미, 배치 평가, 희소 패턴 건전성, 접선 대 유한차분(회귀 시드 보관).
- 벤치: pytest-benchmark `--benchmark-compare-fail=mean:125%`, memray 피크(새 인터프리터), 스케일링 지수 p(time ~ size^p), import 모듈 수 → Bencher. PR 워크플로가 경로 필터 후 Docker 이미지에서 실행.

## 반면교사
특별히 없음. 단, `zero_propagate`는 NaN 지점을 0으로 바꿀 수 있음(문서 명시).

## 출처
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/README.md
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/lib.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/eval_batch.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/tangent_batch.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/solver/batch.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/jax_solver.py
- https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/tests/benchmarks/README.md
