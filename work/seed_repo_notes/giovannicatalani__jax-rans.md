# giovannicatalani/jax-rans

- 분야: 압축성 RANS CFD (Euler, laminar NS, Spalart-Allmaras) / JAX, 다중 GPU, 수렴 힘의 정확한 미분
- 라이선스: GPL-3.0

## 속도 주장
| 항목 | 값 |
|---|---|
| ONERA M6 날개 | SA RANS, M 0.84, 3.06°, Re 14.6 M, **1.08 M 셀, A100 1장 57분** (README) |
| Newton 스텝 (CHANGELOG, A100) | RAE2822 136 ms → 21.5 ms, M6 135k 셀 186 ms → 127 ms (라인 암시적 전처리 + 순환 축소 도입) |
| 전처리 분해/적용 분리 | 적용 1회 9 ms → 0.5 ms (112×32 라인 시스템) |
| 힘 기준 수렴 판정 | RAE2822 6000 → 940 반복, A100 841 s → 57 s, 힘은 같음 |
| 다중 GPU | M6 1.08 M 셀, V100 4장이 1장 대비 1.8배, 메모리 장당 1/4 |

## 속도를 낸 방법
1. **JVP로 행렬 없는 Newton-Krylov** (`src/jaxrans/solvers/implicit.py`): Newton 스텝마다 `residual, jvp = jax.linearize(operator.residual, U)` 한 번, 연산자 `volume_over_dt*dU + jvp(dU)`를 Krylov 전체가 재사용. `jacobian_source` "defect correction" 옵션은 정확도·안정성 trade-off
2. **오른쪽 전처리 GMRES를 디바이스 루프로** (`solvers/krylov.py::gmres_right`): Arnoldi `lax.fori_loop`, 재시작 `lax.while_loop` → 호스트 동기화 없음. 오른쪽 전처리라 실제 잔차 |b−Ax| 최소화
3. **라인 암시적 블록 3중대각 전처리 + 순환 축소** (`solvers/preconditioners.py::line_implicit_j`, `chain_solver`, `core/linalg.py::factor_cyclic_reduction`, `solve_cyclic_reduction`): Thomas 알고리즘의 순차성을 병렬로
4. **분해와 풀이 분리**: 분해는 Newton 스텝당 1회, 적용은 Krylov 반복마다
5. **작은 블록은 GEMM 대신 원소곱** (`linalg.py::_matvec`, `_matmul`, `SMALL_BLOCK=8`):
   ```python
   if block.shape[-1] <= SMALL_BLOCK:
       return jnp.sum(block * vector[..., None, :], axis=-1)
   ```
   배치 `dot`은 곱마다 벤더 GEMM launch, 원소곱은 XLA가 앞뒤와 융합. `invert_blocks`도 풀어 씀
6. **슬랩 분할 + `ppermute` 헤일로** (`numerics/slabs.py::slab_stencil`, `shard_map` 안 `lax.ppermute(filled[:, -g:], ...)`)
7. **배치 sweep** (`src/jaxrans/sweep.py`): 받음각 여러 점을 `vmap` 슬롯으로 한 실행 파일에, 배치 축 `NamedSharding`, 앞 점 해를 다음 초기값(`warm_start`). 끝난 슬롯도 비용 → 배치 줄이며 재컴파일 1회
8. **힘 계수로 수렴 판정** (`convergence.forces_tol`)

## 벤치마크 (`scripts/benchmark.py`)
- 잔차·JVP·전처리 설정·적용·Newton 스텝을 각각 컴파일 후 `block_until_ready`로 따로 측정, ms와 **ns/cell** 출력
- `--batches`: 컴파일 뺀 정상 상태 처리량을 JSON으로, git 리비전·환경 기록

## 검증 — 별표 목록 중 최고 수준
- `validation/` 케이스마다 `case.json`, `numerical.json`, `reference.json`(출처, 허용오차, 격자 레벨, `settled_cl_spread`), 원본 데이터는 `references/<출처>/README`
- 솔버 코드는 검증 케이스를 모름
- 결과 예: NACA0012 CL 1.09076 vs CFL3D 1.09112, M6 CL +0.19 %·CD −1.74 %
- 테스트 3단: unit / verification(MMS) / validation
