# giovannicatalani/jax-rans — JAX GPU RANS (relevance: core)

## 개요
JAX로 짠 압축성 Euler, NS, SA RANS 솔버다. 구조 다중블록 2D/3D 격자를 쓰고, GPU에서 FP64로 돈다(여러 GPU 가능). 수렴한 힘의 정확한 미분도 제공한다. 검증 체계가 이번 배치에서 가장 탄탄하다.

## 속도 주장
| 항목 | 값 | 출처 |
|---|---|---|
| ONERA M6 SA RANS 1.08M 셀 | A100 1장 57분 | README |
| Newton 스텝(순환 축소 도입) | RAE2822 136 → 21.5 ms, M6 135k 186 → 127 ms | CHANGELOG |
| 힘 기준 수렴 | RAE2822 6000 → 940 반복, 841 → 57 s, 힘은 같음 | CHANGELOG |
| 다중 GPU | M6 1.08M, V100 4장으로 1.8배, 메모리 장당 1/4. CRM 3.6M은 A100 2장에서 2.2 s/step | CHANGELOG |

## 기법
1. **행렬 없는 Newton-Krylov** (`solvers/implicit.py`): Newton 스텝마다 `jax.linearize` 한 번으로 연산자 `vol/dt·dU + jvp(dU)`를 만들고 Krylov 전체가 이를 재사용한다.
2. **장치 루프 GMRES** (`krylov.py::gmres_right`): Arnoldi는 `fori_loop`, 재시작은 `while_loop`로 돌려 호스트 동기화가 없다. 오른쪽 전처리라서 실제 잔차를 최소화한다.
3. **순환 축소 라인 전처리** (`core/linalg.py::factor_cyclic_reduction`, `solve_cyclic_reduction`): 순차 Thomas 스윕을 병렬 순환 축소로 바꿨다. 해는 반올림 수준에서 같고 Newton 스텝은 6.3배 빨라졌다.
4. **분해와 적용 분리**: 분해는 Newton 스텝당 한 번, 적용은 Krylov 반복마다 한다.
5. **작은 블록은 원소곱으로** (`SMALL_BLOCK=8`): 배치 GEMM은 곱마다 벤더 GEMM을 launch하지만, 원소곱과 합은 XLA가 앞뒤 연산과 융합한다.
   ```python
   if block.shape[-1] <= SMALL_BLOCK:
       return jnp.sum(block * vector[..., None, :], axis=-1)
   ```
6. **슬랩과 헤일로** (`numerics/slabs.py`): `shard_map` 안에서 `ppermute`로 2행씩 교환한다. 나머지 분할은 XLA가 맡는다.
7. **vmap 받음각 스윕** (`sweep.py`): `NamedSharding`을 쓰고 앞 점의 해로 웜스타트한다. 끝난 슬롯도 비용을 먹으므로 배치를 줄이며 한 번 다시 컴파일한다.
8. **힘 기준 수렴** (`core/config.py::forces_tol=1e-4`).
9. **접선 민감도와 결함 보정** (`solvers/sensitivity.py`): R(U*(p),p)=0이라는 성질을 쓴다. 파라미터마다 선형 풀이를 한 번 하고, 솔버 자신의 Newton 선형 풀이를 근사 역으로 삼아 x←x+G(b−Ax)를 반복한다. 문서에 따르면 2차 정확 스킴의 정확 Jacobian에서 Krylov는 정체한다.

## 검증·측정
- `validation/cases/*`에는 case, numerical, reference JSON이 있다(출처, 허용오차, 격자 레벨). 솔버 코드는 검증 케이스를 모른다. 결과 예: NACA0012 CL 1.09076 대 CFL3D 1.09112.
- 테스트는 unit, MMS verification, validation의 3단이다.
- `scripts/benchmark.py`: 구성요소별로 컴파일한 뒤 `block_until_ready`로 재고 ms와 ns/cell을 낸다. `--batches`는 정상 상태 처리량을 git 리비전, 환경 정보와 함께 JSON으로 쓴다.

## 반면교사
- 잔차만으로 수렴을 판정하면 힘이 이미 안정된 뒤에도 수천 반복을 낭비한다.

## 학습에 쓰는 법
- 미분 가능한 암시적 환경: linearize 한 번과 장치 while_loop Krylov.
- 환경별 작은 행렬: 원소곱.
- 수렴형 내부 솔버를 통과하는 기울기: 반복을 역전파하지 말고 암시적 미분으로 구한다.
- 출력량 기준으로 조기 종료한다.

## 출처
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/implicit.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/krylov.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/linalg.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/sensitivity.py
- https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/CHANGELOG.md
