# OpenSCvx/OpenSCvx

## 개요
연속 볼록화(SCvx, PTR) 궤적 최적화. 기호식(State/Control/Expr) → 증강(시간, CTCS, 시간 팽창) → 통합 벡터 → JAX 함수로 낮추고, 볼록 부분문제는 qpax·CVXPY(+CVXPYGen)·ICORE(JAX/C/C++)로 푼다.

## 속도 주장
발표 수치 없음.

## 기법
1. **노드 축 vmap + 문제 축 vmap** (`linearize_discretize.py::get_solver`): `jax.vmap(jax.jacfwd(f))`로 모든 노드의 A,B 한 번에. `jax.vmap(problem.solve_jax)`로 여러 초기조건 동시 풀이.
2. **SCP 전체 while_loop jit** (`Problem.solve_jax`): 파이썬 반복 대신 `lax.while_loop`. 대가: 기록·출력·time_limit 없음, grad는 미검증.
3. **AOT export 캐시** (`openscvx/utils/caching.py`): 기호 AST 구조 해시 + dt + BYOF 바이트코드 sha256 → `compiled_*_<hash>.jax`. `jax.export`엔 바깥 vmap 규칙이 없어서 `solve_batched`가 vmap을 export 전에 넣는다. 학습 워커 시작 시간 줄이는 데 응용.
4. **그래프 색칠 희소 야코비안** (`sparse_jacobian.py::color_columns`): 색 수만큼 JVP.
5. **희소 변분 ODE** (`linearize_discretize_sparse.py`): ODE 차원 `n_x + n_x² + 2 n_x n_u` → `n_x + nnz`.
6. **수락 비율 신뢰영역 자동 조정** (`autotuner/acceptance_ratio.py`): γ1=2, γ2=0.5, η=(1e-2,1e-1,0.8), λ_prox∈[1e-3,1e4], 수렴 ep_tr=1e-4, ep_vc=1e-8.

## 검증·측정
`tests/e2e/test_brachistochrone.py`(해석해 문제), `tests/e2e/test_solve_batched_export_roundtrip.py`(export 왕복 동치).

## 반면교사
- qpax 백엔드는 웜 스타트 불가 — 문서 스스로 성능 격차로 인정.
- 색칠 알고리즘이 파이썬 O(n²m)(일회성).

## 출처
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize_sparse.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/sparse_utils/sparse_jacobian.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/utils/caching.py
- https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/autotuner/adaptive_proximal_weight.py
