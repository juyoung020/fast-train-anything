# pnkraemer/probdiffeq

## 개요
JAX 확률적 ODE 솔버(가우스 필터·스무더). 속도 자체보다 불확실성 추정이 목적이지만, 고차원 구조 분해와 측정 방법이 참고할 만하다.

## 속도 주장
없음.

## 기법
1. **상태공간 분해** (`ssm_impl_isotropic.py`, `ssm_impl_blockdiag.py`, `ssm_impl_matfree.py`): isotropic(공유 공분산), blockdiag(차원별 블록 `vmap`), matfree.
2. **제곱근 QR 공분산** (`util/cholesky_util.py::revert_conditional`): 수치 안정. 오른쪽/왼쪽 제곱근 혼용 주의.
3. **scan 저장점 + while_loop 거절 루프** (`solvers_via_adaptive_steps.py`): while_loop를 주입 가능(equinox 역미분판).
4. **PI 제어기** (`controllers.py`): safety 0.95, factor [0.2,10], 지수 0.3/0.4.
5. **work-precision 측정** (`util/benchmark_util.py`): 첫 실행(컴파일) 분리, `block_until_ready`, `assert_finite`(jax_debug_nans가 jit 반복 호출을 못 봄), 시간 상한.

## 검증·측정
`benchmarks/A0~A5,B0`(LSODA 참조 RMSE), `D0` 수렴 차수, CI pytest.

## 반면교사
특별히 없음.

## 출처
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/cholesky_util.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/solvers_via_adaptive_steps.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_probdiffeq/ssm_impl_blockdiag.py
- https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/benchmarks/A4_work-precision-linear-high-dimensional.py
