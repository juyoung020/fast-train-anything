# UIUC-ESDL/SPI2py 분석 (relevance: partial)

## 개요
부품 배치·배관 경로·열 해석을 동시 최적화하는 OpenMDAO+JAX 프레임워크. 커밋 `f0cf584`. 속도 주장 없음.

## 기법
1. **KS 제약 집계** `models/utilities/aggregation.py::kreisselmeier_steinhauser_max` — 최댓값 이동으로 exp 오버플로 방지, rho=100.
2. **모양 고정 투영** `models/projection/projection.py::project_component` — 모든 격자에 커널을 적용해 물체 이동에도 배열 모양 불변 → JAX 재추적·OpenMDAO 크기 변경 없음.
3. **JAX jvp/vjp 기반 행렬 없는 편미분** `API/projection.py::compute_jacvec_product`.
4. chex 검사를 `debug_checks` 플래그로 분리.

## 반면교사
`physics/distributed/solver.py` 의 `cg(K_ff, rhs)` 는 허용오차·전처리 기본값. 컴포넌트마다 numpy↔jax 변환.

## 출처
- https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/utilities/aggregation.py
- https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/projection/projection.py
- https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/API/projection.py
