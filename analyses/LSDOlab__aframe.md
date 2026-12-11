# LSDOlab/aframe 분석

## 개요
UCSD LSDO Lab의 1D 보 프레임 해석. CSDL 계산 그래프로 작성되어 자동 adjoint 미분, JAX 백엔드 실행 가능. relevance: partial.

## 속도 주장
없음.

## 기법
- **배치 einsum 요소 행렬** (`beam.py` `_transform`): (요소,12,12) TᵀKT를 einsum 두 번.
- **순위별 scatter-add 조립** (`frame.py` `_scatter_add`): CSDL 슬라이스는 중복 인덱스 불가 → 같은 위치 항목을 순위별로 묶어 최대 중복도만큼만 set.
- **그래프 adjoint 선형 풀이** (`Frame.solve` → `csdl.solve_linear`).

## 검증·측정
- 골든값 회귀(reference.npz, 기울기는 완화된 rtol), JAX vs 인라인 대조, FD 기울기 대조, 해석해.

## 반면교사
- 밀집 전역 K.

## 출처
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/frame.py
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/beam.py
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/tests/test_regression.py
- https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/tests/test_jax.py
