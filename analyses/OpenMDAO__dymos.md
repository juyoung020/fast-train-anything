# OpenMDAO/dymos — 다분야 동적 최적제어 (relevance: partial)

## 개요
OpenMDAO 위에서 의사스펙트럼(Gauss-Lobatto, Radau), Birkhoff, 명시 사격, Picard 사격 전사로 궤적 최적화를 푼다. 속도 수치는 없다.

## 기법
1. **노드 축 벡터화 ODE**: ODE는 `num_nodes` 크기 배열을 받아 한 번에 평가한다. 대각 Jacobian은 `rows=cols=arange`로 선언한다(`examples/brachistochrone/brachistochrone_ode.py`).
2. **크로네커 희소 결함 Jacobian** (`radau_defect_comp.py`): `sp.kron(D, I_size)`로 패턴과 값을 setup에서 한 번만 선언한다.
3. **Jacobian 색칠** (`driver.declare_coloring()`): 동시 미분할 열을 묶어 평가 횟수를 색 수로 줄인다.
4. **ph 적응 격자** (`grid_refinement/ph_adaptive/ph_adaptive.py`): 차수 증가량을 P = log(오차/허용)/log(차수)로 정하고, 상한을 넘으면 구간을 나눈다. 다음 풀이는 이전 해에서 시작한다.

## 검증·측정
- `benchmark/benchmark_*.py`: 전사, 압축 여부, 옵티마이저 조합마다 해를 `assert_near_equal`로 검증한다.

## 학습에 쓰는 법
- 모델을 시간 축으로 벡터화해 파이썬 호출을 줄인다.
- 상수 블록 미분은 구조로 한 번만 선언한다.
- 해상도는 오차가 큰 구간만 높인다.
- 거친 해를 웜스타트로 쓴다.

## 출처
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/transcriptions/pseudospectral/components/radau_defect_comp.py
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/ph_adaptive/ph_adaptive.py
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/examples/brachistochrone/brachistochrone_ode.py
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/benchmark/benchmark_brachistochrone.py
