# mdolab/dafoam

## 개요
OpenFOAM + CoDiPack AD 이산 수반 MDO 프레임워크. 핵심은 야코비안 없는 수반과 근사 행렬 전처리.

## 속도 주장
"Jacobian-free discrete adjoint ... competitive speed, scalability" (README, 정성).

## 기법
1. **Jacobian-free 수반** — `DASolver.C::initializedRdWTMatrixFree` 에서 PETSc `MatCreateShell`, `dRdWTMatVecMultFunction` 이 역방향 AD 로 VJP. 곱마다 테이프 재초기화.
2. **근사 야코비안 전처리** — `calcdRdWT(isPC=1)` 로 dRdWTPC, `DALinearEqn.C::createMLRKSP` GMRES + ASM(overlap) + ILU(fill 1~2), 재정렬 nd/rcm.
3. **거리-2 색칠** — `DAColoring.C::parallelD2Coloring` (PC 행렬 계산용).
4. **이산 수반 기울기** — 설계 변수 수와 무관.
5. 같은 소스에서 `CODI_ADR`/`CODI_ADF` 빌드.

## 검증
- reg_tests CI(배지), codecov.

## 출처
- https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C
- https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DALinearEqn/DALinearEqn.C
- https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DAColoring/DAColoring.C
