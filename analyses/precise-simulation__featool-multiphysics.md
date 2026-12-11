# precise-simulation/featool-multiphysics 분석

## 개요
MATLAB FEM 다중물리 툴박스. 저장소의 `.m` 파일은 **도움말 머리말만** 있고 구현 본문이 없다(예: `core/assemblea.m` 54줄 전부 주석). 그래서 기법은 문서화된 옵션으로만 확인. commit 1fca801.

## 속도 주장
없음.

## 기법(문서 근거)
1. **묶음 조립** — `core/assemblea.m`: `n_cmax {50000}` 셀씩 조립해 메모리 제한. 학습에선 벡터화 배치 상한.
2. **COO 삼중항 → sparse 한 번** — 같은 파일 설명.
3. **Picard → Newton 전환 + 완화 스케줄** — `solvestat.m`: `nsolve<0` 이면 |nsolve| 번 Picard 후 Newton, `nlrlx` 에 `0.5*(1+(it>5))` 같은 식.
4. **이중 종료 기준** — `toldef`, `tolchg`(상대/절대 선택).
5. 선형 풀이기: mumps 기본, gmres/bicgstab/amg. 시간적분 `solvetime.m` 에 2차 fractional-step-θ.

## 반면교사
- Newton Jacobian 기본이 수치 미분(jac=0).

## 출처
- https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/core/assemblea.m
- https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/solvestat.m
