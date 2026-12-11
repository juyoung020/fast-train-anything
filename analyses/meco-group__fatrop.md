# meco-group/fatrop

## 개요
최적제어용 내부점법 NLP 솔버(C++). Ipopt식 필터 라인서치·복원 단계·단조 장벽 갱신 + OCP 구조 특화 선형 솔버. 최근 dense(IK, PnP)와 graph(SLAM, BA) NLP 인터페이스가 같은 IP 알고리즘을 재사용하도록 확장됨. WebAssembly 데모 존재.

## 속도 주장
수치 없음("fast"만).

## 기법
1. **일반화 Riccati 재귀** (`src/ocp/aug_system_solver.cpp`): 단계 k 역순으로 SUBSDYN(`gemm_nt`+`syrk_ln_mn`로 헤시안 누적) → TRANSFORM(`lu_fact_transposed`로 등식 랭크 분해, 남는 등식은 다음 단계로) → SCHUR(`potrf_l_mn` Cholesky, 피벗 검사). K에 선형.
2. **BLASFEO 소형 커널 + 행 융합**: 행렬에 기울기 행 하나를 붙여(nu+nx+1) 벡터 연산을 행렬 연산에 흡수.
3. **블록 AMD 소거 순서** (`src/graph/elimination_order.cpp`): 블록 크기 가중, 몫 그래프.
4. **MPC 이동 웜 스타트** (`examples/ocp/quadrotor_mpc_example.cpp`): 이전 해를 한 단계 당겨 `set_warm_xk/uk`. 주석: "a handful of iterations".
5. **fatropgen**: CasADi → C/C++ 생성·컴파일 → `.so` dlopen.
6. **템플릿 정적 디스패치**: `IpAlgorithm<ProblemType>`.

학습에 쓰는 법: MPC 교사·안전 필터를 롤아웃에 넣을 때 Riccati 구조 + 웜 스타트가 핵심.

## 검증·측정
- `unittest/dense/dense_vs_ocp_regression_test.cpp`: dense 대 OCP 반복 순서(mu, 원·쌍대) 대조.
- 단계별 타이머(`ip_timings.hpp`).

## 반면교사
- 주석이 인정하는 불필요 `gecp` 복사(SYRK 기능 미구현).

## 출처
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/aug_system_solver.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/graph/elimination_order.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/examples/ocp/quadrotor_mpc_example.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/unittest/dense/dense_vs_ocp_regression_test.cpp
- https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/fatropgen/README.md
