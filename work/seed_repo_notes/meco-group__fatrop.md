# meco-group/fatrop (+ meco-group/impact, fatrop_demo, CCTA-impact-2026)

- 분야: 최적제어용 내부점법 NLP (Ipopt식) / C++. 최근 별표한 저장소 묶음

## 속도 주장
- README에 수치 없음

## 속도를 낸 방법
- **일반화 Riccati 재귀 + BLASFEO 소형 행렬 커널** (`src/ocp/aug_system_solver.cpp`): 단계마다 `syrk_ln_mn`(Hessian 누적), `potrf_l_mn`(Cholesky)을 직접 호출. 등식 제약은 rank 분해
- CasADi 코드 생성용 `fatropgen/`
- BLASFEO는 panel-major 레이아웃 → 호출마다 변환하면 이득 사라짐

## 검증
- `unittest/dense/dense_vs_ocp_regression_test.cpp`: dense 대 OCP 구조 회귀 테스트
