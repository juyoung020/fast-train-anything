# jxjo/Xoptfoil2

## 개요
Fortran 익형 최적화기. 형상 함수(Bezier, B-spline, Hicks-Henne) 설계 변수를 PSO + 단체법으로 탐색, 목적함수는 Xfoil 점성 해석. 비싼 블랙박스 평가를 병렬·조기 종료·웜스타트로 다루는 실무 예.

## 속도 주장
없음(문서: 입자마다 스레드 하나로 Xfoil 해석).

## 기법
1. **동적 스케줄 병렬 평가** — `particle_swarm.f90` `!$omp do SCHEDULE(DYNAMIC)`: 기하 제약 실패면 Xfoil 을 안 돌려 평가 시간이 크게 달라서 정적 분할보다 빠름(주석).
2. **싼 타당성 사전 검사 + 감속 재시도** — `eval_design_is_valid`, 최대 3회, 속도 ×0.8.
3. **경계층 웜스타트** — `xfoil_driver.f90::run_op_points`: 첫 점·플랩 변경·미수렴·방향 전환 때만 `xfoil_init_BL`.
4. **미수렴 재시도** — `try_fix_unconverged`: Re ×0.99, 이상치 검사, 성공/실패 통계(omp atomic).
5. **조기 종료** — 최적화 중 `exit_if_unconverged=.true.`.
6. **입자별 결정론적 난수**, **관성 일정 프로파일**(quick/exhaustive).

학습 활용: CPU 환경 병렬 롤아웃의 동적 작업 분배, 실패 후보 조기 중단, 내부 풀이 웜스타트.

## 검증
- `src/fortran/test_cases/*.f90`.

## 출처
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/eval.f90
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/docs/run_xoptfoil2/cpu_threads.md
