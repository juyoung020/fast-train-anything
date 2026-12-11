# acados/acados

## 개요
실시간 NMPC C 라이브러리(별 1.5k). 소형 고정 크기 구조 문제를 빠르게 푸는 기법의 완성형.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | README | 논문에만 |

## 기법
1. **RTI 준비/피드백 분리** — `ocp_nlp/ocp_nlp_sqp_rti.c`.
2. **AS-RTI 레벨 A~D** — 같은 파일.
3. **HPIPM Riccati** — `ocp_qp/ocp_qp_hpipm.c` BALANCE 기본.
4. **부분 condensing** — `ocp_qp/ocp_qp_partial_condensing.c`.
5. **CasADi+tera 코드 생성** — `interfaces/acados_template/.../c_templates_tera`.
6. **GNSF/lifted IRK** — `acados/sim/`.
7. **배치 솔버: 바깥 병렬·안쪽 스레드 1** — `acados_ocp_batch_solver.py`, `-DACADOS_NUM_THREADS=1` 권고(과다구독 방지).
8. **단계 병렬 omp for nowait** — `ocp_nlp_common.c`.

## 검증·측정
- 예제 테스트, tic/toc 단계별 타이밍 통계.

## 반면교사
- 안쪽·바깥 OpenMP 중첩(문서가 경고).

## 출처
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_hpipm.c
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_partial_condensing.c
- https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/interfaces/acados_template/acados_template/acados_ocp_batch_solver.py
