# acados/acados

- 분야: 실시간 비선형 MPC·이동 구간 추정(MHE) / C

## 속도 주장
- README에 하드웨어·문제 크기 붙은 수치 없음 (논문에 있음, 미확인)

## 속도를 낸 방법
- **QP를 HPIPM(내부 BLASFEO)으로** (`acados/ocp_qp/ocp_qp_hpipm.c`, `hpipm_mode` BALANCE 기본 / SPEED)
- **부분 condensing** (`acados/ocp_qp/ocp_qp_partial_condensing.c`): 구간 N을 N2 블록으로 묶어 Riccati 단계 수와 블록 크기 균형. N2는 하드웨어마다 다시 맞춰야 함
- **구조 활용 적분기 + 1·2차 민감도** (`acados/sim/sim_gnsf.c`, `sim_irk_integrator.c`)
- **문제별 C 코드 생성**: CasADi 코드 생성 + tera 템플릿 (`interfaces/acados_template/.../c_templates_tera/*.in.c`)
- **준비/피드백 분리(RTI)** (`acados/ocp_nlp/ocp_nlp_sqp_rti.c`의 `rti_phase` PREPARATION / FEEDBACK, `ocp_nlp_sqp_rti_preparation_step`): 선형화는 다음 관측 전에 미리, 관측이 오면 QP만

## 의미
- 실시간 MPC 경로가 가장 완성형. GPU로 옮길 형태는 작은 고정 크기 행렬을 레지스터에서 푸는 batched 커널 (추정)
