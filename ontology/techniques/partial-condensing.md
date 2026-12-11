# 지평선 N 을 N2 블록으로 묶어 블록 크기와 단계 수 균형 (`partial-condensing`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 2개

다른 이름: acados 비교 경로에서 HPIPM partial condensing (qp_solver_cond_N=5) / 지평선 N 을 N2 블록으로 묶어 블록 크기와 단계 수 균형

## 사례

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [acados/ocp_qp/ocp_qp_partial_condensing.c · d_part_cond_qp_compute_block_size(N, N2, block_size)](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_partial_condensing.c)
- 학습에 쓰는 법: 긴 지평선 MPC 에서 블록 크기를 키워 BLAS 효율을 높이고 재귀 단계 수를 줄인다.
- 함정: 최적 N2 는 하드웨어·문제마다 다시 맞춰야 함(씨앗 메모)

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [impact_tutorial/design5.py · external_method('acados', N=25, qp_solver='PARTIAL_CONDENSING_HPIPM', qp_solver_cond_N=5)](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py)
- 학습에 쓰는 법: 지평선이 긴 MPC 교사는 partial condensing 으로 QP 블록 수를 줄여 풀이 시간을 낮춘다.
- 함정: acados 경로에선 include_first=True 경로 제약과 고해상 샘플링(grid='integrator')이 안 된다

