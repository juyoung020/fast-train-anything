# acados 비교 경로에서 HPIPM partial condensing (qp_solver_cond_N=5) (`partial-condensing`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [impact_tutorial/design5.py · external_method('acados', N=25, qp_solver='PARTIAL_CONDENSING_HPIPM', qp_solver_cond_N=5)](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py)
- 학습에 쓰는 법: 지평선이 긴 MPC 교사는 partial condensing 으로 QP 블록 수를 줄여 풀이 시간을 낮춘다.
- 함정: acados 경로에선 include_first=True 경로 제약과 고해상 샘플링(grid='integrator')이 안 된다

