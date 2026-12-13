# Group horizon blocks (`partial-condensing`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 2

Also known as: Group horizon N into N2 blocks to balance block size and stage count / HPIPM partial condensing (qp_solver_cond_N=5) in the acados comparison path

## Cases

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [acados/ocp_qp/ocp_qp_partial_condensing.c · d_part_cond_qp_compute_block_size(N, N2, block_size)](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_partial_condensing.c)
- Use in training: In long-horizon MPC, enlarge blocks to raise BLAS efficiency and cut recursion stages.
- Pitfalls: Optimal N2 must be retuned per hardware and problem (seed note)

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- Evidence: [impact_tutorial/design5.py · external_method('acados', N=25, qp_solver='PARTIAL_CONDENSING_HPIPM', qp_solver_cond_N=5)](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py)
- Use in training: For long-horizon MPC teachers, lower solve time by cutting the number of QP blocks with partial condensing.
- Pitfalls: In the acados path, include_first=True path constraints and high-resolution sampling (grid='integrator') do not work

