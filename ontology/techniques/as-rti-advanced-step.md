# AS-RTI: extra iterations at levels A-D (linear system reuse to full iteration) in the preparation phase from the predicted state (`as-rti-advanced-step`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `tail-latency`
- Repositories: 1

Also known as: AS-RTI - extra iterations at levels A-D (linear-system reuse to full iteration) in the preparation phase using the predicted state

## Cases

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [acados/ocp_nlp/ocp_nlp_sqp_rti.c · as_rti_level LEVEL_A..LEVEL_D, as_rti_advancement_strategy SIMULATE_ADVANCE, as_rti_iter](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c)
- Use in training: Predict the next state by simulation and converge a few more iterations in the preparation phase to improve feedback quality.
- Pitfalls: LEVEL_C not implemented for nonlinear inequalities, LEVEL_B not for soft constraints

