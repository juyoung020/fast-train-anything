# Precompute observation-independent work (`prepare-feedback-split`)

- Category: `training-loop`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: RTI - linearization, regularization, condensing in a preparation phase before the next observation; after observation only QP RHS and solve

## Cases

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [acados/ocp_nlp/ocp_nlp_sqp_rti.c · ocp_nlp_sqp_rti_preparation_step / ocp_nlp_sqp_rti_feedback_step (rti_phase PREPARATION|FEEDBACK)](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c)
- Use in training: In policy/MPC loops, precompute observation-independent work at the end of the previous step to cut observation-to-action latency.
- Pitfalls: AS-RTI does not support PREPARATION_AND_FEEDBACK (automatically PREPARATION)

```
ocp_nlp_approximate_qp_matrices(config, dims, nlp_in, nlp_out, nlp_opts, nlp_mem, nlp_work);
if (opts->rti_phase == PREPARATION) {
    config->regularize->regularize_lhs(...);
    qp_solver->condense_lhs(...);
}
```

