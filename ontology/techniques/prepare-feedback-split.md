# 관측 무관 계산 선행 (`prepare-feedback-split`)

- 분류: `training-loop`
- 병목: `tail-latency`
- 사용 저장소: 1개

다른 이름: RTI — 선형화·정규화·condense 는 다음 관측 전 준비 단계, 관측 후에는 QP 우변·풀이만

## 사례

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [acados/ocp_nlp/ocp_nlp_sqp_rti.c · ocp_nlp_sqp_rti_preparation_step / ocp_nlp_sqp_rti_feedback_step (rti_phase PREPARATION|FEEDBACK)](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c)
- 학습에 쓰는 법: 정책/MPC 루프에서 관측과 무관한 계산을 이전 스텝 끝에 미리 해 관측-행동 지연을 줄인다.
- 함정: AS-RTI 는 PREPARATION_AND_FEEDBACK 미지원(자동으로 PREPARATION)

```
ocp_nlp_approximate_qp_matrices(config, dims, nlp_in, nlp_out, nlp_opts, nlp_mem, nlp_work);
if (opts->rti_phase == PREPARATION) {
    config->regularize->regularize_lhs(...);
    qp_solver->condense_lhs(...);
}
```

