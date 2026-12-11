# 지평선 단계별 선형화·메모리 연결을 omp for nowait 로 병렬, 끝나면 스레드 수 복원 (`openmp-stage-parallel`)

- 분류: `cpu-parallel`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [acados/ocp_nlp/ocp_nlp_common.c · ocp_nlp_alias_memory_to_submodules (#pragma omp for nowait), opts->num_threads](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_common.c), [acados/ocp_nlp/ocp_nlp_sqp_rti.c · omp_set_num_threads(num_threads_bkp)](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c)
- 학습에 쓰는 법: 지평선 단계 독립 계산(적분·선형화)은 nowait 로 장벽 없이 병렬화한다.
- 함정: 단계 수가 작으면 스레드 생성 비용이 이득보다 큼

