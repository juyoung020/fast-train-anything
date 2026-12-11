# 배치 OCP/시뮬 솔버 — 문제 단위로 OpenMP 병렬, 라이브러리 내부 스레드는 1 로 고정해 과다구독 방지 (`batch-outer-parallel-inner-serial`)

- 분류: `thread-sync-reduction`
- 병목: `thread-oversubscription`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [interfaces/acados_template/acados_template/acados_ocp_batch_solver.py · AcadosOcpBatchSolver(num_threads_in_batch_solve), {name}_acados_batch_solve](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/interfaces/acados_template/acados_template/acados_ocp_batch_solver.py), [examples/acados_python/tests/test_batch_solvers.py · 배치 솔버 테스트](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/examples/acados_python/tests/test_batch_solvers.py)
- 학습에 쓰는 법: 환경 N 개 각각 MPC 를 풀 때 문제 단위로 병렬화하고 솔버 내부 스레드는 끈다(RL+MPC 하이브리드, 데이터 생성).
- 함정: 안쪽(문제 내부 단계 병렬) OpenMP 와 바깥 배치 병렬이 겹치면 스레드 과다구독

```
msg = "Note: Please make sure that the acados shared library is compiled with the number of threads set to 1,\n"
msg += "i.e. with the flags -DACADOS_WITH_OPENMP=ON -DACADOS_NUM_THREADS=1.\n"
```

