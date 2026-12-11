# 자유도·RHS 호출 수로 정규화한 성능 지표(time/DOF/RHS, PID) (`dof-normalized-perf-index`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- 근거: [docs/src/performance.md · Local RHS-only indicator / Performance index (PID)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/performance.md), [benchmark/CUDA/run.jl · metrics["PID"] = walltime * nranks / (ndofsglobal * nrhscalls)](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/benchmark/CUDA/run.jl)
- 학습에 쓰는 법: 학습 처리량을 env-step/s 대신 "개체·스텝당 코어시간"으로 정규화해 규모·스레드가 달라도 비교
- 함정: OrdinaryDiffEq 첫 스텝에 RHS 1회 추가 — 첫 PID 버림
- 함정: AMR 중엔 DOF 가 바뀌어 의미 없음(분석 간격=AMR 간격일 때만)

```
PID = t_wall * n_ranks * n_threads / (n_DOFs_global * n_calls_RHS)
```

