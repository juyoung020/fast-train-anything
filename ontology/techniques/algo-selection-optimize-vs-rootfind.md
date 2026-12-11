# 정방계면 fsolve, 아니면 SLSQP 로 임무 풀이 선택 (`algo-selection-optimize-vs-rootfind`)

- 분류: `algo-selection`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Library/Mission/Solver/converge.py · converge](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Library/Mission/Solver/converge.py)
- 학습에 쓰는 법: 잔차=미지수 개수면 근 찾기, 여유 자유도가 있으면 목적 최소화로 나누어 문제 구조에 맞는 풀이기를 고른다
- 함정: 기본값이 optimize(SLSQP)+energy 목적 — 정방계면 fsolve 가 더 쌀 수 있음(추정)
- 함정: 풀이 중 sys.stdout 을 devnull 로 바꿈 — 예외 시 복구 안 됨

```
if segment.state.numerics.solver.type == "optimize":
    outputs = scipy_setup.SciPy_Solve(problem, solver=..., sense_step=..., iter=..., tolerance=...)
elif segment.state.numerics.solver.type == "root_finder":
    if number_of_unknowns != number_of_residuals: raise AttributeError(...)
    unknowns,infodict,ier,error_message = scipy.optimize.fsolve(iterate_root_finder, ...)
```

