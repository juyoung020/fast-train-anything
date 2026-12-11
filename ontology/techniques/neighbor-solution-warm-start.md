# 이전 탐색 데이터(DataFrame)로 캐시·SMBO 학습 데이터를 웜스타트 (`neighbor-solution-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 이웃 부분문제 해를 다음 풀이의 초기값으로 / 이전 탐색 데이터(DataFrame)로 캐시·SMBO 학습 데이터를 웜스타트

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.memory(warm_start)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py), [src/gradient_free_optimizers/optimizers/smb_opt/smbo.py · _init_warm_start_smbo](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/optimizers/smb_opt/smbo.py)
- 학습에 쓰는 법: 이전 HPO 실행의 결과를 다음 실행의 대리모델 초기 데이터로 넣는다.
- 함정: 현재 탐색 공간 밖 값은 버려짐(경고만)
- 함정: nan/inf 행은 걸러냄

```
warm_dict = self._conv.dataframe2memory_dict(warm_start)
if warm_dict: self._storage.update(warm_dict)
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [src/algorithms/TambyVanderpooten.jl · _minimize_multiobjective! (VariablePrimalStart)](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- 학습에 쓰는 법: 연속된 하위 문제(지평선 이동 MPC, 파라미터 스윕)는 직전 해를 초기값으로 넘긴다.
- 함정: 솔버가 VariablePrimalStart 를 지원하는지 MOI.supports 로 먼저 확인

```
if warm_start_supported && !isempty(solutions)
    for (x_i, start_i) in solutions[last(U_N[u][k])].x
        MOI.set(inner, MOI.VariablePrimalStart(), x_i, start_i)
```

