# 질의 전 무관 노드(barren)·증거 축소로 모델을 잘라낸 뒤, 변수 소거를 einsum 축약으로 바꿔 opt_einsum 탐욕 경로로 계산 (`prune-then-einsum-contraction`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [pgmpy/pgmpy](../../analyses/pgmpy__pgmpy.md)

- 근거: [pgmpy/inference/ExactInference.py · VariableElimination.query](https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/ExactInference.py), [pgmpy/inference/base.py · Inference._prune_bayesian_model](https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/inference/base.py)
- 학습에 쓰는 법: 텐서 곱·합 연쇄(다체 상호작용, 큰 인자 곱)는 손 루프 대신 einsum 축약 경로 최적화에 맡기고, 먼저 질의에 무관한 부분을 잘라낸다.
- 함정: 고전 소거 순서 휴리스틱(MinFill 등)은 별도 경로로 남아 있음 — greedy 만 einsum 경로

```
result_values = contract(*einsum_expr, [var_int_map[var] for var in variables], optimize="greedy")
```

