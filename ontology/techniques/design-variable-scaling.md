# 변수·제약·목적 스케일링으로 조건수 개선 (`design-variable-scaling`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pyOpt_optimization.py · addVar(scale=...), addConGroup(scale=...), scaleColumns/scaleRows](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_optimization.py)
- 학습에 쓰는 법: 크기 차이가 큰 물리 파라미터 동시 식별 시 1 근처로 스케일해야 SQP·내부점이 빨리 수렴.

