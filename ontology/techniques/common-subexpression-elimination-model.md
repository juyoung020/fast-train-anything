# YAML 인라인 모델 식을 casadi.cse 로 공통 부분식 제거 (`common-subexpression-elimination-model`)

- 분류: `codegen`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/impact](../../analyses/meco-group__impact.md)

- 근거: [impact/mpc.py · MPC.add_model (res = casadi.cse([model_res[k] for k in keys]))](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- 학습에 쓰는 법: 기호식으로 정의한 동역학·보상식을 생성 커널로 내리기 전에 출력 전체에 대해 CSE 를 한 번 걸어 중복 계산을 없앤다.

```
keys = model_res.keys()
res = casadi.cse([model_res[k] for k in keys])
```

