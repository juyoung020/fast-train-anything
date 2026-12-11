# 함수 생성 시 공통 부분식 제거(cse 옵션, N log N) 후 평가·코드 생성 (`cse-symbolic-codegen`)

- 분류: `codegen`
- 병목: `algorithmic-complexity`, `instruction-throughput`
- 사용 저장소: 3개

다른 이름: YAML 인라인 모델 식을 casadi.cse 로 공통 부분식 제거 / 생성 전 SymPy cse 로 공통 부분식을 임시변수로 뽑아 연산 수 축소 / 함수 생성 시 공통 부분식 제거(cse 옵션, N log N) 후 평가·코드 생성

## 사례

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/sx_function.cpp · SXFunction::init (cse_opt -> out_ = cse(out_))](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- 학습에 쓰는 법: 동역학·보상 식을 기호로 만들 때 중복 항을 지워 생성 커널 연산 수를 줄인다.

### [meco-group/impact](../../analyses/meco-group__impact.md)

- 근거: [impact/mpc.py · MPC.add_model (res = casadi.cse([model_res[k] for k in keys]))](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- 학습에 쓰는 법: 기호식으로 정의한 동역학·보상식을 생성 커널로 내리기 전에 출력 전체에 대해 CSE 를 한 번 걸어 중복 계산을 없앤다.

```
keys = model_res.keys()
res = casadi.cse([model_res[k] for k in keys])
```

### [pydy/pydy](../../analyses/pydy__pydy.md)

- 근거: [pydy/codegen/matrix_generator.py · MatrixGenerator._generate_cse (sm.cse(exprs, symbols=gen))](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/matrix_generator.py)
- 학습에 쓰는 법: 생성 커널의 산술량을 줄여 레지스터·명령 수를 낮춘다.
- 함정: 기호 LU 를 쓰려면 cse=True 필수(코드가 ValueError)

```
self.subexprs, simplified_exprs = sm.cse(exprs, symbols=gen)
```

