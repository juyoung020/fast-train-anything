# 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표 (`problem-class-algorithm-dispatch`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `developer-time`, `sample-efficiency`
- 사용 저장소: 3개

다른 이름: NGOpt 경쟁력 지도 — 잡음·이산 여부·예산/워커 비·차원으로 최적화기 자동 선택 / 기본 알고리즘 자동 선택(solve(prob) without alg) 과 강성 여부별 솔버 / 문제 유형(목적 수, 이산/연속)별 알고리즘 적용표

## 사례

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- 근거: [benchmark/benchmarks.jl · SUITE["ode"]["default_alg"]](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl)
- 학습에 쓰는 법: 적분기 선택을 문제 특성(강성)에 맞추고 자동 선택의 비용을 명시 선택과 함께 측정한다.
- 함정: 기본 선택기 오버헤드를 명시 알고리즘과 나란히 벤치해 비교

```
SUITE["ode"]["tsit5"] = @benchmarkable solve($ode_prob, Tsit5())
SUITE["ode"]["default_alg"] = @benchmarkable solve($ode_prob)
```

### [facebookresearch/nevergrad](../../analyses/facebookresearch__nevergrad.md)

- 근거: [nevergrad/optimization/optimizerlib.py · NGOptBase._select_optimizer_cls](https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/optimizerlib.py)
- 학습에 쓰는 법: 정책 탐색·보상 가중치처럼 기울기 없는 파라미터 탐색에서 문제 성질만 선언하고 알고리즘 선택을 맡긴다.
- 함정: 워커 수가 예산의 1/5 를 넘으면 순차형(CMA) 대신 일회성(MetaRecentering 준무작위)·TBPSA — 병렬도가 알고리즘 선택을 바꾼다
- 함정: NGOpt 버전(NGOpt39 → NGOpt)마다 규칙이 다름 — 재현하려면 클래스 고정

```
if self.has_noise and self.has_discrete_not_softmax: cls = DoubleFastGADiscreteOnePlusOne if self.dimension < 60 else CMA
elif self.has_real_noise and self.fully_continuous: cls = TBPSA
... if self.num_workers > self.budget / 5: cls = MetaRecentering or NaiveTBPSA
... if self.num_workers == 1 and self.budget > 6000 and self.dimension > 7: cls = ChainCMAPowell
... cls = DE if self.dimension > 2000 else MetaCMA if self.dimension > 1 else OnePlusOne
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- 근거: [README.md · ## Algorithm 표](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/README.md)
- 효과: claim: 2목적에서 Dichotomy 는 부분문제 68.9회로 지지해만, ε-constraint/TV 는 813~818회로 전체 전선; source: papers/Dowson_et_al_2026/final_results.out; conditions: MOKP n=200
- 학습에 쓰는 법: 다목적 튜닝에서 필요한 해 집합(지지해/전체)에 맞춰 가중합 vs ε-제약을 고른다.
- 함정: Dichotomy 는 지지(supported) 해만 찾음 — 빠르지만 전선 일부

