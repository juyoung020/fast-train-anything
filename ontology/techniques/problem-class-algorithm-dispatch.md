# Automatic default algorithm (solve(prob) without alg) and solvers by stiffness (`problem-class-algorithm-dispatch`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `developer-time`, `sample-efficiency`
- Repositories: 3

Also known as: Algorithm applicability table by problem type (objective count, discrete/continuous) / Automatic default algorithm selection (solve(prob) without alg) and solvers by stiffness / NGOpt competence map — auto-select optimizer by noise, discreteness, budget/worker ratio and dimension

## Cases

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- Evidence: [benchmark/benchmarks.jl · SUITE["ode"]["default_alg"]](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl)
- Use in training: Match integrator choice to problem character (stiffness) and measure the cost of automatic selection alongside explicit selection.
- Pitfalls: Benchmark the default selector overhead side by side with explicit algorithms

```
SUITE["ode"]["tsit5"] = @benchmarkable solve($ode_prob, Tsit5())
SUITE["ode"]["default_alg"] = @benchmarkable solve($ode_prob)
```

### [facebookresearch/nevergrad](../../analyses/facebookresearch__nevergrad.md)

- Evidence: [nevergrad/optimization/optimizerlib.py · NGOptBase._select_optimizer_cls](https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/optimizerlib.py)
- Use in training: For gradient-free parameter search like policy search or reward weights, declare only problem properties and delegate algorithm choice.
- Pitfalls: If workers exceed 1/5 of the budget, one-shot (MetaRecentering quasi-random) or TBPSA instead of sequential (CMA) — parallelism changes algorithm choice
- Pitfalls: Rules differ per NGOpt version (NGOpt39 → NGOpt) — pin the class to reproduce

```
if self.has_noise and self.has_discrete_not_softmax: cls = DoubleFastGADiscreteOnePlusOne if self.dimension < 60 else CMA
elif self.has_real_noise and self.fully_continuous: cls = TBPSA
... if self.num_workers > self.budget / 5: cls = MetaRecentering or NaiveTBPSA
... if self.num_workers == 1 and self.budget > 6000 and self.dimension > 7: cls = ChainCMAPowell
... cls = DE if self.dimension > 2000 else MetaCMA if self.dimension > 1 else OnePlusOne
```

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [README.md · ## Algorithm table](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/README.md)
- Effect: claim: For bi-objective, Dichotomy finds only supported solutions in 68.9 subproblems, while epsilon-constraint/TV find the full front in 813-818; source: papers/Dowson_et_al_2026/final_results.out; conditions: MOKP n=200
- Use in training: In multi-objective tuning, pick weighted sum vs epsilon-constraint by the solution set needed (supported vs full).
- Pitfalls: Dichotomy finds only supported solutions; fast but only part of the front

