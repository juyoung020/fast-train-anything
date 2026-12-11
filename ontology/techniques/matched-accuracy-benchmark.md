# 출판된 수치 기준값(Schäfer–Turek 등)과 비교하는 별도 벤치 스위트 (`matched-accuracy-benchmark`)

- 분류: `measurement`
- 병목: `correctness-risk`, `measurement-error`, `sample-efficiency`
- 사용 저장소: 8개

다른 이름: work-precision 다이어그램(허용오차 스윕 → 실행시간 대 오차), 참조해는 SciPy LSODA / 같은 공차, 모델마다 새 프로세스, 순서 회전, 모두 성공한 모델에서만 속도 비교, 참조면 두 개 중 가까운 쪽 / 같은 정확도에서 속도 비교(XFoil 해상도 vs NF 모델 크기) / 근사 GPU 알고리즘은 recall@k 등 정확도를 함께 보고, 정확 CPU 알고리즘과 동등 비교 금지 / 목표 품질(예 eval loss 0.925) 도달까지 시간을 재고 도달 즉시 중단 / 시간과 품질(IGD·f_gap·hv_gap)을 같은 표에, 여러 시드 평균±표준편차 / 실제 달성 오차를 맞춰 비용 보간 비교 / 출판된 수치 기준값(Schäfer–Turek 등)과 비교하는 별도 벤치 스위트

## 사례

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- 근거: [bench/README.md · Fairness rules / KPIs (First file vs Same file again, Peak memory)](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/README.md), [bench/run.ts · 실행기](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/run.ts)
- 학습에 쓰는 법: 시뮬 속도를 비교할 때는 같은 정확도·같은 성공 집합·차가운 시작과 따뜻한 시작을 분리해서 잰다.
- 함정: 실패한 모델을 속도 비교에 넣으면 어려운 모델에서 실패한 라이브러리가 빠르게 보인다. 그래서 공통 성공 모델에서만 비교한다

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- 근거: [benchmarks/README.md · achieved accuracy vs scipy DOP853 rtol 1e-11](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/README.md), [benchmarks/reverse_mode_vs_diffrax.py · benchmark script](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/reverse_mode_vs_diffrax.py)
- 학습에 쓰는 법: 정밀도·스텝을 바꾸는 속도 개선은 같은 달성 오차에서 비교한다.

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- 근거: [skills/optimize-for-gpu/SKILL.md · 5. Validate semantics before speed](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md)
- 학습에 쓰는 법: 근사 물리·저정밀 판의 속도는 정확도(궤적 오차·승률)와 같이 보고

### [mlcommons/training](../../analyses/mlcommons__training.md)

- 근거: [llama2_70b_lora/scripts/mlperf_logging_utils.py · MLPerfCallback.on_step_begin (RUN_STOP status success/fail)](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/scripts/mlperf_logging_utils.py), [llama2_70b_lora/README.md · --target_eval_loss 0.925](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llama2_70b_lora/README.md)
- 학습에 쓰는 법: RL도 '목표 리턴 도달까지 벽시계'로 비교해야 샘플 효율과 처리량 변경을 함께 판정
- 함정: max_steps까지 못 가면 status fail로 기록 — 실패 실행도 결과에 남김
- 함정: 처리량만 올리고 수렴을 늦추는 변경(큰 배치·저정밀)은 이 지표에서 드러남

```
if eval_loss_list and eval_loss_list[-1] <= self.mllogger.target_eval_loss:
    control.should_training_stop = True
    self.mllogger.end(constants.RUN_STOP, value=eval_loss_list[-1],
        metadata={"samples_count": ...*self.gbs, "status": "success"})
```

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- 근거: [studies/speed_vs_xfoil_at_constant_accuracy/plot.py · speed_vs_accuracy_tradeoff](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/studies/speed_vs_xfoil_at_constant_accuracy/plot.py), [studies/speed_vs_xfoil_at_constant_accuracy/make_data_xfoil_varying_resolution.py · XFoil 해상도 스윕](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/studies/speed_vs_xfoil_at_constant_accuracy/make_data_xfoil_varying_resolution.py)
- 학습에 쓰는 법: 대리 시뮬 속도 주장은 반드시 같은 오차 수준에서 비교.
- 함정: README 인용 - 정확도를 신경 안 쓰면 속도 향상은 거저 얻는다(거친 이산화)

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/util/benchmark_util.py · workprec / WorkPrec](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py), [benchmarks/A4_work-precision-linear-high-dimensional.py · solver_scipy(method="LSODA") 참조, Diffrax Tsit5·SciPy RK45 비교](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/benchmarks/A4_work-precision-linear-high-dimensional.py)
- 학습에 쓰는 법: 시뮬 가속을 비교할 때 같은 정확도에서의 시간으로 비교

```
precision = target_fun(arg)
precision = tree.tree_map(lambda x: x.block_until_ready(), precision)
work_first_run = np.asarray(timing.perf_counter() - t0)
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [crates/lbm/tests/benchmark.rs · schafer_turek_2d1](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/tests/benchmark.rs)
- 학습에 쓰는 법: 속도 비교 시 기준 문제의 항력 등 물리량이 참조 구간 안인지 같이 확인.

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [src/pysamoo/benchmark/core.py · run_benchmark / summarize](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/benchmark/core.py), [docs/BENCHMARKING.md · Recommended workflow](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/BENCHMARKING.md)
- 학습에 쓰는 법: 학습 속도 개선은 같은 예산에서 품질 지표와 시간을 함께, 5 시드 이상으로 비교.
- 함정: 불가능·빈 run 은 inf 로 점수화하고 feasible_rate 로 표시

```
Baseline first ... Vary one thing at a time ... Use several seeds (n_seeds>=5) and compare
mean ± std ... Watch time/run alongside quality
```

