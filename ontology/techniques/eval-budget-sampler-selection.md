# 시간 예산·평가 횟수 예산에 따라 샘플러 종류를 바꿈 (`eval-budget-sampler-selection`)

- 분류: `convergence-control`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/pysips](../../analyses/nasa__pysips.md)

- 근거: [pysips/sampler.py · _smc_call](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py)
- 학습에 쓰는 법: 하이퍼파라미터 탐색·정책 탐색을 벽시계 예산 또는 환경 스텝 예산으로 끊는 두 모드를 명시적으로 제공한다.
- 함정: max_time 이 max_equation_evals 보다 우선한다 — 둘 다 주면 평가 예산은 무시됨

```
if max_time is not None:
    smc = FixedTimeSampler(kernel, max_time, ...)
elif max_equation_evals is not None:
    max_steps = max_equation_evals // (num_particles * num_mcmc_samples)
    smc = MaxStepSampler(kernel, max_steps=max_steps, ...)
else:
    smc = AdaptiveSampler(kernel, ...)
```

