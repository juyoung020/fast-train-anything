# 작업량=f 평가 수로 보고, 허용오차에서 h 를 최대로 하는 차수 선택(실무 3~9차) (`order-vs-stepsize-tradeoff`)

- 분류: `algo-selection`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [SciML/ModelingToolkitCourse](../../analyses/SciML__ModelingToolkitCourse.md)

- 근거: [docs/src/lectures/lecture3.md · The Fundamental Tension in ODE Solvers / Optimal Order](https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture3.md)
- 학습에 쓰는 법: 시뮬 적분기를 고를 때 스텝당 비용이 아니라 목표 오차 달성에 필요한 f 평가 수로 비교한다.
- 함정: 야코비안 고유값이 크면(강성) 안정성 때문에 h 가 묶여 저차가 유리

```
the purpose of a good ODE solver is to choose an h as large as possible in order to
achieve a given error tolerance ... In practice, this has empirically been found to be
between 3-9
```

