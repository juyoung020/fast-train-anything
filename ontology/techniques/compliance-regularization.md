# 강체 구속(질량 없는 막대)을 강성 있는 컴플라이언스로 바꿔 DAE 특이성 회피 (`compliance-regularization`)

- 분류: `problem-structure`
- 병목: `correctness-risk`, `ill-conditioning`
- 사용 저장소: 1개

## 사례

### [SciML/ModelingToolkitCourse](../../analyses/SciML__ModelingToolkitCourse.md)

- 근거: [docs/src/lectures/lecture6.md · stiffness_pendulum](https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture6.md)
- 학습에 쓰는 법: 구속이 있는 로봇·비행체 모델이 풀리지 않을 때 물리적으로 타당한 유연성을 넣어 잘 정의된 ODE 로 만든다.
- 함정: 강성 k 가 크면 강성 ODE 가 되어 암시적 적분기 필요

```
λ ~ k*(L - L_0) # string stiffness
```

