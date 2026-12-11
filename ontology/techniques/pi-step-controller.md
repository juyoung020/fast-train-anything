# 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4) (`pi-step-controller`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 2개

다른 이름: PI/PID 스텝 크기 제어(직전 오차 기억, 차수로 지수 스케일) / 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4)

## 사례

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- 근거: [lib/OrdinaryDiffEqCore/src/integrators/controllers.jl · PIController, PIDController, stepsize_controller!](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqCore/src/integrators/controllers.jl)
- 학습에 쓰는 법: 적응 적분 시뮬에서 거부 스텝을 줄여 롤아웃 꼬리 지연을 줄인다
- 함정: 솔버별 beta1/beta2 기본값이 다르므로(DEFAULTBETA1S) 솔버 교체 시 같이 바꿔야

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/_ivpsolve/controllers.py · ProportionalIntegral](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/controllers.py)
- 학습에 쓰는 법: 적응형 시뮬 사용 시 I 제어기보다 거절 횟수가 적은 PI 제어기 채택

```
gain_integral = error_power**self.exponent_integral
gain_proportional = (error_power / error_norm_inv_prev) ** self.exponent_proportional
```

