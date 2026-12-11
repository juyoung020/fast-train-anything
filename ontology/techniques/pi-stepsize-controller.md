# 시간 클리핑 PI 스텝 크기 제어기(safety 0.95, factor 0.2~10, 지수 0.3/0.4) (`pi-stepsize-controller`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/_ivpsolve/controllers.py · ProportionalIntegral](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/_ivpsolve/controllers.py)
- 학습에 쓰는 법: 적응형 시뮬 사용 시 I 제어기보다 거절 횟수가 적은 PI 제어기 채택

```
gain_integral = error_power**self.exponent_integral
gain_proportional = (error_power / error_norm_inv_prev) ** self.exponent_proportional
```

