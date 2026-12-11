# 발산 오차 기반 PID 시간 간격 제어 + 비유한 시 dt 절반(lax.cond) (`pid-adaptive-dt`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- 근거: [solver/pure_functions/dt_controller.py · update_dt_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/dt_controller.py)
- 학습에 쓰는 법: 단일 시뮬 데이터 생성 시 발산 직전 dt 자동 축소로 재시작 비용 감소.
- 함정: 배치 RL에서는 개체마다 dt가 달라져 동기 스텝이 깨짐 → 고정 dt가 유리

```
error = div_max - target_div
integral_new = jnp.maximum(-1.0, jnp.minimum(1.0, integral_new))  # anti-windup
factor = jnp.maximum(0.5, jnp.minimum(2.0, 1.0 + correction))
return jnp.lax.cond(div_is_valid, handle_valid_div, handle_invalid_div)
```

