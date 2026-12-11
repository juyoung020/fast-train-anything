# 장치마다 env·배치를 나누고 기울기·KL 은 lax.pmean 으로 평균 (`pmap-pmean-data-parallel`)

- 분류: `parallelism-data`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [google/brax](../../analyses/google__brax.md)

- 근거: [brax/training/gradients.py · loss_and_pgrad (jax.lax.pmean(grad, axis_name))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/gradients.py), [brax/training/agents/ppo/train.py · kl_mean = jax.lax.pmean(kl_mean, axis_name=_PMAP_AXIS_NAME)](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- 학습에 쓰는 법: 다중 GPU/TPU 에서 env 도 장치별로 상주시키고 기울기만 평균
- 함정: _unpmap 주석 "Avoid degraded performance under the new jax.pmap" — addressable_shards[0] 로 꺼냄

```
value, grad = g(*args, **kwargs)
return value, jax.lax.pmean(grad, axis_name=pmap_axis_name)
```

