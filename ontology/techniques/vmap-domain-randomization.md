# 물리 파라미터(System)를 env 축으로 배치해 in_axes 로 vmap — env 마다 다른 질량·마찰을 한 커널에 (`vmap-domain-randomization`)

- 분류: `env-vectorization`
- 병목: `python-overhead`
- 사용 저장소: 2개

다른 이름: env 파라미터를 상태와 분리된 인자로 받아 seed 축·파라미터 축 vmap(메타 RL·랜덤화) / 물리 파라미터(System)를 env 축으로 배치해 in_axes 로 vmap — env 마다 다른 질량·마찰을 한 커널에

## 사례

### [RobertTLange/gymnax](../../analyses/RobertTLange__gymnax.md)

- 근거: [README.md · jax.vmap(env.step, in_axes=(None, 0, 0, 0))](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/README.md), [gymnax/environments/environment.py · Environment.step(key, state, action, params)](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py)
- 학습에 쓰는 법: 물리 상수를 params pytree 로 만들어 env 축과 함께 배치

```
step_params = jax.vmap(env.step, in_axes=(None, 0, 0, 0))
```

### [google/brax](../../analyses/google__brax.md)

- 근거: [brax/envs/wrappers/training.py · DomainRandomizationVmapWrapper.step (jax.vmap(step, in_axes=[self._in_axes, 0, 0]))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py)
- 학습에 쓰는 법: 시뮬 파라미터를 상태처럼 배치 차원으로 들고 다니면 도메인 랜덤화 비용이 0 에 가깝다
- 함정: 랜덤화 축이 있는 필드만 in_axes=0, 나머지 None 으로 두어 메모리 절약

```
res = jax.vmap(step, in_axes=[self._in_axes, 0, 0])(self._sys_v, state, action)
```

