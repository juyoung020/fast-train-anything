# 배치를 (AccumStep, Microbatch)로 reshape하고 jax.lax.scan(fold)으로 누적 (`scan-microbatch-accumulation`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`, `recompilation`
- 사용 저장소: 3개

다른 이름: microbatch — 배치 축을 (n, m) 으로 재배열해 fori_loop 로 순차 계산, sum/mean/running_mean/concat 누산기 조합 / 배치를 (AccumStep, Microbatch)로 reshape하고 jax.lax.scan(fold)으로 누적 — 마이크로배치 루프를 컴파일된 하나의 그래프로, 누적 dtype·샤딩 지정 / 배치를 num_microbatches 로 나눠 기울기 누적(fori_loop)

## 사례

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/microbatching/_microbatching.py · microbatch](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/microbatching/_microbatching.py), [optax/microbatching/_microbatching.py · reshape_batch_axis](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/microbatching/_microbatching.py)
- 학습에 쓰는 법: 큰 PPO 미니배치를 메모리 안에서 쪼개기.
- 함정: fori_loop 안에서 grad 를 취하면 JAX 가 모든 반복 잔차를 저장·재계산 — 바깥에서 grad 를 microbatch 하라
- 함정: running_mean 은 수치 안정, mean 은 n 으로 나눔

### [google-research/t5x](../../analyses/google-research__t5x.md)

- 근거: [t5x/trainer.py · accumulate_grads_microbatched](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/trainer.py)
- 학습에 쓰는 법: 큰 전역 배치를 메모리 한도 안에서

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- 근거: [src/levanter/grad_accum.py · microbatched / _reshape_for_microbatch](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/grad_accum.py)
- 학습에 쓰는 법: JAX에서 큰 배치를 메모리 내로 — 파이썬 루프 대신 scan으로 컴파일 1회.
- 함정: 배치가 마이크로배치의 정수배여야 한다.
- 함정: PRNG 키는 마이크로배치별로 split.

```
Microbatch = Batch.resize(microbatch_size)
AccumStep = Axis("accum_step", num_micro_steps)
acc = zeros_like_tree(r_shape, accum_axis_mapping, accum_dtype)
args = _reshape_for_microbatch(Batch, Microbatch, AccumStep, args, compute_axis_mapping)
```

