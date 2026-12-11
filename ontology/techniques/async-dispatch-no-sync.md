# 파이썬 오버헤드를 비동기 디스패치로 흡수: 모델/배치가 크면 jax.jit 와 nnx.jit 시간이 수렴 (`async-dispatch-no-sync`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `host-sync`, `latency-bound`, `measurement-error`, `python-overhead`
- 사용 저장소: 3개

다른 이름: 배치를 num_substeps 로 나눠 다음 forward_backward 를 앞 결과 기다리기 전에 큐에 넣어 원격 GPU 파이프라인을 꽉 채움 / 비동기 디스패치로 파이썬 오버헤드 숨기기, 측정은 block_until_ready / 파이썬 오버헤드를 비동기 디스패치로 흡수: 모델/배치가 크면 jax.jit 와 nnx.jit 시간이 수렴

## 사례

### [google/flax](../../analyses/google__flax.md)

- 근거: [docs_nnx/guides/performance.md · Asynchronous dispatch](https://github.com/google/flax/blob/485e81854669c5464699cec8fb982a67977d5e75/docs_nnx/guides/performance.md)
- 학습에 쓰는 법: 스텝 안에서 값 읽기(.item, print) 금지

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/async_dispatch.rst · jax.Array future, block_until_ready](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/async_dispatch.rst)
- 학습에 쓰는 법: 학습 루프에서 로그용 값은 몇 스텝마다만 꺼내고, 벤치는 block_until_ready 로 끝을 맞춘다.
- 함정: 결과 print·float()·np.asarray 는 동기화를 강제 — 루프 안에서 쓰면 파이프라인이 끊김
- 함정: block_until_ready 없이 시간 재면 디스패치 시간만 잼

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- 근거: [tinker_cookbook/rl/train.py · train_step](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- 학습에 쓰는 법: 원격·비동기 학습 API 를 쓸 때 요청을 미리 넣어 둔다.

```
Pipelines ``forward_backward`` and ``optim_step`` so they land on the same
clock cycle, maximizing GPU utilization.
```

