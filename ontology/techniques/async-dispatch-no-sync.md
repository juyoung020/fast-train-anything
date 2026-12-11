# 비동기 디스패치로 파이썬 오버헤드 숨기기, 측정은 block_until_ready (`async-dispatch-no-sync`)

- 분류: `launch-sync`
- 병목: `host-sync`, `measurement-error`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/async_dispatch.rst · jax.Array future, block_until_ready](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/async_dispatch.rst)
- 학습에 쓰는 법: 학습 루프에서 로그용 값은 몇 스텝마다만 꺼내고, 벤치는 block_until_ready 로 끝을 맞춘다.
- 함정: 결과 print·float()·np.asarray 는 동기화를 강제 — 루프 안에서 쓰면 파이프라인이 끊김
- 함정: block_until_ready 없이 시간 재면 디스패치 시간만 잼

