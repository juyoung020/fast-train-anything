# donate_argnums 로 입력 버퍼를 출력에 재사용 (`buffer-donation`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/buffer_donation.md · donate_argnums](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/buffer_donation.md)
- 학습에 쓰는 법: params·opt_state·환경 상태 버퍼를 매 스텝 기증해 GPU 메모리 2배 사용을 피한다.
- 함정: 기증한 입력을 호출 뒤 다시 쓰면 오류. 형태·dtype 이 출력과 같아야 함

```
params, state = jax.pmap(update_fn, donate_argnums=(0, 1))(params, state)
```

