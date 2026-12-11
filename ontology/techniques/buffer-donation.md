# train_step 을 jit(donate_argnames=("state",)) (`buffer-donation`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 3개

다른 이름: donate_argnums 로 입력 버퍼를 출력에 재사용 / donate_argnums 로 학습 상태·env 상태 버퍼를 출력에 재사용(복사·이중 메모리 제거) / train_step 을 jit(donate_argnames=("state",))

## 사례

### [google-research/kauldron](../../analyses/google-research__kauldron.md)

- 근거: [kauldron/train/train_step.py · jax.jit donate_argnames state](https://github.com/google-research/kauldron/blob/b3b376acd02fce0270d53237e071e1cf65bf1d5a/kauldron/train/train_step.py)
- 학습에 쓰는 법: 상태 이중 메모리 제거

### [google/brax](../../analyses/google__brax.md)

- 근거: [brax/training/agents/ppo/train.py · reset_fn (donate_argnums=(0,)), training_epoch pmap(donate_argnums=(0,1))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- 학습에 쓰는 법: 수만 env 상태처럼 큰 carry 는 매 호출 donate 해서 VRAM 두 배 사용을 막는다
- 함정: 기부한 입력은 호출 뒤 쓰면 오류 — 반환값으로만 이어 쓴다

```
reset_fn = jax.jit(reset_fn_donated_env_state, donate_argnums=(0,), keep_unused=True)
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/buffer_donation.md · donate_argnums](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/buffer_donation.md)
- 학습에 쓰는 법: params·opt_state·환경 상태 버퍼를 매 스텝 기증해 GPU 메모리 2배 사용을 피한다.
- 함정: 기증한 입력을 호출 뒤 다시 쓰면 오류. 형태·dtype 이 출력과 같아야 함

```
params, state = jax.pmap(update_fn, donate_argnums=(0, 1))(params, state)
```

