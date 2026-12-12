# MultiSteps — k 미니스텝 누적을 Python 분기 없이 emit 마스크 곱·jnp.where 로 상태 선택 (`branchless-emit-mask-accumulation`)

- 분류: `training-loop`
- 병목: `host-sync`, `memory-capacity`, `recompilation`
- 사용 저장소: 1개

다른 이름: MultiSteps — k 미니스텝 누적을 Python 분기 없이 emit 마스크 곱·jnp.where 로 상태 선택, 누적 버퍼 dtype 지정, 클로저 회피로 버퍼 재사용

## 사례

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/transforms/_accumulation.py · MultiSteps.update](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py)
- 학습에 쓰는 법: 한 컴파일 그래프로 누적/적용을 처리해 스텝마다 재컴파일·호스트 분기 없음.
- 함정: 내부 옵티마이저 update 는 매 미니스텝 계산됨(결과만 버림) — 비싼 옵티마이저(Muon·Shampoo)면 낭비
- 함정: skip 경로는 jax.eval_shape 로 출력 형상만 만들어 0 업데이트
- 함정: every_k_schedule 를 함수로 주면 k 가 학습 중 바뀔 수 있음

```
emit = state.mini_step == (k_steps - 1)
inner_opt_state=jax.tree.map(
    lambda st, nst: jnp.astype(jnp.where(emit, nst, st), st.dtype), ...)
acc_grads=jax.tree.map(lambda ga: jnp.astype((1 - emit) * ga, self._accumulator_dtype), acc_grads)
final_updates = jax.tree.map(lambda ga: emit * ga, final_updates)
```

