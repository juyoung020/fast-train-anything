# Farama-Foundation/Gymnasium

## 개요
RL 환경 표준 API. 벡터 환경(Sync/Async), 자동 리셋 모드, 함수형 JAX 환경, 프레임워크 변환 래퍼. relevance: core (모든 학습 루프가 닿는 인터페이스).

## 속도 주장
없음.

## 기법
1. **공유메모리 AsyncVectorEnv** — `vector/async_vector_env.py`, `vector/utils/shared_memory.py`. `copy=False` 함정.
2. **자동 리셋 모드 계약** (autoreset-mode-contract, 신규) — `vector/vector_env.py` `AutoresetMode`: NEXT_STEP 기본, SAME_STEP, DISABLED.
3. **함수형 JAX + vmap** — `envs/functional_jax_env.py` `func_env.transform(jax.vmap)`.
4. **배열 변환 래퍼** (zero-copy-framework-interop) — `wrappers/vector/jax_to_torch.py`.

## 반면교사
```python
if jnp.any(self.prev_done):            # jit 밖 분기 → 호스트 동기화
    to_reset = jnp.where(self.prev_done)[0]   # 가변 형상
    new_initials = self.func_env.initial(rng)
    next_state = self.state.at[to_reset].set(new_initials)
```
`FunctionalJaxVectorEnv.step`. GPU 상주 학습에는 `jnp.where(done, init, state)` 마스크 리셋을 jit 안에서.

## 출처
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/async_vector_env.py
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/vector_env.py
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/functional_jax_env.py
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/wrappers/vector/jax_to_torch.py
