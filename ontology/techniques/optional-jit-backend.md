# numpy/numba/JAX 백엔드 런타임 선택, numba njit(cache=True, parallel=True) 지연 컴파일, JAX 커널은 lru_cache (`optional-jit-backend`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 2개

다른 이름: numba 설치 시 njit(cache=True, nogil=True) 캐스트 커널, 없으면 NumPy 청크 커널 / numpy/numba/JAX 백엔드 런타임 선택, numba njit(cache=True, parallel=True) 지연 컴파일, JAX 커널은 lru_cache

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/surrogate_models/rmts_backend.py · _resolve_backend / _get_numba_kernels / _get_rmtb_dim_eval_jax](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/rmts_backend.py), [smt/surrogate_models/krg_based/krg_jax.py · make_krg_jax_predictor (jax.grad/jacobian 용 예측기)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/krg_jax.py)
- 학습에 쓰는 법: 핫 함수를 선택적 JIT 백엔드로 두고 디스크 캐시(cache=True)로 재실행 컴파일 비용을 없앤다.
- 함정: 선택 의존성이 없으면 numpy 로 조용히 대체 — 속도 차이가 환경에 따라 다름

```
rmtb_kernel = njit(cache=True, parallel=True)(_rmtb_jac_numba_raw)
@lru_cache(maxsize=128)
def _get_rmtb_dim_eval_jax(order, ncp, deriv_order):
```

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- 근거: [irsim/lib/algorithm/ray_cast2d_batch.py · cast_kernel (@njit(cache=True, nogil=True)), NUMBA_AVAILABLE](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- 학습에 쓰는 법: 선택 의존성으로 JIT 커널을 두되 순수 NumPy 경로를 같은 결과로 유지한다.

