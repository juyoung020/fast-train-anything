# sandialabs/pancax

- 커밋 `177ad09e`, Python/JAX+equinox, MIT. PINN·딥 에너지법 도구. relevance: partial.

## 속도 주장 표
| 주장 | 출처 |
|---|---|
| 없음 | — |

## 기법
- `ensemble-vmap-training`: 앙상블 N 개의 손실·기울기를 `eqx.filter_vmap(eqx.filter_value_and_grad(...), in_axes=(if_array(0), if_array(0), None))` 한 번으로 계산한다(optimizers.py `_ensemble_step`).
- `jit-whole-step`: `eqx.filter_jit(self._single_step)`.
- `vmap-batching`: 요소×적분점을 이중 vmap 으로 처리(physics_kernels/base.py).
- `substeps-in-kernel`: 경로 의존 하중 단계를 lax.scan 이나 fori_loop 로 돌린다(base_loss_function.py `path_dependent_loop`).
- `throttled-host-logging`: 로그는 log_every=1000, 체크포인트·Exodus 출력은 10000 스텝마다만 쓴다(trainer.py, history_writer.py).

## 검증·측정
- pytest 단위 테스트만 있다. 벤치 없음.

## 반면교사
- 에폭 루프가 파이썬 for 라서 스텝마다 디스패치가 한 번씩 일어난다.
- 추정: 고정 격자인데도 형상함수 기울기를 손실 호출마다 다시 계산한다.

## 출처
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/optimizers.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/trainer.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/history_writer.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/physics_kernels/base.py
- https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/loss_functions/base_loss_function.py
