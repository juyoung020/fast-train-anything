# alphabench/aeroid

## 개요
비행시험 데이터 + ODE 모델 → 파라미터 추정·불확실도·검증·실험설계를 한 줄로 잇는 파이썬 패키지(NumPy/SciPy 기본, JAX 선택). 시뮬 고속화 자체보다 **시뮬 보정(sim-to-real 파라미터 맞추기)을 빠르고 정직하게** 하는 기법이 핵심.

## 속도 주장
없음. 대신 "모든 알고리즘을 해석해에 고정"한 정확도 표(README Validated Accuracy).

## 기법
### JAX 롤아웃 (`jit-whole-step`, `host-precompute-stage-inputs`, `forward-mode-jacobian-few-params`)
- `src/aeroid/autodiff.py` `_JaxRollout`: RK4 단계 시각·제어를 호스트에서 미리 보간해 `(n-1, substeps, 3, nu)` 배열로, `lax.scan` + `jit`, `jacfwd` Jacobian. 스케일된 파라미터 벡터만 추적.
```python
_, trajectory = jax.lax.scan(interval, x0_j, (times_j, controls_j, dt_j))
self._jacobian = jax.jit(jax.jacfwd(outputs_fn))
```
- 함정: x64 를 안 켜면 float32 로 조용히 계산.

### 최적화 수학 (`decision-variable-scaling`, `svd-identifiability-truncation`, `fisher-information-experiment-design`)
- 파라미터/초기값 무차원화 + `least_squares(method="trf", diff_step=1e-4)`.
- Jacobian SVD 조건수로 약식별 조합 경고.
- `slogdet(FIM)` D-최적 실험설계를 차분진화로.

### 재현성 (`seeded-bit-reproducible-stochastic`)

## 검증·측정
- 해석해 대조표가 곧 테스트 스위트(CI). README 예제가 통합 테스트로 그대로 실행.

## 반면교사
- `_ensemble_sample` 이 워커 평가를 직렬 루프로 함 — 반쪽 앙상블은 배치 평가 가능.

## 학습에 쓰는 법
도메인 랜덤화 범위를 실제 데이터로 보정할 때: 스케일 공간 + 정확 Jacobian + 식별성 SVD 로 "데이터가 정할 수 있는 파라미터"만 맞추고, 나머지는 랜덤화로 남긴다.

## 출처
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/estimation.py
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/inference.py
- https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/README.md
