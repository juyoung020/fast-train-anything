# 랭크 결손 행렬은 최소 고유값만큼 이동 후 epsilon 더해 역근(큰 고유값에 epsilon 흡수 방지) (`eigenvalue-shift-regularization`)

- 분류: `precision`
- 병목: `ill-conditioning`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/preconditioner/matrix_functions.py · matrix_inverse_root_from_eigendecomposition](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py), [distributed_shampoo/preconditioner/matrix_functions.py · matrix_inverse_root_newton_schulz](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- 학습에 쓰는 법: 2차 옵티마이저·공분산 역행렬의 NaN/Inf 방지.
- 함정: Newton-Schulz 역근 경로는 랭크 결손을 못 다룸 — relative_epsilon·‖A‖_F 로 더 세게 정칙화, tf32 는 그 크기를 표현 못 함
- 함정: CUDA 11.6~12.1 eigh 저랭크 불안정 이슈(README)

```
L = _matrix_perturbation(L, epsilon=-min(lambda_min, 0.0), is_eigenvalues=True)
L = _matrix_perturbation(L, epsilon=epsilon, is_eigenvalues=True)
```

