# 이전 고유벡터로 QR 알고리즘 웜스타트, 비대각 노름 기준 이미 충분하면 건너뜀 (`warm-started-eigenbasis-power-iteration`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `compute-bound`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 매 스텝 eigh 대신 이전 고유기저에서 거듭제곱 1회+QR 로 갱신(SOAP) / 이전 고유벡터로 QR 알고리즘 웜스타트, 비대각 노름 기준 이미 충분하면 건너뜀

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/utils/eig.py · orthogonal_iteration](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py), [emerging_optimizers/shampoo/soap_v3.py · step](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/shampoo/soap_v3.py)
- 학습에 쓰는 법: Shampoo/SOAP 전처리 비용을 O(n³) eigh 에서 matmul+QR 로 낮춰 매 스텝 갱신 가능하게.
- 함정: 첫 스텝만 eigh 로 시드(init_step), 이후 power_iter_steps=1
- 함정: conjugate(diag=True) 는 (QᵀA * Qᵀ).sum(-1) 로 전체 QᵀAQ 행렬곱 하나를 생략

```
for _ in range(power_iter_steps):
    Q = kronecker_factor @ Q
    Q = torch.linalg.qr(Q).Q
eigvals = conjugate(kronecker_factor, Q, diag=True)   # diag(QᵀAQ) 만 계산
```

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/preconditioner/matrix_functions.py · matrix_eigendecomposition.qr_algorithm](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py), [distributed_shampoo/preconditioner/matrix_functions.py · eigenvalues_estimate_criterion_below_or_equal_tolerance](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- 학습에 쓰는 법: 전처리 갱신 시 고유분해를 처음부터 하지 않고 거의 수렴한 기저는 그대로 쓴다.
- 함정: bool() 변환은 호스트 동기화 — 판정 빈도가 전처리 주기만큼만이라 허용

```
# ||B - diag(B)||_F <= tolerance * ||B||_F  (B = Qᵀ A Q)
off_diagonal_norm = torch.sqrt(norm**2 - diagonal_norm**2)
return bool(off_diagonal_norm <= tolerance * norm)
```

