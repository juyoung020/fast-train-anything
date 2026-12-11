# 연산별 fp32 matmul 정밀도 범위 지정 — 고유값 민감 연산은 highest, 누적은 high(TF32), NS 는 bf16 (`matmul-precision-scoped`)

- 분류: `precision`
- 병목: `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/utils/eig.py · orthogonal_iteration](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py), [emerging_optimizers/shampoo/soap_v3.py · step](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/shampoo/soap_v3.py), [docs/primer/gradient_spike/tf32-eigval-precision-loss.md · TF32 Q^T L Q precision loss](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/gradient_spike/tf32-eigval-precision-loss.md)
- 학습에 쓰는 법: 2차 옵티마이저·공분산 계산은 정밀도 민감 부분만 fp32 highest, 나머지는 텐서코어 정밀도로.
- 함정: 7자릿수 동적 범위 스펙트럼에서 TF32 로 diag(QᵀLQ) 를 구하면 작은 고유값이 망가짐 — SOAP 기울기 스파이크 원인으로 문서화
- 함정: precision='medium' 이면 PyTorch 에 fp32 I/O·bf16 연산 커널이 없어 명시적으로 bf16 변환 후 되돌림

```
with utils.fp32_matmul_precision("highest"):
    eigvals = conjugate(kronecker_factor, Q, diag=True)
```

