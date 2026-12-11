# eigh 실패 시에만 fp64 로 재시도 (`eigh-fp64-fallback`)

- 분류: `precision`
- 병목: `fp64-throughput`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/utils/eig.py · eigh_with_fallback](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py)
- 학습에 쓰는 법: 평소엔 fp32 로 빠르게, 수치 실패 때만 비싼 fp64.
- 함정: bf16 학습 체크포인트 재개 시 fp32 옵티마이저 상태가 파라미터 dtype(bf16)으로 캐스팅되는 문제 — preserve_state_dtype_on_load (README)

