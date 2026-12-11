# RMSNorm 은 행당 역표준편차 스칼라만 저장하고 역전파에서 정규화 값 재계산 (`save-rstd-recompute-norm`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/rms_layernorm.py · _rms_layernorm_forward](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/rms_layernorm.py), [unsloth/kernels/rms_layernorm.py · _rms_layernorm_backward (TRAIN_W 부분합)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/rms_layernorm.py)
- 학습에 쓰는 법: 정규화 층 활성 메모리를 hidden 배열 대신 행당 float 1개로 줄인다
- 함정: dW 는 프로그램별 fp32 부분합을 써서 나중에 합침(원자 연산 경쟁 회피)

```
row_var = tl.sum(X_row * X_row, axis = 0) / n_cols
inv_var = tl.math.rsqrt(row_var + eps_f32)
tl.store(r, inv_var)
normed = X_row * inv_var
```

