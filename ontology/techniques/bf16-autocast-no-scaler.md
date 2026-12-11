# bf16 autocast (지수 범위가 FP32와 같아 grad scaler 불필요), fp16 거부 (`bf16-autocast-no-scaler`)

- 분류: `low-precision-training`
- 병목: `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (PROF_AMP, _amp_dtype)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 정책·가치망 학습을 bf16 autocast 로, loss scaling 코드 없이.
- 함정: forward-mode AD(Sobolev 항)는 autocast 를 건너뛰므로 그 구간은 autocast(enabled=False)로 fp32 실행.

```
# bf16 only: fp16 would need a gradient scaler, bf16 has the exponent range of fp32
with torch.autocast("cuda", dtype=_amp_dtype, enabled=_amp_dtype is not None):
```

