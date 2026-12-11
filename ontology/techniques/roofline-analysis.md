# 프로파일의 유용 FLOP·바이트 합으로 커널별 루프라인 위치 계산 (`roofline-analysis`)

- 분류: `diagnose`
- 병목: `compute-bound`, `measurement-error`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/triton_kernels/triton_kernels/roofline.py · parse_profile / compute_roofline](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/roofline.py)
- 학습에 쓰는 법: 학습 스텝 커널마다 산술 강도와 달성 FLOP/s·GB/s 를 찍어 메모리형/계산형 병목을 분류
- 함정: 분모 시간에 부수 커널을 포함해야 실제 달성률이 과대평가되지 않음

```
bytes = int(useful["bytes"].sum())
flops = int(sum(useful[[c for c in ["flops8", "flops16"] if c in useful.columns]].sum()))
time_ns = allops["time (ns)"].sum()      # 시간은 '유용하지 않은' 연산까지 포함
```

