# 융합 후보를 실제로 컴파일·측정해 빨라질 때만 융합(템플릿 에필로그 포함) (`benchmark-gated-fusion`)

- 분류: `autotuning`
- 병목: `correctness-risk`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/scheduler.py · Scheduler.speedup_by_fusion](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/scheduler.py), [torch/_inductor/config.py · benchmark_fusion / benchmark_epilogue_fusion](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 정적 모양 학습 루프는 한 번 컴파일 후 오래 쓰므로 max-autotune·benchmark_fusion 의 긴 컴파일을 감수할 가치가 있다
- 함정: 기본 꺼짐(TORCHINDUCTOR_BENCHMARK_FUSION) — 컴파일 시간이 크게 는다
- 함정: 원자적 add 에필로그는 config.epilogue_fusion_with_atomic_add 없으면 융합 금지

```
If config.benchmark_fusion is False, always return True.
Otherwise, return True if fusion can brings speedup.
# A reduction in a Triton template's epilogue is kept only when the
# epilogue benchmark shows it beats the template plus a separate
# reduction kernel.
```

