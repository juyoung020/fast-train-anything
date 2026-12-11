# 최적화 커널은 측정 가능한 벤치 개선을 문서로 보여야 병합, 참조 커널은 일부러 단순 유지 (`opt-merge-requires-benchmark`)

- 분류: `measurement`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- 근거: [docs/optimized_kernel_implementations.md · High-Level Steps / Why Not Optimize the Portable Reference Kernels](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/optimized_kernel_implementations.md)
- 학습에 쓰는 법: 학습 커널 최적화는 고정 벤치로 이득을 보인 것만 남기고 단순 참조판은 정답 기준으로 보존

```
Adding optimized code without any associated benchmarks will need very
strong justification and will most likely not be permitted.
the reference kernel implementations are not performant ... This is by design
```

