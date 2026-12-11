# 곧 읽을 가중치·KV 구간을 cp.async.bulk.prefetch.L2 로 L2 에 미리 올림 (`l2-bulk-prefetch`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh · l2_prefetch_kernel](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh)
- 학습에 쓰는 법: 다음 커널이 읽을 작은 가중치(초안 모델 등)를 앞 커널이 도는 동안 L2 에 올려 둔다(sm90+)
- 함정: 힌트일 뿐 완료를 기다릴 수 없음 — L2 용량을 넘기면 다른 데이터가 밀려난다

```
// A prefetch is a hint: it returns no data and has no completion to wait on
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(addr), "r"(bytes) : "memory");
```

