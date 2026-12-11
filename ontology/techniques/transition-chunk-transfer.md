# 워커가 전이를 64개씩 묶어 한 메시지로 전송(드라이버 per-transition 작업 제거) (`transition-chunk-transfer`)

- 분류: `data-pipeline`
- 병목: `python-overhead`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [benchmarks/ASYNC_BENCHMARKS.md · async-process-slots-chunked](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/benchmarks/ASYNC_BENCHMARKS.md)
- 학습에 쓰는 법: 수집 파이프라인에서 메시지당 고정비를 전이 묶음으로 상각한다.
- 함정: 묶음 크기만큼 정책 지연(stale)이 생길 수 있음 - 추정

```
each environment process sends 64 consecutive transitions per message instead of one,
so the driver concatenates whole chunks into each 256-transition batch rather than
unpickling and stacking transitions one at a time.
```

