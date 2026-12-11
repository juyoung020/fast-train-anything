# 반복마다 L2 캐시 비우기 + 추정 시간 기반 warmup/반복 횟수 결정 + 분위수 보고 (`l2-flush-benchmark`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/triton/testing.py · do_bench / do_bench_cudagraph](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/testing.py)
- 학습에 쓰는 법: 커널 A/B 비교는 L2 flush + 분위수(0.2,0.5,0.8)로, 짧은 커널은 CUDA Graph 반복으로 잰다
- 함정: L2 를 비우지 않으면 작은 입력에서 HBM 대역폭을 넘는 가짜 속도가 나옴
- 함정: 짧은 커널은 launch 비용이 섞이므로 do_bench_cudagraph(그래프에 n_repeat 회 펼침) 사용

```
estimate_ms = start_event.elapsed_time(end_event) / 5
n_warmup = max(1, int(warmup / estimate_ms)); n_repeat = max(1, int(rep / estimate_ms))
for i in range(n_repeat):
    runtime.driver.active.clear_cache(cache)   # we clear the L2 cache before each run
    start_event[i].record(); fn(); end_event[i].record()
```

