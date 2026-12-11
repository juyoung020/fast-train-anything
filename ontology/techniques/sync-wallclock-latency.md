# 매 반복 앞뒤 cuda.synchronize + time_ns로 지연 측정, 워밍업 라운드 제외 (`sync-wallclock-latency`)

- 분류: `measurement`
- 병목: `host-sync`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- 근거: [torchbenchmark/util/experiment/metrics.py · get_latencies](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/experiment/metrics.py)
- 학습에 쓰는 법: 지연(1스텝)과 처리량(여러 스텝 연속 후 1회 동기화)을 구분해 잰다
- 함정: 매 반복 동기화가 비동기 파이프라인 이득을 지워 실제 학습 처리량보다 느리게 나옴(지연 지표용)

```
for _i in range(nwarmup): func()
torch.cuda.synchronize(); t0 = time.time_ns()
func()
torch.cuda.synchronize(); t1 = time.time_ns()
```

