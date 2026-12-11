# 독립 시뮬레이션을 multiprocessing.Pool 로 코어마다 분산(+ torch 스레드 1개) (`process-pool-episode-parallel`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [examples/parallel_data_collection.py · generate_data](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/parallel_data_collection.py), [examples/benchmark_batched_simulation.py · main (torch.set_num_threads(1))](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py)
- 학습에 쓰는 법: CPU 시뮬 기반 데이터 수집은 프로세스 단위 병렬 + 프로세스당 BLAS/torch 스레드 1개로 과다 구독 방지
- 함정: 주석 - 배치판에서 set_num_threads(1) 을 하면 5000대 이상 배치는 단일 프로세스에서 느려짐(멀티프로세싱과 병행할 때만 필요)

```
num_cores = min(multiprocessing.cpu_count(), 40)
pool = multiprocessing.Pool(num_cores)
```

