# 시나리오 목록을 multiprocessing Pool.imap 으로 작업자에 분배, 공칭 실행은 pool.apply 로, 끝나면 풀 자동 종료 (`process-pool-episode-parallel`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 독립 시뮬레이션을 multiprocessing.Pool 로 코어마다 분산(+ torch 스레드 1개) / 시나리오 목록을 multiprocessing Pool.imap 으로 작업자에 분배, 공칭 실행은 pool.apply 로, 끝나면 풀 자동 종료

## 사례

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- 근거: [src/fmdtools/sim/propagate.py · MultiSimulation.pool_runner (self.pool.imap(exec_sim, inputs)) / close_pool](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py)
- 학습에 쓰는 법: 독립 평가 에피소드 묶음을 프로세스 풀로 분배(GIL 회피), 결과 순서는 imap 으로 유지
- 함정: 시나리오마다 모델·nomhist 를 피클로 보냄(직렬화 비용, 큰 이력일수록 커짐)
- 함정: auto_close_pool 기본 True - 풀 재사용하려면 꺼야 함

```
def pool_runner(self, inputs):
    return self.pool.imap(exec_sim, inputs)
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- 근거: [examples/parallel_data_collection.py · generate_data](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/parallel_data_collection.py), [examples/benchmark_batched_simulation.py · main (torch.set_num_threads(1))](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py)
- 학습에 쓰는 법: CPU 시뮬 기반 데이터 수집은 프로세스 단위 병렬 + 프로세스당 BLAS/torch 스레드 1개로 과다 구독 방지
- 함정: 주석 - 배치판에서 set_num_threads(1) 을 하면 5000대 이상 배치는 단일 프로세스에서 느려짐(멀티프로세싱과 병행할 때만 필요)

```
num_cores = min(multiprocessing.cpu_count(), 40)
pool = multiprocessing.Pool(num_cores)
```

