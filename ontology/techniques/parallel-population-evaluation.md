# ga/gamultiobj UseParallel + parpool(128) 로 개체 병렬 평가 (`parallel-population-evaluation`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: ask-tell 로 한 세대 후보를 프로세스 풀에서 동시 평가 / ga/gamultiobj UseParallel + parpool(128) 로 개체 병렬 평가

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/optimization_tools.py · EvalParallel2.__call__](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/optimization_tools.py), [cma/interfaces.py · OOOptimizer.optimize(n_jobs=...)](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/interfaces.py)
- 학습에 쓰는 법: 하이퍼파라미터·보상 가중치 탐색에서 후보마다 짧은 학습/롤아웃을 하나씩 돌릴 때, ask() 로 받은 λ개를 병렬 작업자에 뿌리고 tell() 로 모은다.
- 함정: 평가가 싸면 프로세스 간 직렬화 비용이 이득을 먹는다. n_jobs=0 은 multiprocessing 자체를 끈다
- 함정: 풀을 매 세대 새로 만들지 않도록 with 블록으로 재사용

```
jobs = [self.pool.apply_async(fitness_function, (x,) + args)
        for x in solutions]
return [job.get(timeout) for job in jobs]
```

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [AirOptimizer.m · parpool(n_processors,'IdleTimeout', Inf) / optimoptions(... 'UseParallel',true)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m)
- 학습에 쓰는 법: 블랙박스 적합도 평가를 프로세스 풀로 동시에
- 함정: PopulationSize 128·376 과 워커 128 — 376 은 128 의 배수가 아니라 세대마다 마지막 묶음에 놀음 워커 생김(추정: 3묶음 중 마지막 120개)

