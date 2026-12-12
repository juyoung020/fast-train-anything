# 필요한 인구 수보다 많은 자손(n_offsprings)을 만들어 Pool.imap_unordered 로 완료 순서대로 받고 (`overprovision-stop-at-quota`)

- 분류: `scheduling-batching`
- 병목: `straggler`, `tail-latency`
- 사용 저장소: 1개

다른 이름: 필요한 인구 수보다 많은 자손(n_offsprings)을 만들어 Pool.imap_unordered 로 완료 순서대로 받고, 수렴한 개체가 population_size 에 도달하면 즉시 풀과 남은 XFOIL/MSES 자식 프로세스를 종료

## 사례

### [mlau154/pymead](../../analyses/mlau154__pymead.md)

- 근거: [pymead/optimization/pop_chrom.py · Population.eval_pop_fitness (pool.imap_unordered, n_converged_chromosomes >= population_size -> _end_pool)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py), [pymead/utils/pymead_mp.py · pool_terminate_multi_tiered / kill_xfoil_mses_processes / kill_child_processes (psutil)](https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/utils/pymead_mp.py)
- 학습에 쓰는 법: 평가 작업을 넉넉히 띄우고 필요한 개수 완료 시 나머지(느린 꼬리·발산 시뮬)를 끊어 스트래글러 대기 제거
- 함정: 완료 순서로 선택되므로 빨리 수렴하는 형상 쪽으로 선택 편향 가능(추정)
- 함정: 자손이 모자라면 인구 수 미달 경고만 띄움

```
for chromosome in pool.imap_unordered(self.eval_chromosome_fitness, self.population):
    ...
    if n_converged_chromosomes >= self.param_dict["population_size"]:
        _end_pool(pool)
        break
```

