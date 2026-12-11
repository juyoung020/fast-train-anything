# serial / multithreading / multiprocessing / 클러스터(slurm 등) 선택, 결정론은 serial 에서만 (`parallelism-mode-switch`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · parallelism, procs, cluster_manager, heap_size_hint_in_bytes, worker_timeout](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- 학습에 쓰는 법: 탐색 실험은 스레드/프로세스 병렬로, 재현 검증 실행은 serial+고정 시드로 분리한다.
- 함정: 다중 프로세스는 프로세스마다 줄리아 힙 → heap_size_hint 로 GC 압박 조절
- 함정: 병렬이면 결과 비결정적

```
deterministic : Make a PySR search give the same result every run.
To use this, you must turn off parallelism (with parallelism="serial")
```

