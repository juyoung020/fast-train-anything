# 다중 프로세스 실행 가능·유리 여부를 환경으로 자동 판정, 기본은 비활성 (`parallel-mode-availability-check`)

- 분류: `cpu-parallel`
- 병목: `communication`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- 근거: [physo/physym/batch_execute.py · ParallelExeAvailability / BatchExecution](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/batch_execute.py)
- 학습에 쓰는 법: 작은 작업은 프로세스 병렬의 통신비가 이득을 넘으니 측정 후에만 켠다.
- 함정: spawn+노트북, CUDA torch 설치 환경에서 병렬 모드 불가/문제

```
NB: Parallel execution is typically slower because of communication time (parallel_mode = False is recommended).
```

