# 트레이스로 CPU 연산자·런치·커널 의존 그래프를 만들고 최장 경로로 병목 종류 판정 (`trace-critical-path-attribution`)

- 분류: `diagnose`
- 병목: `communication`, `dataloader-stall`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/analyzers/critical_path_analysis.py · CPGraph, CPEdgeType, BoundType](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/critical_path_analysis.py)
- 학습에 쓰는 법: 가장 오래 걸리는 커널이 아니라 '경로 위' 커널부터 최적화해야 스텝 시간이 준다
- 함정: cudaEventSynchronize·cudaStreamWaitEvent 같은 동기화를 SYNC_DEPENDENCY 간선으로 넣지 않으면 경로가 틀림
- 함정: 0 가중치 런치 간선을 넣어야 이후 what-if 시뮬에서 인과가 유지됨(옵션)

```
OPERATOR_KERNEL / DEPENDENCY / KERNEL_LAUNCH_DELAY / KERNEL_KERNEL_DELAY / SYNC_DEPENDENCY
BoundType: GPU_KERNEL_KERNEL_OVERHEAD, GPU_KERNEL_LAUNCH_OVERHEAD, DATA_LOADING,
           CPU_BOUND, GPU_COMPUTE_BOUND, GPU_COMMUNICATION_BOUND
```

