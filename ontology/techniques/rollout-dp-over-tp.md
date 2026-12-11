# 롤아웃은 TP 를 줄이고 복제본(DP)을 늘려 처리량 우선, gpu_memory_utilization 0.5~0.7 (`rollout-dp-over-tp`)

- 분류: `parallelism-model`
- 병목: `communication`, `kv-cache-memory`
- 사용 저장소: 1개

## 사례

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [docs/perf/perf_tuning.rst · Rollout Generation Tuning](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- 학습에 쓰는 법: 생성 단계가 지배적인 RL 에서 디코딩 동시 요청 수를 늘린다
- 함정: CUDA graph 메모리는 CPU 로 못 내려 actor 업데이트 중에도 GPU 에 남음 → cudagraph_capture_sizes 를 작게
- 함정: gpu_memory_utilization 정의가 엔진마다 달라(vLLM 은 전체 대비, SGLang 은 여유 대비) 그대로 옮기면 OOM

