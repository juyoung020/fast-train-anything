# Taskflow 작업 그래프(for_each_index·조건 노드)로 CPU 병렬·GPU 커널 순서화 (`task-graph-executor`)

- 분류: `cpu-parallel`
- 병목: `launch-overhead`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- 근거: [vlm/backends/cpu/src/vlm_backend_cpu.cpp · lhs_assemble (graph.for_each_index wing_pass/last_row/wake_pass, condition)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cpu/src/vlm_backend_cpu.cpp), [vlm/backends/cuda/src/vlm_backend_cuda.cu · lhs_assemble (tf::Taskflow 로 kernel_influence 런치 순서 + 조건 루프)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/src/vlm_backend_cuda.cu)
- 학습에 쓰는 법: 단계 간 의존이 있는 CPU 시뮬 스텝을 작업 그래프로 표현하면 스레드 풀이 의존 순서대로 병렬 실행.
- 함정: GPU 쪽은 Taskflow 가 호스트에서 커널을 순서대로 던지는 용도 — CUDA Graph 녹화 아님(추정)

